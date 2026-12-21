#!/usr/bin/env python3
"""Reference oracle and MLX/oMLX benchmark for Muse-Glimmer-1.5-30B (text, vision, DFlash2).

Uses the vendored muse_glimmer implementation in third_party/omlx so no extra
mlx-vlm fork is required. Read-only on model directories.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = (
    REPO_ROOT
    / "third_party/omlx/omlx/patches/mlx_vlm_muse_glimmer_compat/vendor/mlx_vlm/models"
)


def _install_vendor_package() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType, types.ModuleType]:
    """Load vendored muse_glimmer.{config,language,vision,muse_glimmer} without importing full mlx_vlm."""
    # Lightweight stubs for mlx_vlm.models.{base,activations,cache}
    pkg_mlx_vlm = types.ModuleType("mlx_vlm")
    pkg_models = types.ModuleType("mlx_vlm.models")
    pkg_mg = types.ModuleType("mlx_vlm.models.muse_glimmer")
    pkg_mg.__path__ = [str(VENDOR_ROOT / "muse_glimmer")]

    # mlx_vlm.models.base
    mod_base = types.ModuleType("mlx_vlm.models.base")
    from dataclasses import dataclass

    @dataclass
    class BaseModelConfig:
        @classmethod
        def from_dict(cls, params):
            return cls(**{k: v for k, v in params.items() if k in cls.__dataclass_fields__})

    @dataclass
    class LanguageModelOutput:
        logits: mx.array
        cross_entropy: mx.array | None = None

    @dataclass
    class InputEmbeddingsFeatures:
        inputs_embeds: mx.array

    def create_causal_mask(N: int, offset: int = 0, window_size: int | None = None):
        rinds = mx.arange(offset + N)
        linds = mx.arange(offset, offset + N)[:, None]
        mask = linds >= rinds[None]
        if window_size is not None:
            mask = mask & (linds < rinds[None] + window_size)
        return mask

    def create_attention_mask(h, cache=None, window_size=None):
        T = h.shape[1]
        offset = cache.offset if cache is not None else 0
        if window_size is not None:
            return create_causal_mask(T, offset=offset, window_size=window_size)
        if T == 1:
            return None
        return "causal" if offset == 0 else create_causal_mask(T, offset=offset)

    def scaled_dot_product_attention(q, k, v, cache=None, scale=None, mask=None):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    def ensure_fused_sdpa(q, k, v, scale):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

    mod_base.BaseModelConfig = BaseModelConfig
    mod_base.LanguageModelOutput = LanguageModelOutput
    mod_base.InputEmbeddingsFeatures = InputEmbeddingsFeatures
    mod_base.create_attention_mask = create_attention_mask
    mod_base.scaled_dot_product_attention = scaled_dot_product_attention
    mod_base.ensure_fused_sdpa = ensure_fused_sdpa

    # mlx_vlm.models.activations
    mod_act = types.ModuleType("mlx_vlm.models.activations")

    def swiglu(gate, up):
        return nn.silu(gate) * up

    mod_act.swiglu = swiglu

    # mlx_vlm.models.cache
    mod_cache = types.ModuleType("mlx_vlm.models.cache")

    class KVCache:
        def __init__(self):
            self.keys = None
            self.values = None
            self.offset = 0

        def update_and_fetch(self, keys, values):
            if self.keys is None:
                self.keys = keys
                self.values = values
            else:
                self.keys = mx.concatenate([self.keys, keys], axis=2)
                self.values = mx.concatenate([self.values, values], axis=2)
            self.offset = self.keys.shape[2]
            return self.keys, self.values

    class RotatingKVCache:
        def __init__(self, max_size: int):
            self.max_size = max_size
            self.keys = None
            self.values = None
            self.offset = 0

        def update_and_fetch(self, keys, values):
            if self.keys is None:
                self.keys = keys
                self.values = values
            else:
                self.keys = mx.concatenate([self.keys, keys], axis=2)
                self.values = mx.concatenate([self.values, values], axis=2)
            self.offset = self.keys.shape[2]
            return self.keys, self.values

    mod_cache.KVCache = KVCache
    mod_cache.RotatingKVCache = RotatingKVCache

    # Minimal rope_utils shim for initialize_rope
    pkg_mlx_lm = types.ModuleType("mlx_lm")
    pkg_lm_models = types.ModuleType("mlx_lm.models")
    mod_rope = types.ModuleType("mlx_lm.models.rope_utils")

    def initialize_rope(dims, base, traditional, scaling_config=None, max_position_embeddings=None):
        return nn.RoPE(dims, traditional=traditional, base=base)

    mod_rope.initialize_rope = initialize_rope

    sys.modules["mlx_vlm"] = pkg_mlx_vlm
    sys.modules["mlx_vlm.models"] = pkg_models
    sys.modules["mlx_vlm.models.base"] = mod_base
    sys.modules["mlx_vlm.models.activations"] = mod_act
    sys.modules["mlx_vlm.models.cache"] = mod_cache
    sys.modules["mlx_vlm.models.muse_glimmer"] = pkg_mg
    sys.modules["mlx_lm"] = pkg_mlx_lm
    sys.modules["mlx_lm.models"] = pkg_lm_models
    sys.modules["mlx_lm.models.rope_utils"] = mod_rope

    import importlib

    cfg_mod = importlib.import_module("mlx_vlm.models.muse_glimmer.config")
    lang_mod = importlib.import_module("mlx_vlm.models.muse_glimmer.language")
    vis_mod = importlib.import_module("mlx_vlm.models.muse_glimmer.vision")
    mg_mod = importlib.import_module("mlx_vlm.models.muse_glimmer.muse_glimmer")

    # Apply Muse Glimmer 1.5 use_ij_pos_encoding patch in memory without mutating third_party/.
    def _patch_pos_embeddings(self, grid):
        side = self.num_grid_per_side
        use_ij = bool(getattr(self, "use_ij_pos_encoding", False))
        all_indices = [[] for _ in range(4)]
        all_weights = [[] for _ in range(4)]
        for temporal, height, width in grid:
            temporal, height, width = int(temporal), int(height), int(width)
            if not use_ij:
                height, width = width, height
            h_grid = (np.arange(height, dtype=np.float32) + 0.5) * (side / height) - 0.5
            w_grid = (np.arange(width, dtype=np.float32) + 0.5) * (side / width) - 0.5
            h0, w0 = np.floor(h_grid).astype(np.int32), np.floor(w_grid).astype(np.int32)
            h1, w1 = h0 + 1, w0 + 1
            dh, dw = h_grid - h0, w_grid - w0
            vh0, vh1 = (h0 >= 0) & (h0 < side), (h1 >= 0) & (h1 < side)
            vw0, vw1 = (w0 >= 0) & (w0 < side), (w1 >= 0) & (w1 < side)
            h0, h1 = np.clip(h0, 0, side - 1), np.clip(h1, 0, side - 1)
            w0, w1 = np.clip(w0, 0, side - 1), np.clip(w1, 0, side - 1)
            indices = [
                (h0[:, None] * side + w0[None, :]).reshape(-1),
                (h0[:, None] * side + w1[None, :]).reshape(-1),
                (h1[:, None] * side + w0[None, :]).reshape(-1),
                (h1[:, None] * side + w1[None, :]).reshape(-1),
            ]
            weights = [
                ((1.0 - dh)[:, None] * (1.0 - dw)[None, :] * (vh0[:, None] & vw0[None, :])).reshape(-1),
                ((1.0 - dh)[:, None] * dw[None, :] * (vh0[:, None] & vw1[None, :])).reshape(-1),
                (dh[:, None] * (1.0 - dw)[None, :] * (vh1[:, None] & vw0[None, :])).reshape(-1),
                (dh[:, None] * dw[None, :] * (vh1[:, None] & vw1[None, :])).reshape(-1),
            ]
            for _ in range(temporal):
                for i in range(4):
                    all_indices[i].append(indices[i])
                    all_weights[i].append(weights[i])
        out = None
        for i in range(4):
            idx = mx.array(np.concatenate(all_indices[i], axis=0))
            w = mx.array(np.concatenate(all_weights[i], axis=0).astype(np.float32))[..., None]
            term = self.position_embedding_table(idx) * w.astype(self.position_embedding_table.weight.dtype)
            out = term if out is None else out + term
        return out

    vis_mod.PatchEmbedder._position_embeddings = _patch_pos_embeddings
    return cfg_mod, lang_mod, vis_mod, mg_mod


def load_model(model_dir: Path):
    cfg_mod, lang_mod, vis_mod, mg_mod = _install_vendor_package()
    with open(model_dir / "config.json") as f:
        raw_cfg = json.load(f)
    cfg = cfg_mod.ModelConfig.from_dict(raw_cfg)
    model = mg_mod.Model(cfg)
    use_ij = bool(raw_cfg.get("vision_config", {}).get("use_ij_pos_encoding", False))
    if hasattr(model, "vision_tower") and hasattr(model.vision_tower, "patch_embedder"):
        model.vision_tower.patch_embedder.use_ij_pos_encoding = use_ij
        print(f"Configured vision_tower.patch_embedder.use_ij_pos_encoding={use_ij}")
    elif hasattr(model, "vision_model") and hasattr(model.vision_model, "patch_embedder"):
        model.vision_model.patch_embedder.use_ij_pos_encoding = use_ij
        print(f"Configured vision_model.patch_embedder.use_ij_pos_encoding={use_ij}")
    else:
        raise RuntimeError("Could not find patch_embedder on vision_tower or vision_model")

    quant = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    if quant:
        def _pred(path, module):
            if path in quant and isinstance(quant[path], dict):
                return quant[path]
            if isinstance(module, (nn.Linear, nn.Embedding)):
                # Only quantize language_model tensors that have .scales in checkpoint
                return path.startswith("language_model.")
            return False

        # Load index to know exact quantized paths
        with open(model_dir / "model.safetensors.index.json") as f:
            wm = json.load(f)["weight_map"]
        has_scales = {k[:-7] for k in wm if k.endswith(".scales")}

        def _exact_pred(path, module):
            if path not in has_scales:
                return False
            ov = quant.get(path)
            if isinstance(ov, dict):
                return {"group_size": ov.get("group_size", quant["group_size"]), "bits": ov.get("bits", quant["bits"]), "mode": ov.get("mode", quant.get("mode", "affine"))}
            return {"group_size": quant["group_size"], "bits": quant["bits"], "mode": quant.get("mode", "affine")}

        nn.quantize(model, class_predicate=_exact_pred)

    # Load all shards (strict match).
    with open(model_dir / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    shards = sorted(set(wm.values()))
    weights = {}
    for sh in shards:
        weights.update(mx.load(str(model_dir / sh)))
    weights = model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model, raw_cfg, cfg_mod, lang_mod, vis_mod, mg_mod


def top_k_list(logits_1d: mx.array, k: int = 10):
    arr = np.asarray(logits_1d.astype(mx.float32))
    idx = np.argpartition(arr, -k)[-k:]
    idx = idx[np.argsort(-arr[idx])]
    return [{"id": int(i), "logit": float(arr[i])} for i in idx]


def make_test_image(path: Path, size=(336, 224)):
    img = Image.new("RGB", size, (30, 60, 120))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 150, 180], fill=(230, 60, 40))
    draw.ellipse([170, 40, 300, 170], fill=(40, 210, 90))
    draw.line([0, 0, size[0], size[1]], fill=(250, 240, 80), width=6)
    img.save(path)
    return img


def smart_resize_glimmer(height: int, width: int, patch_size: int = 14, merge_size: int = 2, max_tokens: int = 4096):
    import itertools

    ps = patch_size * merge_size
    ideal_h = height / ps
    ideal_w = width / ps
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio
    candidates = set(itertools.product((math.floor(ideal_h), math.ceil(ideal_h)), (math.floor(ideal_w), math.ceil(ideal_w))))
    candidates = [(h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    patch_h, patch_w = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return patch_h * ps, patch_w * ps


def process_image_glimmer(img: Image.Image, patch_size: int = 14, merge_size: int = 2, temporal_patch_size: int = 2, max_tokens: int = 4096):
    img = img.convert("RGB")
    w, h = img.size
    rh, rw = smart_resize_glimmer(h, w, patch_size, merge_size, max_tokens)
    img = img.resize((rw, rh), resample=Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - 0.5) / 0.5
    c = arr.shape[0]
    gh, gw = rh // patch_size, rw // patch_size
    patches = arr.reshape(c, gh, patch_size, gw, patch_size).transpose(1, 3, 0, 2, 4)
    patches = np.repeat(patches[:, :, None, ...], temporal_patch_size, axis=2)
    patches = patches.reshape(gh * gw, temporal_patch_size * c * patch_size * patch_size)
    return mx.array(patches), mx.array([[1, gh, gw]], dtype=mx.int64)


def run_text_golden(model, tok, out_path: Path):
    lm = model.language_model
    # 1. Short prompt
    prompt_short = "The capital of France is"
    ids_short = tok.encode(prompt_short, add_special_tokens=True)
    x = mx.array([ids_short], dtype=mx.int32)
    taps = {}
    cache = lm.make_cache()
    h = lm.model.embed_norm(lm.model.embed_tokens(x))
    emb_norm_val = float(mx.sqrt(mx.sum(h.astype(mx.float32) ** 2)).item())
    full_mask = mx.full((len(ids_short), len(ids_short)), 0.0)
    # Use model's exact forward for logits, capturing layer taps manually:
    import sys
    base_mod = sys.modules["mlx_vlm.models.base"]
    fmask = base_mod.create_attention_mask(h, cache[lm.model.full_attention_idx])
    smask = base_mod.create_attention_mask(h, cache[lm.model.sliding_attention_idx], window_size=lm.model.sliding_window)
    for idx, (layer, lc) in enumerate(zip(lm.layers, cache)):
        mask = smask if layer.is_sliding else fmask
        h = layer(h, mask=mask, cache=lc)
        if idx in (0, 1, 13, 25, 37, 49, 51):
            mx.eval(h)
            taps[str(idx)] = float(mx.sqrt(mx.sum(h[0, -1].astype(mx.float32) ** 2)).item())
    hn = lm.model.norm(h)
    logits = lm.lm_head(hn) * lm.output_multiplier
    logits = mx.tanh(logits / lm.final_logit_softcapping) * lm.final_logit_softcapping
    mx.eval(logits)
    short_top10 = top_k_list(logits[0, -1], 10)
    gen_short = [short_top10[0]["id"]]
    cur = gen_short[0]
    for _ in range(31):
        out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache)
        nxt = int(mx.argmax(out.logits[0, -1]).item())
        gen_short.append(nxt)
        cur = nxt

    # 2. >2200 token prompt (exercises sliding_window=2048 wrap)
    base_para = (
        "In a quiet harbor overlooking the northern archipelago, engineers compared "
        "tidal turbine blade profiles, noting how marine fouling altered drag across "
        "fourteen seasonal cycles while recording acoustic signatures at depth 42. "
    )
    long_text = "Remember codeword COBALT-7749.\n" + (base_para * 75) + "\nThe codeword was COBALT-"
    ids_long = tok.encode(long_text, add_special_tokens=True)
    assert len(ids_long) > 2200, f"expected >2200 tokens, got {len(ids_long)}"
    cache_l = lm.make_cache()
    # Chunk prefill at 512 to match engine behavior and avoid peak RAM spikes.
    last_logits = None
    for i in range(0, len(ids_long), 512):
        chunk = mx.array([ids_long[i : i + 512]], dtype=mx.int32)
        out = lm(chunk, cache=cache_l)
        last_logits = out.logits[0, -1]
        mx.eval(last_logits)
    long_top10 = top_k_list(last_logits, 10)
    gen_long = [long_top10[0]["id"]]
    cur = gen_long[0]
    for _ in range(15):
        out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache_l)
        nxt = int(mx.argmax(out.logits[0, -1]).item())
        gen_long.append(nxt)
        cur = nxt

    payload = {
        "short": {
            "prompt": prompt_short,
            "prompt_ids": ids_short,
            "embed_norm_l2": emb_norm_val,
            "layer_last_l2": taps,
            "top10": short_top10,
            "gen_ids": gen_short,
            "gen_text": tok.decode(gen_short),
        },
        "long_swa": {
            "prompt_len": len(ids_long),
            "prompt_ids_head": ids_long[:16],
            "prompt_ids_tail": ids_long[-16:],
            "prompt_ids": ids_long,
            "top10": long_top10,
            "gen_ids": gen_long,
            "gen_text": tok.decode(gen_long),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")
    print("  short top1:", short_top10[0], "gen:", repr(tok.decode(gen_short[:12])))
    print("  long_swa len:", len(ids_long), "top1:", long_top10[0], "gen:", repr(tok.decode(gen_long[:12])))


def run_vision_golden(model, raw_cfg, tok, img_path: Path, out_path: Path):
    img = make_test_image(img_path)
    pv, grid = process_image_glimmer(
        img,
        patch_size=raw_cfg["vision_config"]["patch_size"],
        merge_size=raw_cfg["vision_config"]["merge_size"],
        temporal_patch_size=raw_cfg["vision_config"]["patch_temporal"],
        max_tokens=4096,
    )
    feats = model.encode_image(pv, image_grid_thw=grid)
    mx.eval(feats)
    f32 = np.asarray(feats.astype(mx.float32))
    n_vis = f32.shape[0]
    prompt = (
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        "Reasoning strength: 8.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
        "<|start|>user<|message|><|image_start|>"
        + ("<|patch|>" * n_vis)
        + "<|image_end|>Describe the shapes and colors.<|eot|><|start|>assistant"
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    cache = model.make_cache()
    out = model(
        mx.array([ids], dtype=mx.int32),
        pixel_values=pv,
        image_grid_thw=grid,
        cache=cache,
        cached_image_features=feats,
    )
    logits = out.logits[0, -1]
    mx.eval(logits)
    top10 = top_k_list(logits, 10)
    gen = [top10[0]["id"]]
    cur = gen[0]
    for _ in range(31):
        step = model.language_model(mx.array([[cur]], dtype=mx.int32), cache=cache)
        nxt = int(mx.argmax(step.logits[0, -1]).item())
        gen.append(nxt)
        cur = nxt

    payload = {
        "image_path": str(img_path),
        "grid_thw": grid.tolist(),
        "num_visual_tokens": int(n_vis),
        "feat_shape": list(f32.shape),
        "feat_row0_head8": f32[0, :8].tolist(),
        "feat_row_last_head8": f32[-1, :8].tolist(),
        "feat_l2": float(np.linalg.norm(f32)),
        "feat_mean": float(f32.mean()),
        "prompt_ids": ids,
        "top10": top10,
        "gen_ids": gen,
        "gen_text": tok.decode(gen),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")
    print(f"  vision n_vis={n_vis} feat_l2={payload['feat_l2']:.4f} top1={top10[0]} gen={tok.decode(gen[:16])!r}")


def run_bench(model, tok):
    lm = model.language_model
    print("=== MLX BASELINE BENCH (M5 Ultra) ===")
    for T in (512, 2048, 8192):
        ids = mx.array([[(i % 1000) + 10 for i in range(T)]], dtype=mx.int32)
        # Warmup
        c = lm.make_cache()
        mx.eval(lm(ids[:, :64], cache=c).logits)
        c = lm.make_cache()
        t0 = time.perf_counter()
        mx.eval(lm(ids, cache=c).logits)
        dt = time.perf_counter() - t0
        print(f"  prefill T={T}: {dt*1000:.1f} ms ({T/dt:.1f} tok/s)")
    # B=1 AR decode (64 tok)
    prompt = mx.array([tok.encode("Write a binary search function in Python.", add_special_tokens=True)], dtype=mx.int32)
    c = lm.make_cache()
    cur = int(mx.argmax(lm(prompt, cache=c).logits[0, -1]).item())
    # Warmup 4 steps
    for _ in range(4):
        cur = int(mx.argmax(lm(mx.array([[cur]], dtype=mx.int32), cache=c).logits[0, -1]).item())
    t0 = time.perf_counter()
    for _ in range(64):
        cur = int(mx.argmax(lm(mx.array([[cur]], dtype=mx.int32), cache=c).logits[0, -1]).item())
    dt = time.perf_counter() - t0
    print(f"  decode B=1 AR 64 tok: {dt*1000:.1f} ms ({64/dt:.2f} tok/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/voiys/models/Muse-Glimmer-1.5-30B-MLX-4bit")
    ap.add_argument("--text-out", default="/tmp/glimmer_text_golden.json")
    ap.add_argument("--vision-out", default="/tmp/glimmer_vision_golden.json")
    ap.add_argument("--img", default="/tmp/glimmer_test.png")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--vision-only", action="store_true")
    args = ap.parse_args()

    model_dir = Path(args.model)
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model, raw_cfg, *_ = load_model(model_dir)
    if not args.vision_only:
        run_text_golden(model, tok, Path(args.text_out))
    if not args.text_only:
        run_vision_golden(model, raw_cfg, tok, Path(args.img), Path(args.vision_out))
    if args.bench:
        run_bench(model, tok)


if __name__ == "__main__":
    main()
