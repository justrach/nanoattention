#!/usr/bin/env python3
"""Reference parity & golden-fixture dumper for Mistral 5 (NemoChonk)."""
from __future__ import annotations

import argparse, json, os, re, struct, sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL: str | None = None
E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
MXFP4_HINT = "uv run --with numpy --with ml_dtypes python3 tools/check_nemo_ref.py --check-mxfp4"
GOLDEN_HINT = (
    "uv run --with mlx --with mlx-lm --with mlx-vlm --with ml_dtypes --with numpy "
    "--with tokenizers --with transformers python3 tools/check_nemo_ref.py --dump-golden"
)
_SUBLAYER = re.compile(r"layers\.(\d+)\.(.+)")
_LM_LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)")
_EXPERT = re.compile(r"experts\.(\d+)\.(w[12])\.(weight(?:_scale)?)")
_EXPERT_ARG = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.(w[12])")
_HF_EXPERT_ARG = re.compile(r"language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\.(w[12])(?:\.weight)?")
_FUSED_PART = re.compile(r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta|[qkv]_conv1d)\.weight")
_CONNECTION = re.compile(r"(attention|ffn|shortcut_moe)(?:_connection\.(?:reader|writer|writer\.discount)|_reader)\.(read|write|retention)_logit")
_WIDE_RES = {"attention": "attention_wide_residual", "ffn": "ffn_wide_residual", "shortcut_moe": "mlp.shortcut_wide_residual"}
_RENAMES = (
    ("attention_norm.", "input_layernorm."), ("ffn_norm.", "post_attention_layernorm."),
    ("shortcut_moe_pre_norm.", "mlp.shortcut_norm."), ("attention.decay.", "self_attn."),
    ("attention.wo.", "self_attn.o_proj."), ("attention.", "self_attn."),
    ("ffn.ffn.", "mlp."), ("gate.", "mlp.gate."), ("routed_expert_", "mlp.routed_expert_"),
    ("shared_experts.", "mlp.shared_experts."), ("router_biases", "mlp.router_biases"),
)
_GDP_FUSIONS = (("wqkv_gate", ("wq", "wk", "wv", "wo_gate")), ("w_decay_beta", ("w_decay", "w_beta")), ("conv1d", ("q_conv1d", "k_conv1d", "v_conv1d")))
_MQA_FUSIONS = (("qkv_proj", ("wq", "wk", "wv")),)
_TOP = {
    "tok_embeddings.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
    "wide_residual_readout.read_logit": "model.wide_residual_readout.read_logit", "output.weight": "lm_head.weight",
}
_VISION_PFX = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
_HF_SKIP_PFX = ("vision_tower.", "multi_modal_projector.", "language_model.mtp.")
_F32_SFX = ("_logit", ".A_log", ".dt_bias", ".router_biases")
_NP_DT = {"BF16": "uint16", "F32": "float32", "F16": "float16", "U8": "uint8", "U32": "uint32"}
_OUT_KEYS = ("model_dir", "prompt", "token_ids", "num_layers", "hidden_size", "top_token_ids", "top_logits", "final_norm_l2", "final_norm_head", "traces", "routes")


def _ensure_omlx_path(omlx_root: str | None) -> None:
    if omlx_root and omlx_root not in sys.path:
        sys.path.insert(0, omlx_root)


def _require(mod: str, hint: str) -> Any:
    try:
        return __import__(mod, fromlist=["_"])
    except ImportError as exc:
        raise SystemExit(f"error: missing Python package '{mod}' ({exc}). Try: {hint}") from exc


def _fp16_twiddle_e2m1(code: int, np: Any) -> float:
    bits = ((code & 7) << 9) | ((code & 8) << 12)
    return float(np.array([bits], dtype=np.uint16).view(np.float16)[0] * np.float16(16384.0))


def _e8m0_to_f32(e: int) -> float:
    return float(2.0**-127) if e == 0 else (float("nan") if e == 255 else float(struct.unpack("<f", struct.pack("<I", e << 23))[0]))


def _clamped_relu2_bf16(x: Any, limit: float, np: Any, ml_dtypes: Any) -> Any:
    bf = ml_dtypes.bfloat16
    z = np.maximum((limit * np.tanh(x.astype(bf).astype(np.float32) / limit)).astype(bf).astype(np.float32), 0.0)
    return (z * z).astype(bf)


def _parse_token_ids(raw: str) -> list[int]:
    try:
        ids = [int(t.strip()) for t in raw.split(",") if t.strip()]
    except ValueError as exc:
        raise SystemExit(f"error: invalid --token-ids {raw!r}: {exc}") from exc
    if not ids:
        raise SystemExit("error: --token-ids must contain at least one integer token ID")
    return ids


class _SafetensorsReader:
    def __init__(self, model_dir: Path, wm: dict[str, str]) -> None:
        self.model_dir, self.wm, self._shards = model_dir, wm, {}

    def _open(self, shard: str) -> tuple[Any, int, dict[str, Any]]:
        if shard not in self._shards:
            f = (self.model_dir / shard).open("rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            self._shards[shard] = (f, 8 + hlen, json.loads(f.read(hlen)))
        return self._shards[shard]

    def read_np(self, name: str, np: Any, expect: str | None = None) -> tuple[Any, str]:
        f, off, hdr = self._open(self.wm[name])
        meta = hdr[name]
        dt = meta["dtype"]
        if (expect and dt != expect) or dt not in _NP_DT:
            raise SystemExit(f"error: unsupported dtype {dt!r} for {name}")
        start, end = meta["data_offsets"]
        f.seek(off + start)
        raw = f.read(end - start)
        if len(raw) != end - start:
            raise SystemExit(f"error: short read for {name}: {len(raw)}/{end - start}")
        return np.frombuffer(raw, dtype=getattr(np, _NP_DT[dt])).reshape(meta["shape"]).copy(), dt

    def read_mx(self, name: str, np: Any, mx: Any) -> Any:
        arr, dt = self.read_np(name, np)
        out = mx.array(arr)
        return out.view(mx.bfloat16).reshape(arr.shape) if dt == "BF16" else out

    def read_into(self, shard: str, abs_off: int, buf: Any, nbytes: int) -> None:
        f = self._open(shard)[0]
        f.seek(abs_off)
        if (got := f.readinto(buf)) != nbytes: raise SystemExit(f"error: short read in {shard}@{abs_off}: {got}/{nbytes}")

    def read_slice_u8(self, name: str, idx: int, np: Any, expect: str) -> tuple[Any, tuple[int, ...]]:
        _, off, hdr = self._open(self.wm[name])
        meta = hdr[name]
        dt, shape = meta["dtype"], tuple(meta["shape"])
        if dt != expect or dt not in _NP_DT:
            raise SystemExit(f"error: unsupported dtype {dt!r} for {name} (expected {expect!r})")
        if len(shape) != 3 or not (0 <= idx < shape[0]):
            raise SystemExit(f"error: invalid slice index {idx} for {name} shape {shape}")
        start, end = meta["data_offsets"]
        itemsize = np.dtype(getattr(np, _NP_DT[dt])).itemsize
        row_bytes = shape[1] * shape[2] * itemsize
        if end - start != shape[0] * row_bytes:
            raise SystemExit(f"error: unexpected byte size for {name}: {end - start} != {shape[0] * row_bytes}")
        buf = np.empty((shape[1], shape[2] * itemsize), dtype=np.uint8)
        self.read_into(self.wm[name], off + start + idx * row_bytes, buf, row_bytes)
        return buf, shape

    def close(self) -> None:
        for f, _, _ in self._shards.values(): f.close()
        self._shards.clear()


def _rename_tensor(rest: str) -> str:
    if m := _CONNECTION.fullmatch(rest):
        return f"{_WIDE_RES[m[1]]}.{m[2]}_logit"
    for old, new in _RENAMES:
        if rest.startswith(old):
            return new + rest[len(old) :]
    raise ValueError(f"Unmapped Mistral Large 5 tensor: {rest}")


def _quantize_sub(mod: Any, wm: dict[str, str], quant_cfg: dict[str, Any] | None, prefix: str, nn: Any) -> None:
    if not quant_cfg:
        return
    default_spec = {k: quant_cfg[k] for k in ("group_size", "bits", "mode") if k in quant_cfg}

    def predicate(path: str, _module: Any) -> bool | dict[str, Any]:
        full = f"{prefix}{path}"
        if f"{full}.scales" not in wm:
            return False
        return quant_cfg.get(full, default_spec)

    nn.quantize(mod, class_predicate=predicate)


def _load_quant_block(layer: Any, items: list[tuple[str, str]], rdr: _SafetensorsReader, wm: dict[str, str], quant_cfg: dict[str, Any] | None, prefix: str, np: Any, mx: Any, nn: Any) -> None:
    _quantize_sub(layer, wm, quant_cfg, prefix, nn)
    weights = {
        dst: (v.astype(mx.float32) if dst.endswith(_F32_SFX) else v)
        for src, dst in items
        for v in (rdr.read_mx(src, np, mx),)
    }
    layer.load_weights(list(weights.items()), strict=True)
    layer.eval()
    mx.eval(layer.parameters())


def _load_block(layer: Any, items: list[tuple[str, str]], rdr: _SafetensorsReader, is_linear: bool, n_exp: int, np: Any, mx: Any, nn: Any) -> None:
    weights, parts, exp_entries, exp_shapes = {}, {}, [], {}
    for key, rest in items:
        if m := _EXPERT.fullmatch(rest):
            shard = rdr.wm[key]
            _, off, hdr = rdr._open(shard)
            meta = hdr[key]
            sh = tuple(meta["shape"])
            if meta["dtype"] != "U8" or exp_shapes.setdefault((m[2], m[3]), sh) != sh:
                raise SystemExit(f"error: invalid expert tensor {key}: {meta['dtype']} {sh}")
            exp_entries.append((shard, off + meta["data_offsets"][0], meta["data_offsets"][1] - meta["data_offsets"][0], m[2], m[3], int(m[1])))
        elif m := _FUSED_PART.fullmatch(rest):
            parts[m[1]] = rdr.read_mx(key, np, mx)
        else:
            weights[_rename_tensor(rest)] = rdr.read_mx(key, np, mx)
    for fused, names in (_GDP_FUSIONS if is_linear else _MQA_FUSIONS):
        ts = [parts.pop(n) for n in names]
        weights[f"self_attn.{fused}.weight"] = mx.concatenate([mx.expand_dims(t, -1) for t in ts] if fused == "conv1d" else ts)
    if parts: raise ValueError(f"Unmapped fused tensors in layer {layer.layer_idx}: {sorted(parts)}")
    specs: set[str] = set()
    if exp_entries:
        bufs, seen = {pk: np.empty((n_exp, *sh), dtype=np.uint8) for pk, sh in exp_shapes.items()}, {pk: 0 for pk in exp_shapes}
        for shard, abs_off, nbytes, proj, kind, exp_idx in sorted(exp_entries):
            rdr.read_into(shard, abs_off, bufs[(proj, kind)][exp_idx], nbytes)
            seen[(proj, kind)] += 1
        if any(c != n_exp for c in seen.values()): raise SystemExit(f"error: incomplete experts in layer {layer.layer_idx}: {seen}")
        for proj in sorted({p for p, _ in bufs}):
            weights[f"mlp.switch_mlp.{proj}.weight"], weights[f"mlp.switch_mlp.{proj}.scales"] = mx.array(bufs[(proj, "weight")]).view(mx.uint32), mx.array(bufs[(proj, "weight_scale")])
            specs.add(f"mlp.switch_mlp.{proj}")
    for k, v in list(weights.items()):
        if k.endswith(_F32_SFX): weights[k] = v.astype(mx.float32)
    if specs: nn.quantize(layer, bits=4, group_size=32, mode="mxfp4", class_predicate=lambda path, _: path in specs)
    layer.load_weights(list(weights.items()), strict=True)
    mx.eval(layer.parameters())


def cmd_check_mxfp4(args: argparse.Namespace) -> int:
    np, ml_dtypes = _require("numpy", MXFP4_HINT), _require("ml_dtypes", MXFP4_HINT)
    for code in range(16):
        ref = float(np.array([code], dtype=np.uint8).view(ml_dtypes.float4_e2m1fn)[0])
        if not (ref == E2M1_TABLE[code] == _fp16_twiddle_e2m1(code, np)): raise SystemExit(f"FAIL E2M1 {code}: {ref} vs {E2M1_TABLE[code]}")
    e8m0_cls = getattr(ml_dtypes, "float8_e8m0fnu", None)
    for e in range(256):
        got = _e8m0_to_f32(e)
        if e == 255 and not np.isnan(got): raise SystemExit(f"FAIL E8M0 255: expected NaN, got {got}")
        if e != 255 and e8m0_cls is not None and not np.isclose(got, float(np.array([e], dtype=np.uint8).view(e8m0_cls)[0]), rtol=0.0, atol=0.0):
            raise SystemExit(f"FAIL E8M0 {e}: got={got}")
    model_dir = Path(args.model_dir)
    raw_idx, params_path = model_dir / "consolidated.safetensors.index.json", model_dir / "params.json"
    hf_idx, config_path = model_dir / "model.safetensors.index.json", model_dir / "config.json"
    if raw_idx.is_file() and params_path.is_file():
        params, wm = json.loads(params_path.read_text(encoding="utf-8")), json.loads(raw_idx.read_text(encoding="utf-8"))["weight_map"]
        w_name, s_name = f"{args.expert}.weight", f"{args.expert}.weight_scale"
        if w_name not in wm or s_name not in wm:
            w_name = next((k for k in sorted(wm) if k.endswith(".experts.0.w1.weight")), "") or sys.exit("error: no MXFP4 expert tensor found in checkpoint index")
            s_name = f"{w_name}_scale"
        rdr = _SafetensorsReader(model_dir, wm)
        try:
            packed, scales_u8 = rdr.read_np(w_name, np, "U8")[0], rdr.read_np(s_name, np, "U8")[0]
        finally:
            rdr.close()
        clamp_scale = float(params.get("squared_relu_tanh_clamp_scale", 16.0))
        label = f"{w_name} {tuple(packed.shape)}"
    elif hf_idx.is_file() and config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config") or cfg
        wm = json.loads(hf_idx.read_text(encoding="utf-8"))["weight_map"]
        w_name, s_name, exp_idx = f"{args.expert}.weight", f"{args.expert}.scales", 0
        if w_name not in wm or s_name not in wm:
            if m := _HF_EXPERT_ARG.fullmatch(args.expert):
                cand_w = f"language_model.model.layers.{m[1]}.mlp.switch_mlp.{m[2]}.weight"
                cand_s = f"language_model.model.layers.{m[1]}.mlp.switch_mlp.{m[2]}.scales"
                if cand_w in wm and cand_s in wm:
                    w_name, s_name, exp_idx = cand_w, cand_s, 0
            elif m := _EXPERT_ARG.fullmatch(args.expert):
                sublayer = int(m[1])
                blk = sublayer
                pattern = text_cfg.get("hybrid_layer_pattern") or cfg.get("hybrid_layer_pattern")
                if pattern:
                    _ensure_omlx_path(getattr(args, "omlx_root", None))
                    try:
                        from omlx.patches.mistral_large5.config import blocks_of_sublayers
                    except ImportError as exc:
                        raise SystemExit(f"error: failed importing omlx blocks_of_sublayers ({exc}); pass --omlx-root /path/to/omlx or set OMLX_ROOT") from exc
                    blocks_map = blocks_of_sublayers(pattern)
                    if not (0 <= sublayer < len(blocks_map)) or blocks_map[sublayer] < 0:
                        raise SystemExit(f"error: sublayer index {sublayer} out of range for hybrid_layer_pattern (len={len(blocks_map)})")
                    blk = blocks_map[sublayer]
                cand_w = f"language_model.model.layers.{blk}.mlp.switch_mlp.{m[3]}.weight"
                cand_s = f"language_model.model.layers.{blk}.mlp.switch_mlp.{m[3]}.scales"
                if cand_w in wm and cand_s in wm:
                    w_name, s_name, exp_idx = cand_w, cand_s, int(m[2])
        if w_name not in wm or s_name not in wm:
            w_name = next((k for k in sorted(wm) if ".mlp.switch_mlp.w1.weight" in k and not k.startswith("language_model.mtp.")), "") or sys.exit("error: no switch_mlp MXFP4 tensor found in checkpoint index")
            s_name = w_name[:-len(".weight")] + ".scales"
            exp_idx = 0
        rdr = _SafetensorsReader(model_dir, wm)
        try:
            packed, w_shape = rdr.read_slice_u8(w_name, exp_idx, np, "U32")
            scales_u8, _ = rdr.read_slice_u8(s_name, exp_idx, np, "U8")
        finally:
            rdr.close()
        clamp_scale = float(text_cfg.get("activation_tanh_clamp_scale", 16.0))
        label = f"{w_name}[{exp_idx}] {w_shape}->u8{tuple(packed.shape)}"
    else:
        raise SystemExit(f"error: missing index/params or index/config under {model_dir}")
    rows, cols = packed.shape[0], packed.shape[1] * 2
    if scales_u8.shape != (rows, cols // 32):
        raise SystemExit(f"FAIL scale shape {scales_u8.shape} != ({rows}, {cols // 32})")
    lut, w_f32 = np.array(E2M1_TABLE, dtype=np.float32), np.empty((rows, cols), dtype=np.float32)
    w_f32[:, 0::2], w_f32[:, 1::2] = lut[packed & 0x0F], lut[packed >> 4]
    w_f32 *= np.repeat(np.array([_e8m0_to_f32(i) for i in range(256)], dtype=np.float32)[scales_u8], 32, axis=1)
    if not np.all(np.isfinite(w_f32)):
        raise SystemExit(f"FAIL non-finite entries in {w_name}: {int(w_f32.size - np.count_nonzero(np.isfinite(w_f32)))}")
    x = np.random.default_rng(0).normal(0.0, 0.25, size=(cols,)).astype(ml_dtypes.bfloat16).astype(np.float32)
    y_act = _clamped_relu2_bf16(w_f32 @ x, clamp_scale, np, ml_dtypes).astype(np.float32)
    print(f"PASS check-mxfp4: E2M1(16/16) E8M0(256/256, ml_dtypes={'yes' if e8m0_cls else 'fallback'}) {label} max|w|={float(np.max(np.abs(w_f32))):.4g} relu2_max={float(np.max(y_act)):.4g} clamp={clamp_scale:g}")
    return 0


def cmd_dump_golden(args: argparse.Namespace) -> int:
    mx, nn, np = _require("mlx.core", GOLDEN_HINT), _require("mlx.nn", GOLDEN_HINT), _require("numpy", GOLDEN_HINT)
    _require("ml_dtypes", GOLDEN_HINT)
    _ensure_omlx_path(getattr(args, "omlx_root", None))
    try:
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        from omlx.patches.mistral_large5.config import ModelConfig, blocks_of_sublayers
        from omlx.patches.mistral_large5.language import LanguageModel
        from omlx.patches.mistral_large5.moe import MistralLatentMoE
    except ImportError as exc:
        raise SystemExit(f"error: failed importing omlx mistral_large5 ({exc}); pass --omlx-root /path/to/omlx or set OMLX_ROOT. Try: {GOLDEN_HINT}") from exc

    model_dir, params_path, config_path = Path(args.model_dir), Path(args.model_dir) / "params.json", Path(args.model_dir) / "config.json"
    override_ids = _parse_token_ids(args.token_ids) if args.token_ids is not None else None
    rdr, blocks_mod, block_items, wm, quant_cfg = None, None, [], {}, None
    if params_path.is_file():
        text_cfg = ModelConfig.from_mistral_params(json.loads(params_path.read_text(encoding="utf-8"))).text_config
        if override_ids is None and not (model_dir / "tekken.json").is_file():
            raise SystemExit(f"error: missing {model_dir / 'tekken.json'}")
        token_ids = override_ids if override_ids is not None else __import__("omlx.patches.mistral_large5.processing", fromlist=["tekken_tokenizer"]).tekken_tokenizer(model_dir / "tekken.json").encode(args.prompt).ids
        index_path = model_dir / "consolidated.safetensors.index.json"
        if not index_path.is_file():
            raise SystemExit(f"error: missing {index_path}")
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        blocks_map = blocks_of_sublayers(text_cfg.hybrid_layer_pattern)
        trunk_keys, block_items = {}, [[] for _ in range(text_cfg.num_hidden_layers)]
        for key in wm:
            if key.endswith(".qscale_weight") or key.startswith(_VISION_PFX) or key.startswith("mtp_"):
                continue
            if m := _SUBLAYER.fullmatch(key):
                block_items[blocks_map[int(m[1])]].append((key, m[2]))
            elif key in _TOP:
                trunk_keys[_TOP[key]] = key
            else:
                raise SystemExit(f"error: unmapped checkpoint key {key!r}")
        rdr, model = _SafetensorsReader(model_dir, wm), LanguageModel(text_cfg)
        blocks_mod, model.model.layers = model.model.layers, []
        trunk_w = {d: (v.astype(mx.float32) if d.endswith(_F32_SFX) else v) for d, s in trunk_keys.items() for v in (rdr.read_mx(s, np, mx),)}
        model.load_weights(list(trunk_w.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())
    elif config_path.is_file():
        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        text_cfg, quant_cfg = ModelConfig.from_dict(raw_cfg).text_config, raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
        token_ids = override_ids if override_ids is not None else __import__("transformers").AutoTokenizer.from_pretrained(str(model_dir)).encode(args.prompt, add_special_tokens=False)
        idx_p = model_dir / "model.safetensors.index.json"
        index_path = idx_p if idx_p.is_file() else model_dir / "consolidated.safetensors.index.json"
        if not index_path.is_file():
            raise SystemExit(f"error: missing {idx_p}")
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        trunk_keys, block_items = {}, [[] for _ in range(text_cfg.num_hidden_layers)]
        for key in wm:
            if key.endswith((".qscale_weight", ".qscale_act")) or key.startswith(_HF_SKIP_PFX):
                continue
            if not key.startswith("language_model."):
                raise SystemExit(f"error: unmapped checkpoint key {key!r}")
            rel = key[len("language_model."):]
            if m := _LM_LAYER.fullmatch(rel):
                layer_idx = int(m[1])
                if not (0 <= layer_idx < text_cfg.num_hidden_layers):
                    raise SystemExit(f"error: layer index {layer_idx} out of range for {key!r}")
                block_items[layer_idx].append((key, m[2]))
            else:
                trunk_keys[rel] = key
        rdr, model = _SafetensorsReader(model_dir, wm), LanguageModel(text_cfg)
        blocks_mod, model.model.layers = model.model.layers, []
        _quantize_sub(model, wm, quant_cfg, "language_model.", nn)
        trunk_w = {d: (v.astype(mx.float32) if d.endswith(_F32_SFX) else v) for d, s in trunk_keys.items() for v in (rdr.read_mx(s, np, mx),)}
        model.load_weights(list(trunk_w.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())
    else:
        raise SystemExit(f"error: no params.json or config.json in {model_dir}")

    try:
        h = model.model.embed_tokens(mx.array([token_ids], dtype=mx.int32))
        fa_mask, ssm_mask = create_attention_mask(h, None), create_ssm_mask(h, None)
        streams = mx.broadcast_to(mx.expand_dims(h, axis=-2), (1, len(token_ids), text_cfg.num_residual_streams, text_cfg.hidden_size))
        traces, routes, shared_topk = [], {}, None
        active = blocks_mod if blocks_mod is not None else model.model.layers
        for idx in range(len(active)):
            layer = active[idx]
            if rdr is not None:
                if params_path.is_file():
                    _load_block(layer, block_items[idx], rdr, layer.is_linear_attention, text_cfg.n_routed_experts, np, mx, nn)
                else:
                    _load_quant_block(layer, block_items[idx], rdr, wm, quant_cfg, f"language_model.model.layers.{idx}.", np, mx, nn)
            if isinstance(layer.mlp, MistralLatentMoE):
                sc_in = layer.mlp.shortcut_wide_residual.read_normed(streams, layer.mlp.shortcut_norm)
                r_idx, r_w = layer.mlp._route(sc_in[:, -1:, :])
                mx.eval(r_idx, r_w)
                routes[str(idx)] = {"ids": [int(v) for v in np.array(r_idx[0, 0])], "weights": [float(v) for v in np.array(r_w[0, 0].astype(mx.float32))]}
            streams, shared_topk = layer(streams, mask=ssm_mask if layer.is_linear_attention else fa_mask, shared_topk_idx=shared_topk)
            mx.eval(streams) if shared_topk is None else mx.eval(streams, shared_topk)
            s_last = np.array(streams[0, -1].astype(mx.float32))
            traces.append({"layer": idx, "l2": float(np.linalg.norm(s_last)), "head": [float(v) for v in s_last.reshape(-1)[:8]]})
            if rdr is not None:
                active[idx] = None
                del layer
                mx.clear_cache()
        h_out = model.model.wide_residual_readout.read_normed(streams, model.model.norm)
        logits = model._project_logits(h_out[:, -1:, :])[0, 0].astype(mx.float32)
        mx.eval(h_out, logits)
    finally:
        if rdr is not None:
            rdr.close()

    logits_np = np.array(logits)
    k = min(args.topk, logits_np.shape[0])
    top_idx = np.argpartition(-logits_np, k - 1)[:k]
    top_idx = top_idx[np.argsort(-logits_np[top_idx])]
    vals = (
        str(model_dir), args.prompt, [int(t) for t in token_ids], int(text_cfg.num_hidden_layers), int(text_cfg.hidden_size),
        [int(i) for i in top_idx], [float(logits_np[i]) for i in top_idx],
        float(np.linalg.norm(np.array(h_out[0, -1].astype(mx.float32)))),
        [float(x) for x in np.array(h_out[0, -1, :16].astype(mx.float32))], traces, routes,
    )
    payload = dict(zip(_OUT_KEYS, vals))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PASS dump-golden: wrote {out_path} ({len(token_ids)} prompt tokens, top1={payload['top_token_ids'][0]})")
    return 0


def _load_token_ids(args: argparse.Namespace, model_dir: Path) -> list[int]:
    if args.tokens is not None:
        raw = json.loads(Path(args.tokens).read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not all(isinstance(t, int) for t in raw):
            raise SystemExit(f"error: --tokens {args.tokens!r} must contain a JSON array of ints")
        if not raw:
            raise SystemExit(f"error: --tokens {args.tokens!r} is empty")
        return [int(t) for t in raw]
    if args.token_ids is not None:
        return _parse_token_ids(args.token_ids)
    return [int(t) for t in __import__("transformers").AutoTokenizer.from_pretrained(str(model_dir)).encode(args.prompt, add_special_tokens=False)]


def _topk_f32(logits_1d: Any, k: int, np: Any) -> tuple[list[int], list[float]]:
    k = min(k, int(logits_1d.shape[0]))
    idx = np.argpartition(-logits_1d, k - 1)[:k]
    idx = idx[np.argsort(-logits_1d[idx])]
    return [int(i) for i in idx], [float(logits_1d[i]) for i in idx]


def _clone_cache(caches: list[Any], mx: Any, ArraysCache: Any, CacheList: Any, KVCache: Any) -> list[Any]:
    def clone_kv(kv: Any) -> Any:
        out = KVCache()
        out.keys = None if kv.keys is None else (kv.keys + 0)
        out.values = None if kv.values is None else (kv.values + 0)
        out.offset = int(kv.offset)
        return out

    cloned: list[Any] = []
    for c in caches:
        if isinstance(c, ArraysCache):
            ac = ArraysCache(len(c.cache))
            ac.cache = [None if x is None else (x + 0) for x in c.cache]
            ac.left_padding = None if c.left_padding is None else (c.left_padding + 0)
            ac.lengths = None if c.lengths is None else (c.lengths + 0)
            cloned.append(ac)
        elif isinstance(c, CacheList):
            cloned.append(CacheList(*(clone_kv(sub) for sub in c.caches)))
        elif isinstance(c, KVCache):
            cloned.append(clone_kv(c))
        else:
            raise SystemExit(f"error: unsupported cache type {type(c)!r} in _clone_cache")
    return cloned


def cmd_dump_mtp_golden(args: argparse.Namespace) -> int:
    mx, nn, np = _require("mlx.core", GOLDEN_HINT), _require("mlx.nn", GOLDEN_HINT), _require("numpy", GOLDEN_HINT)
    _require("ml_dtypes", GOLDEN_HINT)
    _ensure_omlx_path(getattr(args, "omlx_root", None))
    try:
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
        from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround
        from omlx.patches.mistral_large5.config import ModelConfig
        from omlx.patches.mistral_large5.language import LanguageModel
    except ImportError as exc:
        raise SystemExit(f"error: failed importing omlx mistral_large5 ({exc}); pass --omlx-root /path/to/omlx or set OMLX_ROOT. Try: {GOLDEN_HINT}") from exc

    apply_m5_gather_qmm_workaround()
    model_dir = Path(args.model_dir)
    config_path = model_dir / "config.json"
    index_path = model_dir / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise SystemExit(f"error: dump-mtp-golden requires config.json and model.safetensors.index.json in {model_dir}")

    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    text_cfg = ModelConfig.from_dict(raw_cfg).text_config
    quant_cfg = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    if not text_cfg.mtp_config:
        raise SystemExit(f"error: checkpoint config at {config_path} has no mtp_config")

    token_ids = _load_token_ids(args, model_dir)
    if len(token_ids) < 2:
        raise SystemExit(f"error: dump-mtp-golden requires at least 2 tokens for priming fold, got {len(token_ids)}")

    wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    trunk_keys: dict[str, str] = {}
    block_items: list[list[tuple[str, str]]] = [[] for _ in range(text_cfg.num_hidden_layers)]
    mtp_items: list[tuple[str, str]] = []
    for key in wm:
        if key.endswith((".qscale_weight", ".qscale_act")) or key.startswith(("vision_tower.", "multi_modal_projector.")):
            continue
        if not key.startswith("language_model."):
            raise SystemExit(f"error: unmapped checkpoint key {key!r}")
        rel = key[len("language_model."):]
        if rel.startswith("mtp."):
            mtp_items.append((key, rel[len("mtp."):]))
        elif m := _LM_LAYER.fullmatch(rel):
            layer_idx = int(m[1])
            if not (0 <= layer_idx < text_cfg.num_hidden_layers):
                raise SystemExit(f"error: layer index {layer_idx} out of range for {key!r}")
            block_items[layer_idx].append((key, m[2]))
        else:
            trunk_keys[rel] = key
    if not mtp_items:
        raise SystemExit(f"error: no language_model.mtp.* tensors found in {index_path}")

    depth = int(text_cfg.mtp_config.get("depth", 3))
    block_size = depth + 1
    rdr = _SafetensorsReader(model_dir, wm)
    try:
        model = LanguageModel(text_cfg)
        blocks_mod, model.model.layers = model.model.layers, []
        _quantize_sub(model, wm, quant_cfg, "language_model.", nn)
        trunk_w = {d: (v.astype(mx.float32) if d.endswith(_F32_SFX) else v) for d, s in trunk_keys.items() for v in (rdr.read_mx(s, np, mx),)}
        model.load_weights(list(trunk_w.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())

        for idx, layer in enumerate(blocks_mod):
            _load_quant_block(layer, block_items[idx], rdr, wm, quant_cfg, f"language_model.model.layers.{idx}.", np, mx, nn)
        model.model.layers = blocks_mod

        model.attach_mtp()
        _load_quant_block(model.mtp, mtp_items, rdr, wm, quant_cfg, "language_model.mtp.", np, mx, nn)
        model.configure_mtp(True, depth=depth)
    finally:
        rdr.close()

    # 1. Trunk prefill on prompt tokens
    ids = mx.array([token_ids], dtype=mx.int32)
    prompt_cache = model.make_cache()
    prefill_out = model(ids, cache=prompt_cache, return_hidden=True)
    h_out = prefill_out.hidden_states
    trunk_logits_last = prefill_out.logits[0, -1].astype(mx.float32)
    mx.eval(h_out, trunk_logits_last)
    for c in prompt_cache:
        if isinstance(c, ArraysCache):
            mx.eval(*[x for x in c.cache if x is not None])
        elif isinstance(c, CacheList):
            for sub in c.caches:
                mx.eval(sub.keys, sub.values)

    trunk_logits_np = np.array(trunk_logits_last)
    trunk_top16_ids, trunk_top16_logits = _topk_f32(trunk_logits_np, max(16, args.topk), np)
    next_tok = trunk_top16_ids[0]
    h_last_np = np.array(h_out[0, -1].astype(mx.float32))

    # 2. Prompt priming fold: mtp_forward(h_out[:, :-1], ids[:, 1:], mtp_cache)
    mtp_cache = model.make_mtp_cache()
    fold_logits, fold_h = model.mtp_forward(h_out[:, :-1], ids[:, 1:], mtp_cache, return_hidden=True)
    fold_logits_f32 = fold_logits[0].astype(mx.float32)
    fold_h_f32 = fold_h[0].astype(mx.float32)
    mx.eval(fold_logits_f32, fold_h_f32)
    fold_logits_np = np.array(fold_logits_f32)
    fold_h_np = np.array(fold_h_f32)
    mtp_fold_h_l2 = [float(np.linalg.norm(fold_h_np[i])) for i in range(fold_h_np.shape[0])]
    mtp_fold_h_head = [[float(v) for v in fold_h_np[i, :8]] for i in range(fold_h_np.shape[0])]
    mtp_fold_top1_ids = [int(np.argmax(fold_logits_np[i])) for i in range(fold_logits_np.shape[0])]
    mtp_fold_cache_offsets = [int(c.offset) for c in mtp_cache]

    # 3. Depth-3 chained drafts (d = 0, 1, 2)
    h_cur = h_out[:, -1:, :]
    tok_cur = next_tok
    drafts: list[dict[str, Any]] = []
    for d in range(depth):
        d_logits, d_h = model.mtp_forward(h_cur, mx.array([[tok_cur]], dtype=mx.int32), mtp_cache, return_hidden=True)
        d_logits_f32 = d_logits[0, 0].astype(mx.float32)
        d_h_f32 = d_h[0, 0].astype(mx.float32)
        mx.eval(d_logits_f32, d_h_f32)
        d_top16_ids, d_top16_logits = _topk_f32(np.array(d_logits_f32), 16, np)
        d_h_np = np.array(d_h_f32)
        draft_tok_id = d_top16_ids[0]
        drafts.append({
            "step": d,
            "input_tok_id": int(tok_cur),
            "draft_tok_id": int(draft_tok_id),
            "top16_ids": d_top16_ids,
            "top16_logits": d_top16_logits,
            "out_h_l2": float(np.linalg.norm(d_h_np)),
            "out_h_head": [float(v) for v in d_h_np[:8]],
        })
        h_cur = d_h
        tok_cur = draft_tok_id
    draft_tok_ids = [d["draft_tok_id"] for d in drafts]
    mtp_chain_cache_offsets = [int(c.offset) for c in mtp_cache]

    # 4. Verify forward on T=4 block [next_tok, d0, d1, d2]
    verify_input_ids = [int(next_tok), *draft_tok_ids]
    verify_cache = _clone_cache(prompt_cache, mx, ArraysCache, CacheList, KVCache)
    verify_out = model(mx.array([verify_input_ids], dtype=mx.int32), cache=verify_cache, return_hidden=True)
    verify_logits_f32 = verify_out.logits[0].astype(mx.float32)
    verify_h_f32 = verify_out.hidden_states[0].astype(mx.float32)
    gdn_states = verify_out.gdn_states or []
    mx.eval(verify_logits_f32, verify_h_f32)
    for c in verify_cache:
        if isinstance(c, ArraysCache):
            mx.eval(*[x for x in c.cache if x is not None])
        elif isinstance(c, CacheList):
            for sub in c.caches:
                mx.eval(sub.keys, sub.values)
    for entry in gdn_states:
        if entry and entry[0] == "snapshot":
            mx.eval(entry[1], entry[2])
        elif entry:
            mx.eval(*[x for x in entry if isinstance(x, mx.array)])

    verify_logits_np = np.array(verify_logits_f32)
    verify_h_np = np.array(verify_h_f32)
    verify_top1_ids: list[int] = []
    verify_top8_ids: list[list[int]] = []
    verify_top8_logits: list[list[float]] = []
    for i in range(block_size):
        t_ids, t_logs = _topk_f32(verify_logits_np[i], 8, np)
        verify_top1_ids.append(t_ids[0])
        verify_top8_ids.append(t_ids)
        verify_top8_logits.append(t_logs)
    verify_h_l2 = [float(np.linalg.norm(verify_h_np[i])) for i in range(block_size)]
    verify_h_head = [[float(v) for v in verify_h_np[i, :8]] for i in range(block_size)]
    gdn_snapshot_kinds = [("snapshot" if (e and e[0] == "snapshot") else "replay") for e in gdn_states]

    # 5. Rollback ground truth check: m in {0, 1, 2} vs clean sequential prefix forward
    rollback_checks: list[dict[str, Any]] = []
    for m in range(depth):
        n_keep = m + 1
        trim = block_size - n_keep
        prefix_ids = verify_input_ids[:n_keep]
        probe_tok_id = verify_top1_ids[m]

        rb_cache = _clone_cache(verify_cache, mx, ArraysCache, CacheList, KVCache)
        model.rollback_speculative_cache(rb_cache, gdn_states, accepted=m, block_size=block_size)

        clean_cache = _clone_cache(prompt_cache, mx, ArraysCache, CacheList, KVCache)
        for tok in prefix_ids:
            seq_out = model(mx.array([[tok]], dtype=mx.int32), cache=clean_cache, return_hidden=True)
            mx.eval(seq_out.logits)

        state_max_diff = 0.0
        state_min_cos = 1.0
        conv_max_diff = 0.0
        kv_max_diff = 0.0
        offset_mismatches = 0
        for rc, cc in zip(rb_cache, clean_cache):
            if isinstance(rc, ArraysCache):
                mx.eval(rc.cache[0], rc.cache[1], cc.cache[0], cc.cache[1])
                c_diff = float(mx.max(mx.abs(rc.cache[0].astype(mx.float32) - cc.cache[0].astype(mx.float32))).item())
                rs_f = rc.cache[1].astype(mx.float32)
                cs_f = cc.cache[1].astype(mx.float32)
                s_diff = float(mx.max(mx.abs(rs_f - cs_f)).item())
                denom = float((mx.linalg.norm(rs_f) * mx.linalg.norm(cs_f)).item())
                s_cos = float(mx.sum(rs_f * cs_f).item()) / denom if denom > 0.0 else 1.0
                conv_max_diff = max(conv_max_diff, c_diff)
                state_max_diff = max(state_max_diff, s_diff)
                state_min_cos = min(state_min_cos, s_cos)
            elif isinstance(rc, CacheList):
                for rs, cs in zip(rc.caches, cc.caches):
                    if int(rs.offset) != int(cs.offset):
                        offset_mismatches += 1
                    off = min(int(rs.offset), int(cs.offset))
                    rk, rv = rs.keys[..., :off, :], rs.values[..., :off, :]
                    ck, cv = cs.keys[..., :off, :], cs.values[..., :off, :]
                    k_diff = float(mx.max(mx.abs(rk.astype(mx.float32) - ck.astype(mx.float32))).item())
                    v_diff = float(mx.max(mx.abs(rv.astype(mx.float32) - cv.astype(mx.float32))).item()) if rv.shape[-1] > 0 else 0.0
                    kv_max_diff = max(kv_max_diff, k_diff, v_diff)

        rb_probe = model(mx.array([[probe_tok_id]], dtype=mx.int32), cache=rb_cache, return_hidden=True).logits[0, 0].astype(mx.float32)
        cl_probe = model(mx.array([[probe_tok_id]], dtype=mx.int32), cache=clean_cache, return_hidden=True).logits[0, 0].astype(mx.float32)
        mx.eval(rb_probe, cl_probe)
        rb_np, cl_np = np.array(rb_probe), np.array(cl_probe)
        rb_t8_ids, rb_t8_logits = _topk_f32(rb_np, 8, np)
        cl_t8_ids, cl_t8_logits = _topk_f32(cl_np, 8, np)
        top8_logits_max_diff = float(np.max(np.abs(rb_np[cl_t8_ids] - cl_np[cl_t8_ids])))
        all_logits_max_diff = float(np.max(np.abs(rb_np - cl_np)))
        ids_match = rb_t8_ids == cl_t8_ids
        rollback_checks.append({
            "accepted": m,
            "n_keep": n_keep,
            "trim": trim,
            "prefix_ids": prefix_ids,
            "probe_tok_id": int(probe_tok_id),
            "conv_max_abs_diff": conv_max_diff,
            "state_max_abs_diff": state_max_diff,
            "state_min_cos": state_min_cos,
            "kv_max_abs_diff": kv_max_diff,
            "offset_mismatches": offset_mismatches,
            "clean_top8_ids": cl_t8_ids,
            "rb_top8_ids": rb_t8_ids,
            "clean_top8_logits": cl_t8_logits,
            "rb_top8_logits": rb_t8_logits,
            "top8_ids_exact_match": ids_match,
            "top8_logits_max_abs_diff": top8_logits_max_diff,
            "all_logits_max_abs_diff": all_logits_max_diff,
            "pass": bool(offset_mismatches == 0 and ids_match and state_min_cos > 0.999 and top8_logits_max_diff < 0.1),
        })

    payload = {
        "model_dir": str(model_dir),
        "prompt": args.prompt,
        "token_ids": [int(t) for t in token_ids],
        "num_layers": int(text_cfg.num_hidden_layers),
        "hidden_size": int(text_cfg.hidden_size),
        "mtp_num_tensors": len(mtp_items),
        "mtp_depth": depth,
        "verify_block_size": block_size,
        "h_out_last_l2": float(np.linalg.norm(h_last_np)),
        "h_out_last_head": [float(v) for v in h_last_np[:16]],
        "trunk_top16_ids": trunk_top16_ids[:16],
        "trunk_top16_logits": trunk_top16_logits[:16],
        "next_tok": int(next_tok),
        "mtp_fold_h_l2": mtp_fold_h_l2,
        "mtp_fold_h_head": mtp_fold_h_head,
        "mtp_fold_top1_ids": mtp_fold_top1_ids,
        "mtp_fold_cache_offsets": mtp_fold_cache_offsets,
        "draft_tok_ids": draft_tok_ids,
        "drafts": drafts,
        "mtp_chain_cache_offsets": mtp_chain_cache_offsets,
        "verify_input_ids": verify_input_ids,
        "verify_top1_ids": verify_top1_ids,
        "verify_top8_ids": verify_top8_ids,
        "verify_top8_logits": verify_top8_logits,
        "verify_h_l2": verify_h_l2,
        "verify_h_head": verify_h_head,
        "gdn_snapshot_count": sum(1 for k in gdn_snapshot_kinds if k == "snapshot"),
        "gdn_snapshot_kinds": gdn_snapshot_kinds,
        "rollback_checks": rollback_checks,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    rb_summary = ", ".join(
        f"m={r['accepted']}:{'PASS' if r['pass'] else 'FAIL'}(top8_diff={r['top8_logits_max_abs_diff']:.2e},cos={r['state_min_cos']:.6f},state={r['state_max_abs_diff']:.2e},conv={r['conv_max_abs_diff']:.2e},kv={r['kv_max_abs_diff']:.2e})"
        for r in rollback_checks
    )
    print(
        f"PASS dump-mtp-golden: wrote {out_path} "
        f"(T={len(token_ids)}, mtp_tensors={len(mtp_items)}, next_tok={next_tok}, "
        f"drafts={draft_tok_ids}, verify_top1={verify_top1_ids}, rollback=[{rb_summary}])"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Mistral 5 (NemoChonk) reference checker & golden dumper")
    ap.add_argument("--model-dir", "--model", dest="model_dir", default=DEFAULT_MODEL)
    ap.add_argument("--omlx-root", default=os.environ.get("OMLX_ROOT"), help="Optional path to an omlx checkout for MLX reference comparison")
    ap.add_argument("--check-mxfp4", action="store_true", help="Verify E2M1/E8M0 decode + clamped ReLU2")
    ap.add_argument("--dump-golden", action="store_true", help="Dump oMLX golden logits/trace fixture")
    ap.add_argument("--dump-mtp-golden", action="store_true", help="Dump oMLX golden MTP draft/verify/rollback fixture")
    ap.add_argument("--expert", default="layers.5.experts.0.w1")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--token-ids", default=None, help="Comma-separated token IDs override")
    ap.add_argument("--tokens", default=None, help="Path to JSON file containing token ID array")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--out", default="tests/nemo_golden.json")
    args = ap.parse_args()
    if not (args.check_mxfp4 or args.dump_golden or args.dump_mtp_golden):
        ap.error("pass at least one of --check-mxfp4, --dump-golden, or --dump-mtp-golden")
    if not args.model_dir:
        ap.error("--model / --model-dir is required")
    rc = 0
    if args.check_mxfp4:
        rc |= cmd_check_mxfp4(args)
    if args.dump_golden:
        rc |= cmd_dump_golden(args)
    if args.dump_mtp_golden:
        rc |= cmd_dump_mtp_golden(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
