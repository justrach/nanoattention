"""A fresh decoder, using MLX-LM's Llama equations only. No hub or remote loader."""

import json
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.llama import ModelArgs
from .backend import FireModel as Model
from mlx.utils import tree_flatten, tree_map

CONFIG = dict(
    model_type="llama",
    hidden_size=3072,
    num_hidden_layers=32,
    num_attention_heads=24,
    num_key_value_heads=4,
    intermediate_size=7680,
    vocab_size=8192,
    max_position_embeddings=4096,
    rope_theta=10000.0,
    tie_word_embeddings=True,
    rms_norm_eps=1e-5,
)


def fresh(config=CONFIG):
    model = Model(ModelArgs(**config))
    # Scale each residual branch at initialization. Every layer remains trainable.
    scale = (2 * config["num_hidden_layers"]) ** -0.5
    for layer in model.layers:
        layer.self_attn.o_proj.weight *= scale
        layer.mlp.down_proj.weight *= scale
    return model


def load_model(checkpoint):
    folder = Path(checkpoint)
    config = json.loads((folder / "config.json").read_text())
    model = Model(ModelArgs(**config))
    model.load_weights(str(folder / "model.safetensors"), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def bf16(params):
    return tree_map(lambda p: p.astype(mx.bfloat16), params)


def save_model(folder, params, config=CONFIG):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    temp = folder / "new.safetensors"
    mx.save_safetensors(str(temp), dict(tree_flatten(bf16(params))))
    temp.replace(folder / "model.safetensors")
