"""HuggingFace safetensors weight loader for Gemma 3 (text-only, 270m/1b)."""

import re
from enum import Enum
from pathlib import Path

import jax
import jax.numpy as jnp
import safetensors.flax as safetensors
from flax import nnx

from gemma3.model import Gemma3Model, Gemma3Config

MODEL_IDS = {
    "270m": "google/gemma-3-270m-it",
    "1b": "google/gemma-3-1b-it",
}


def _map_key(mapping, source_key):
    subs = [
        (re.sub(pat, repl, source_key), transform)
        for pat, (repl, transform) in mapping.items()
        if re.match(pat, source_key)
    ]
    if not subs:
        return None, None
    return subs[0]


def _leaf_value(leaf):
    return leaf.get_value() if hasattr(leaf, "get_value") else leaf


def _replace_leaf(leaf, value):
    return leaf.replace(value) if hasattr(leaf, "replace") else value


def _apply_transform(tensor, transform):
    if transform is None:
        return tensor

    permute, reshape, reshape_first = transform
    if reshape_first and reshape is not None:
        tensor = tensor.reshape(reshape)
    if permute:
        tensor = tensor.transpose(permute)
    if not reshape_first and reshape is not None:
        tensor = tensor.reshape(reshape)
    return tensor


# Key mapping for text-only 270m/1b HuggingFace safetensors.
# These models use "model.X" prefix (not "language_model.model.X").
def _get_key_mapping():
    class T(Enum):
        DEFAULT = None
        LINEAR = ((1, 0), None, False)

    return {
        r"^model\.embed_tokens\.weight$": (
            r"embed_tokens\.weight\.embedding",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.input_layernorm\.weight$": (
            r"language_model\.layers\.\1\.input_layernorm\.scale",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$": (
            r"language_model\.layers\.\1\.mlp\.down_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.layers\.(\d+)\.mlp\.gate_proj\.weight$": (
            r"language_model\.layers\.\1\.mlp\.gate_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.layers\.(\d+)\.mlp\.up_proj\.weight$": (
            r"language_model\.layers\.\1\.mlp\.up_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$": (
            r"language_model\.layers\.\1\.post_attention_layernorm\.scale",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.post_feedforward_layernorm\.weight$": (
            r"language_model\.layers\.\1\.post_feedforward_layernorm\.scale",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.pre_feedforward_layernorm\.weight$": (
            r"language_model\.layers\.\1\.pre_feedforward_layernorm\.scale",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.self_attn\.k_norm\.weight$": (
            r"language_model\.layers\.\1\.self_attn\.k_norm\.scale",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.self_attn\.k_proj\.weight$": (
            r"language_model\.layers\.\1\.self_attn\.k_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$": (
            r"language_model\.layers\.\1\.self_attn\.o_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.layers\.(\d+)\.self_attn\.q_norm\.weight$": (
            r"language_model\.layers\.\1\.self_attn\.q_norm\.scale",
            T.DEFAULT,
        ),
        r"^model\.layers\.(\d+)\.self_attn\.q_proj\.weight$": (
            r"language_model\.layers\.\1\.self_attn\.q_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.layers\.(\d+)\.self_attn\.v_proj\.weight$": (
            r"language_model\.layers\.\1\.self_attn\.v_proj\.kernel",
            T.LINEAR,
        ),
        r"^model\.norm\.weight$": (
            r"language_model\.norm\.scale",
            T.DEFAULT,
        ),
    }


def create_from_safetensors(file_dir: str, cfg: Gemma3Config) -> Gemma3Model:
    files = list(Path(file_dir).expanduser().glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors found in {file_dir}")

    tensor_dict = {}
    for f in files:
        tensor_dict |= safetensors.load_file(str(f))

    model = nnx.eval_shape(lambda: Gemma3Model(cfg, rngs=nnx.Rngs(0)))
    graph_def, abs_state = nnx.split(model)
    flat_state = dict(nnx.to_flat_state(abs_state))

    mapping = _get_key_mapping()
    loaded = 0
    for st_key, tensor in tensor_dict.items():
        jax_key, transform = _map_key(mapping, st_key)
        if jax_key is None:
            continue
        path = tuple(int(p) if p.isdigit() else p for p in jax_key.split(r"\."))
        try:
            leaf = flat_state[path]
            tensor = _apply_transform(tensor, transform.value)
            value = _leaf_value(leaf)
            if tensor.shape != value.shape:
                raise ValueError(
                    f"Shape mismatch for {st_key}: {tensor.shape} vs {value.shape}"
                )
            flat_state[path] = _replace_leaf(leaf, tensor.astype(value.dtype))
            loaded += 1
        except (KeyError, ValueError) as e:
            print(f"Warning: skipping {st_key}: {e}")

    embed_scale_path = ("embed_tokens", "embed_scale")
    embed_scale_leaf = flat_state[embed_scale_path]
    embed_scale_value = _leaf_value(embed_scale_leaf)
    if isinstance(embed_scale_value, jax.ShapeDtypeStruct):
        embed_scale = jnp.array(cfg.hidden_size**0.5, dtype=jnp.bfloat16).astype(
            jnp.float32
        )
        flat_state[embed_scale_path] = _replace_leaf(embed_scale_leaf, embed_scale)

    for path, leaf in tuple(flat_state.items()):
        value = _leaf_value(leaf)
        if path[-1] == "perturbation" and isinstance(value, jax.ShapeDtypeStruct):
            flat_state[path] = _replace_leaf(
                leaf, jnp.zeros(value.shape, dtype=value.dtype)
            )

    missing = [
        ".".join(str(p) for p in path)
        for path, leaf in flat_state.items()
        if isinstance(_leaf_value(leaf), jax.ShapeDtypeStruct)
    ]
    if missing:
        raise RuntimeError(f"Weight not loaded: {missing[0]}")

    print(f"Loaded {loaded} tensors from safetensors")
    return nnx.merge(graph_def, nnx.from_flat_state(flat_state))
