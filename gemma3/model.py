"""
Gemma3 270M/1B (text-only) in flax nnx inspired by https://github.com/jax-ml/bonsai/
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

import jax
import jax.numpy as jnp
from flax import nnx


class AttentionMode(Enum):
    FULL = "full_attention"
    SLIDE = "sliding_attention"


def _set_attention_modes(global_attn_freq: int, layers: int) -> list[AttentionMode]:
    return [
        AttentionMode.FULL if i % global_attn_freq == 0 else AttentionMode.SLIDE
        for i in range(1, layers + 1)
    ]


@dataclass(frozen=True)
class Gemma3Config:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_hidden_layers: int
    vocab_size: int
    rms_norm_eps: float = 1e-6
    rope_full_theta: float = 1_000_000.0
    rope_full_factor: float = 1.0
    rope_slide_theta: float = 10_000.0
    rope_slide_factor: float = 1.0
    sliding_window: int = 1024
    layer_types: list[AttentionMode] = field(default_factory=list)
    final_logit_softcapping: float | None = None
    attention_bias: bool = False

    @classmethod
    def for_model(cls, size: str) -> "Gemma3Config":
        configs = {
            "270m": cls(
                hidden_size=640,
                intermediate_size=2048,
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=256,
                num_hidden_layers=18,
                vocab_size=262144,
                sliding_window=512,
                layer_types=_set_attention_modes(6, 18),
            ),
            "1b": cls(
                hidden_size=1152,
                intermediate_size=6912,
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=256,
                num_hidden_layers=26,
                vocab_size=262144,
                sliding_window=512,
                layer_types=_set_attention_modes(6, 26),
            ),
        }
        if size not in configs:
            raise ValueError(
                f"Unknown model size {size!r}, expected one of {list(configs)}"
            )
        return configs[size]


class LayerCache(nnx.Module):
    def __init__(
        self, cfg: Gemma3Config, batch_size: int, cache_size: int, dtype: jnp.dtype
    ):
        cache_shape = (batch_size, cache_size, cfg.num_key_value_heads, cfg.head_dim)
        self.k_cache = nnx.Cache(jnp.zeros(cache_shape, dtype=dtype))
        self.v_cache = nnx.Cache(jnp.zeros(cache_shape, dtype=dtype))
        self.size = self.k_cache.shape[1]
        self.cur_ind = nnx.Variable(jnp.zeros((), dtype=jnp.int32))


Cache: TypeAlias = list[LayerCache]


def init_cache(
    cfg: Gemma3Config,
    batch_size: int,
    token_len: int,
    generate_steps: int,
    dtype: jnp.dtype = jnp.bfloat16,
) -> Cache:
    cache_size = 2 ** math.ceil(math.log2(max(token_len + generate_steps, 1)))
    return [
        LayerCache(cfg, batch_size, cache_size, dtype)
        for _ in range(cfg.num_hidden_layers)
    ]


class Gemma3RMSNorm(nnx.Module):
    def __init__(
        self,
        dim: int,
        eps: float,
        *,
        dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.scale = nnx.Param(
            jax.nn.initializers.zeros(rngs.params(), dim, dtype=dtype)
        )
        self.eps = eps

    @jax.named_scope("rms_norm")
    def __call__(self, x):
        dtype = x.dtype
        xf32 = x.astype(jnp.float32)
        out = xf32 * jax.lax.rsqrt(jnp.square(xf32).mean(-1, keepdims=True) + self.eps)
        out = out * (1.0 + self.scale[...].astype(jnp.float32))
        return out.astype(dtype)


class Gemma3TextScaledWordEmbedding(nnx.Module):
    def __init__(self, cfg: Gemma3Config, *, rngs: nnx.Rngs):
        self.weight = nnx.Embed(cfg.vocab_size, cfg.hidden_size, rngs=rngs)
        self.embed_scale = nnx.data(
            jnp.array(cfg.hidden_size**0.5, dtype=jnp.bfloat16).astype(jnp.float32)
        )

    def __call__(self, input_ids):
        return self.weight(input_ids) * self.embed_scale


def _generate_pos_embeddings(positions, head_dim, rope_theta=1_000_000, factor=1.0):
    fraction = jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim
    timescale = rope_theta**fraction
    rotational_frequency = 1.0 / timescale / factor
    sinusoid_inp = jnp.einsum(
        "BT,k->BTk",
        positions,
        rotational_frequency,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.sin(sinusoid_inp), jnp.cos(sinusoid_inp)


def apply_rope(x, sin, cos):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    sin, cos = sin[:, :, None, :], cos[:, :, None, :]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(
        x.dtype
    )


def compute_positions_from_segment_ids(seg_ids):
    return jax.vmap(
        lambda row: jnp.where(
            row != 0, jnp.arange(seg_ids.shape[1]) - jnp.argmax(row), 2**30
        )
    )(seg_ids)


class Gemma3Attention(nnx.Module):
    def __init__(self, config: Gemma3Config, layer_idx: int, *, rngs: nnx.Rngs):
        self.head_dim = config.head_dim
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        bias = config.attention_bias
        self.q_proj = nnx.Linear(config.hidden_size, q_dim, use_bias=bias, rngs=rngs)
        self.k_proj = nnx.Linear(config.hidden_size, kv_dim, use_bias=bias, rngs=rngs)
        self.v_proj = nnx.Linear(config.hidden_size, kv_dim, use_bias=bias, rngs=rngs)
        self.o_proj = nnx.Linear(q_dim, config.hidden_size, use_bias=bias, rngs=rngs)
        self.q_norm = Gemma3RMSNorm(config.head_dim, config.rms_norm_eps, rngs=rngs)
        self.k_norm = Gemma3RMSNorm(config.head_dim, config.rms_norm_eps, rngs=rngs)
        use_sliding = config.layer_types[layer_idx] == AttentionMode.SLIDE
        self.rope_theta = (
            config.rope_slide_theta if use_sliding else config.rope_full_theta
        )
        self.factor = (
            config.rope_slide_factor if use_sliding else config.rope_full_factor
        )

    def __call__(self, x, cache, segment_ids, *, mask=None):
        new_shape = (*x.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).reshape(new_shape))
        k = self.k_norm(self.k_proj(x).reshape(new_shape))
        v = self.v_proj(x).reshape(new_shape)

        position_ids = (
            compute_positions_from_segment_ids(segment_ids) + cache.cur_ind[...]
        )
        sin, cos = _generate_pos_embeddings(
            position_ids, self.head_dim, self.rope_theta, factor=self.factor
        )
        q = apply_rope(q, sin, cos)
        k = apply_rope(k, sin, cos)

        cache_dtype = cache.k_cache[...].dtype
        cache.k_cache.set_value(
            jax.lax.dynamic_update_slice_in_dim(
                cache.k_cache[...],
                k.astype(cache_dtype),
                cache.cur_ind[...],
                axis=1,
            )
        )
        cache.v_cache.set_value(
            jax.lax.dynamic_update_slice_in_dim(
                cache.v_cache[...],
                v.astype(cache_dtype),
                cache.cur_ind[...],
                axis=1,
            )
        )

        attn_out = jax.nn.dot_product_attention(
            q.astype(cache_dtype),
            cache.k_cache[...],
            cache.v_cache[...],
            mask=mask,
        )

        cache.cur_ind.set_value(cache.cur_ind[...] + x.shape[1])
        return self.o_proj(attn_out.reshape(*x.shape[:-1], -1))


class Gemma3MLP(nnx.Module):
    def __init__(self, config: Gemma3Config, *, rngs: nnx.Rngs):
        hs, ims = config.hidden_size, config.intermediate_size
        self.gate_proj = nnx.Linear(hs, ims, use_bias=False, rngs=rngs)
        self.up_proj = nnx.Linear(hs, ims, use_bias=False, rngs=rngs)
        self.down_proj = nnx.Linear(ims, hs, use_bias=False, rngs=rngs)

    def __call__(self, x):
        return self.down_proj(jax.nn.gelu(self.gate_proj(x)) * self.up_proj(x))


class Gemma3DecoderLayer(nnx.Module):
    def __init__(self, config: Gemma3Config, layer_idx: int, *, rngs: nnx.Rngs):
        self.self_attn = Gemma3Attention(config=config, layer_idx=layer_idx, rngs=rngs)
        self.mlp = Gemma3MLP(config, rngs=rngs)

        norm_kwargs = dict(dim=config.hidden_size, eps=config.rms_norm_eps, rngs=rngs)
        self.input_layernorm = Gemma3RMSNorm(**norm_kwargs)
        self.post_attention_layernorm = Gemma3RMSNorm(**norm_kwargs)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(**norm_kwargs)
        self.post_feedforward_layernorm = Gemma3RMSNorm(**norm_kwargs)

        self.perturbation = nnx.Perturbation(
            jnp.zeros(config.hidden_size, dtype=jnp.bfloat16)
        )
        self.capture_hidden = False

    def __call__(self, x, cache, segment_ids, mask):
        res = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, cache, segment_ids, mask=mask)
        x = self.post_attention_layernorm(x)
        x = res + x

        res = x
        x = self.pre_feedforward_layernorm(x)
        x = self.mlp(x)
        x = self.post_feedforward_layernorm(x)
        x = x + res
        x = self.perturb("perturbation", x)

        if self.capture_hidden:
            self.sow(
                nnx.Intermediate,
                "hidden",
                x,
                reduce_fn=lambda _, v: v,
                init_fn=lambda: None,
            )

        return x


class Gemma3TextModel(nnx.Module):
    def __init__(self, config: Gemma3Config, *, rngs: nnx.Rngs):
        self.config = config
        self.layers = nnx.List(
            [
                Gemma3DecoderLayer(config, layer_idx, rngs=rngs)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps, rngs=rngs)

    def __call__(self, x, cache, segment_ids, sliding_mask, causal_mask):
        for lt, c, layer in zip(self.config.layer_types, cache, self.layers):
            mask = sliding_mask if lt == AttentionMode.SLIDE else causal_mask
            x = layer(x, c, segment_ids, mask)
        x = self.norm(x)
        return x


def _make_masks(layer_cache: LayerCache, num_tokens: int, slide_size: int):
    dist = jnp.arange(num_tokens)[:, None] - jnp.arange(layer_cache.size)[None, :]
    causal = dist >= -layer_cache.cur_ind
    return causal, causal & (dist < slide_size)


class Gemma3Model(nnx.Module):
    def __init__(self, cfg: Gemma3Config, *, rngs: nnx.Rngs):
        self.config = cfg
        self.embed_tokens = Gemma3TextScaledWordEmbedding(cfg, rngs=rngs)
        self.language_model = Gemma3TextModel(cfg, rngs=rngs)

    def __call__(self, input_ids, *, cache, segment_ids):
        num_tokens = input_ids.shape[1]
        causal_mask, sliding_mask = _make_masks(
            cache[0], num_tokens, self.config.sliding_window
        )
        x = self.embed_tokens(input_ids)
        x = self.language_model(x, cache, segment_ids, sliding_mask, causal_mask)
        logits = self.embed_tokens.weight.attend(x)
        if self.config.final_logit_softcapping is not None:
            logits = logits / self.config.final_logit_softcapping
            logits = jnp.tanh(logits)
            logits = logits * self.config.final_logit_softcapping
        return logits

    @classmethod
    def from_pretrained(
        cls, model_name_or_size: str, config: Gemma3Config | None = None
    ):
        from huggingface_hub import snapshot_download

        from gemma3.params import MODEL_IDS, create_from_safetensors

        if model_name_or_size in MODEL_IDS:
            model_id = MODEL_IDS[model_name_or_size]
            config = config or Gemma3Config.for_model(model_name_or_size)
        else:
            model_id = model_name_or_size
            if config is None:
                raise ValueError("Must provide config for custom model IDs")

        ckpt_path = snapshot_download(repo_id=model_id, allow_patterns="*.safetensors")
        return create_from_safetensors(ckpt_path, config)


def sample(logits, temperature, top_k, rng):
    """Sample a token from logits (batch, vocab)."""
    logits = logits.astype(jnp.float32)
    if temperature == 0:
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)
    logits = logits / temperature
    if top_k > 0:
        top_vals, top_idx = jax.lax.top_k(logits, top_k)
        chosen = jax.random.categorical(rng, top_vals, axis=-1)
        return top_idx[jnp.arange(logits.shape[0]), chosen].astype(jnp.int32)
    return jax.random.categorical(rng, logits, axis=-1).astype(jnp.int32)


def apply_repetition_penalty(logits, generated, num_valid, penalty):
    """Penalize already-generated tokens using a fixed-size buffer."""
    valid = jnp.arange(generated.shape[0]) < num_valid
    ids = jnp.where(valid, generated, 0)
    seen = jnp.zeros(logits.shape[-1]).at[ids].add(valid.astype(jnp.float32)) > 0
    penalized = jnp.where(logits > 0, logits / penalty, logits * penalty)
    return jnp.where(seen, penalized, logits)


@nnx.jit
def forward(model, cache, input_ids, segment_ids):
    return model(input_ids, cache=cache, segment_ids=segment_ids)[:, -1, :]


def generate(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 50,
    repetition_penalty: float = 1.2,
    seed: int = 0,
) -> str:
    token_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = jnp.array([token_ids], dtype=jnp.int32)
    segment_ids = jnp.ones_like(input_ids)
    cache = init_cache(
        model.config,
        batch_size=1,
        token_len=len(token_ids),
        generate_steps=max_new_tokens,
    )
    eos_id = jnp.int32(tokenizer.eos_token_id)
    eot_id = jnp.int32(tokenizer.convert_tokens_to_ids("<end_of_turn>"))
    rng = jax.random.key(seed)
    generated = jnp.zeros(max_new_tokens, dtype=jnp.int32)

    # Prefill
    logits = forward(model, cache, input_ids, segment_ids)
    rng, key = jax.random.split(rng)
    token = sample(logits, temperature, top_k, key)
    generated = generated.at[0].set(token[0])
    num_tokens = 1

    # Decode
    seg = jnp.ones((1, 1), dtype=jnp.int32)
    for _ in range(max_new_tokens - 1):
        logits = forward(model, cache, token[None, :], seg)
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty(
                logits[0], generated, num_tokens, repetition_penalty
            )[None]
        rng, key = jax.random.split(rng)
        token = sample(logits, temperature, top_k, key)
        if bool((token[0] == eos_id) | (token[0] == eot_id)):
            break
        generated = generated.at[num_tokens].set(token[0])
        num_tokens += 1

    tokens = generated[:num_tokens].tolist()
    return tokenizer.decode(tokens, skip_special_tokens=True)
