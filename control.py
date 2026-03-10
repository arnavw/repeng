import dataclasses
from collections import defaultdict

import jax
import jax.numpy as jnp
from flax import nnx
from tqdm import tqdm

from gemma3.model import init_cache

_PADDING_ID = 0


@dataclasses.dataclass
class DatasetEntry:
    positive: str
    negative: str


@dataclasses.dataclass
class ControlVector:
    directions: dict[int, jnp.ndarray]

    @classmethod
    def train(
        cls,
        model,
        tokenizer,
        dataset: list[DatasetEntry],
        *,
        batch_size: int = 32,
        method: str = "pca_diff",
        hidden_layers: list[int] | None = None,
    ) -> "ControlVector":
        return train_control_vector(
            model,
            tokenizer,
            dataset,
            batch_size=batch_size,
            method=method,
            hidden_layers=hidden_layers,
        )


class ControlModel(nnx.Module):
    def __init__(self, model, layer_ids: list[int] | None = None):
        self.model = model
        self.layer_ids = layer_ids

    def __getattr__(self, name):
        return getattr(self.model, name)

    def set_control(self, vector: ControlVector, coeff: float = 1.0):
        set_control(self.model, vector, coeff=coeff, layer_ids=self.layer_ids)

    def reset(self):
        reset_control(self.model)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


@nnx.jit
def _forward_hiddens(model, cache, input_ids, segment_ids):
    return model(input_ids, cache=cache, segment_ids=segment_ids)


def train_control_vector(
    model,
    tokenizer,
    dataset: list[DatasetEntry],
    *,
    batch_size: int = 32,
    method: str = "pca_diff",
    hidden_layers: list[int] | None = None,
) -> ControlVector:
    if hidden_layers is None:
        hidden_layers = list(range(1, model.config.num_hidden_layers))

    # Interleave pos/neg: [pos0, neg0, pos1, neg1, ...]
    interleaved = []
    for entry in dataset:
        interleaved.append(entry.positive)
        interleaved.append(entry.negative)

    all_hiddens = get_hiddens(
        model,
        tokenizer,
        interleaved,
        batch_size=batch_size,
        hidden_layers=hidden_layers,
    )

    directions = {}
    for layer_idx in all_hiddens:
        h = all_hiddens[layer_idx]
        pos_h = h[::2]
        neg_h = h[1::2]

        if method == "pca_diff":
            diffs = pos_h - neg_h
            diffs_centered = diffs - diffs.mean(axis=0)
            _, _, Vt = jnp.linalg.svd(diffs_centered, full_matrices=False)
            direction = Vt[0]
        elif method == "pca_center":
            center = (pos_h + neg_h) / 2
            train = jnp.concatenate([pos_h - center, neg_h - center], axis=0)
            _, _, Vt = jnp.linalg.svd(train, full_matrices=False)
            direction = Vt[0]
        else:
            raise ValueError(f"Unknown method: {method}")

        mag = jnp.linalg.norm(direction)
        direction_norm = direction / mag
        pos_proj = pos_h @ direction_norm
        neg_proj = neg_h @ direction_norm
        direction = jnp.where(
            jnp.mean(pos_proj < neg_proj) > 0.5, -direction, direction
        )
        directions[layer_idx] = direction

    return ControlVector(directions=directions)


def set_control(
    model,
    vector: ControlVector,
    coeff: float = 1.0,
    layer_ids: list[int] | None = None,
) -> None:
    reset_control(model)
    if layer_ids is None:
        layer_ids = list(vector.directions.keys())
    for i, layer in enumerate(model.language_model.layers):
        if i in layer_ids and i in vector.directions:
            layer.perturbation[...] = jnp.array(
                vector.directions[i] * coeff * model.config.hidden_size**0.5,
                dtype=jnp.bfloat16,
            )


def reset_control(model) -> None:
    ps = nnx.state(model, nnx.Perturbation)
    nnx.update(model, jax.tree.map(jnp.zeros_like, ps))


def make_dataset(
    template: str,
    positive_personas: list[str],
    negative_personas: list[str],
    suffixes: list[str],
    tokenizer=None,
    *,
    truncation_max_tokens: int | None = None,
) -> list[DatasetEntry]:
    dataset = []
    for pos_persona, neg_persona in zip(positive_personas, negative_personas):
        pos_prefix = template.format(persona=pos_persona)
        neg_prefix = template.format(persona=neg_persona)

        if tokenizer is not None:
            truncated = []
            for suffix in suffixes:
                tokens = tokenizer.encode(suffix, add_special_tokens=False)
                max_t = truncation_max_tokens or len(tokens)
                for i in range(1, min(len(tokens), max_t) + 1):
                    truncated.append(
                        tokenizer.decode(tokens[:i], skip_special_tokens=True)
                    )
            use_suffixes = truncated
        else:
            use_suffixes = suffixes

        for suffix in use_suffixes:
            dataset.append(
                DatasetEntry(
                    positive=f"{pos_prefix} {suffix}",
                    negative=f"{neg_prefix} {suffix}",
                )
            )

    return dataset


def get_hiddens(
    model,
    tokenizer,
    texts: list[str],
    *,
    batch_size: int = 32,
    hidden_layers: list[int] | None = None,
) -> dict[int, jnp.ndarray]:
    layers_to_extract = set(
        hidden_layers
        if hidden_layers is not None
        else range(model.config.num_hidden_layers)
    )

    # Enable hidden capture for target layers
    model.set_attributes(raise_if_not_found=False, capture_hidden=False)
    for i in layers_to_extract:
        model.language_model.layers[i].capture_hidden = True

    # Pre-tokenize all texts to find global max_seq_len
    encoded = tokenizer(
        texts, return_tensors="np", padding=True, add_special_tokens=True
    )
    all_tokens = jnp.array(encoded["input_ids"])
    attention_mask = jnp.array(encoded["attention_mask"])
    all_segment_ids = attention_mask.astype(jnp.int32)
    all_seq_lengths = attention_mask.sum(axis=1).astype(jnp.int32)
    n_texts = len(texts)

    # Allocate cache once, reuse across batches
    cache = init_cache(
        model.config,
        batch_size=batch_size,
        token_len=all_tokens.shape[1],
        generate_steps=0,
    )

    all_hiddens: dict[int, list[jnp.ndarray]] = defaultdict(list)

    for batch_start in tqdm(range(0, n_texts, batch_size), desc="Extracting hiddens"):
        batch_end = min(batch_start + batch_size, n_texts)
        actual_batch_size = batch_end - batch_start

        batch_tokens = all_tokens[batch_start:batch_end]
        batch_segment_ids = all_segment_ids[batch_start:batch_end]
        batch_seq_lengths = all_seq_lengths[batch_start:batch_end]

        # Pad last batch to batch_size for consistent JIT shapes
        if actual_batch_size < batch_size:
            pad_count = batch_size - actual_batch_size
            batch_tokens = jnp.pad(batch_tokens, ((0, pad_count), (0, 0)))
            batch_segment_ids = jnp.pad(batch_segment_ids, ((0, pad_count), (0, 0)))

        # Reset cache cur_ind (stale k/v is masked by causal attention)
        for layer_cache in cache:
            layer_cache.cur_ind.value = jnp.zeros((), dtype=jnp.int32)

        _forward_hiddens(model, cache, batch_tokens, batch_segment_ids)

        intermediates = nnx.pop(
            model, nnx.All(nnx.Intermediate, nnx.Not(nnx.Perturbation))
        )

        for i in layers_to_extract:
            hidden_state = (
                intermediates["language_model"]["layers"][i]["hidden"]
                .get_value()
                .astype(jnp.float32)
            )
            last_token_hiddens = hidden_state[
                jnp.arange(actual_batch_size), batch_seq_lengths - 1
            ]
            all_hiddens[i].append(last_token_hiddens)

    model.set_attributes(raise_if_not_found=False, capture_hidden=False)
    return {k: jnp.concatenate(v, axis=0) for k, v in all_hiddens.items()}
