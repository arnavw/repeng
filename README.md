# Control Vectors

I read [this interesting post](https://vgel.me/posts/representation-engineering/) about using control vectors to steer LLM behavior in a different way than prompt engineering or finetuning and wanted to try it myself.

## How it works

- Make a dataset of contrasting prompt pairs: `pos = "act happy"`, `neg = "act sad"`
- Run the model forward on each and collect the last token's hidden state at every layer → `h_pos`, `h_neg`
- Subtract to isolate what changed: `diff = h_pos - h_neg` (removes shared context, keeps only the concept)
- Repeat across many pairs, then run PCA on all the `diff` vectors → first principal component = control vector `v` for that layer
- At inference, add `v * coeff` to each layer's hidden state to steer behavior (positive coeff = more happy, negative = more sad)

## Usage

```bash
# Run all experiments locally
uv run python main.py

# Run specific experiments
uv run python main.py happy creative trippy

# Run on modal on L40S
uv run modal run deploy.py happy creative trippy
```
