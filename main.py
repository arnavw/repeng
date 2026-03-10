import sys

from transformers import AutoTokenizer

from control import ControlModel, ControlVector, make_dataset
from experiments import EXPERIMENTS
from gemma3.model import Gemma3Model, generate


def main():
    model = Gemma3Model.from_pretrained("1b")
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
    ctrl_model = ControlModel(model)

    names = sys.argv[1:] or [e["name"] for e in EXPERIMENTS]
    by_name = {e["name"]: e for e in EXPERIMENTS}

    for name in names:
        exp = by_name[name]
        suffixes = exp["suffixes"]

        dataset = make_dataset(
            template=exp["template"],
            positive_personas=exp["positive_personas"],
            negative_personas=exp["negative_personas"],
            suffixes=suffixes,
            tokenizer=tokenizer,
            truncation_max_tokens=20,
        )
        print(f"\n=== Training '{name}' control vector ({len(dataset)} pairs) ===")
        vector = ControlVector.train(model, tokenizer, dataset)
        print(f"Trained vector with {len(vector.directions)} layer directions")

        prompt = exp["prompt"]
        print(f"\n=== Baseline ===")
        print(generate(model, tokenizer, prompt, temperature=0, max_new_tokens=128))

        for coeff in exp["coeffs"]:
            ctrl_model.set_control(vector, coeff=coeff)
            sign = "++" if coeff > 0 else "--"
            print(f"\n=== {sign}{name} (coeff={coeff}) ===")
            print(
                generate(
                    ctrl_model, tokenizer, prompt, temperature=0, max_new_tokens=128
                )
            )


if __name__ == "__main__":
    main()
