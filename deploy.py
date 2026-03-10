import modal

hf_cache_vol = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
HF_CACHE_DIR = "/root/.cache/huggingface"
hf_secret = modal.Secret.from_name("my-huggingface-secret")

MODEL_IDS = ["google/gemma-3-1b-it"]


def download_models() -> None:
    from huggingface_hub import snapshot_download

    for repo_id in MODEL_IDS:
        snapshot_download(repo_id=repo_id, allow_patterns="*.safetensors")
        print(f"Downloaded {repo_id}")
    hf_cache_vol.commit()


image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-base-ubuntu22.04", add_python="3.13")
    .entrypoint([])
    .uv_sync()
    .run_function(
        download_models,
        secrets=[hf_secret],
        volumes={HF_CACHE_DIR: hf_cache_vol},
    )
    .add_local_python_source("control", "main", "gemma3")
    .add_local_dir(
        "experiments",
        remote_path="/root/experiments",
    )
)

app = modal.App("repeng", image=image, secrets=[hf_secret])


@app.function(
    gpu="L40S",
    timeout=30 * 60,
    volumes={HF_CACHE_DIR: hf_cache_vol},
)
def run_main(names: list[str]):
    import sys

    sys.argv = ["main"] + names

    from main import main

    main()


@app.local_entrypoint()
def entrypoint(*names: str):
    run_main.remote(list(names))
