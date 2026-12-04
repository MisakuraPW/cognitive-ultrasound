"""Fetch the pinned public EchoLVFM linear backbone and its original codec."""
import argparse
import hashlib
from pathlib import Path
import subprocess

CODE = "5cde23bbb504d6f32cf28f3b034ba773b6dc48c5"
FLOW = "b535fa2e31891fbd176b9aa9542233cdadffb89d"
VAE = "764859b3d2cf82a12b285fd803b41d6650a2e354"
CODE_PATH = "EngEmmanuel/EchoLVFM"
FLOW_PATH = f"EngEmmanuel/EchoLVFM-Weights/resolve/{FLOW}/linear"
VAE_PATH = f"HReynaud/EchoFlow/resolve/{VAE}/vae/avae-4f4"


def source(path):
    return (f"https://raw.githubusercontent.com/{CODE_PATH}/{CODE}/{path}",
            f"https://cdn.jsdelivr.net/gh/{CODE_PATH}@{CODE}/{path}")


def hub(path):
    return (f"https://huggingface.co/{path}", f"https://hf-mirror.com/{path}")


FILES = {
    "model.py": ("60f7d50ce79a0347b89899adbe4e1b585cfad40985f544925c52a3ccc878f322", source("src/model.py")),
    "camus_scaling.pt": ("49d12c9f88f69e49fc7a99bc398b81cf3288f229e651214f8ac6a19fc0adf1ef",
                         source("sample_data/CAMUS_Latents_4f4/CAMUS_Scaling_4f4.pt")),
    "linear.yaml": ("0556be11516f0b202fd9f85a80070f66b32d1781", hub(f"{FLOW_PATH}/config.yaml")),
    "linear.safetensors": ("b84157df655090eddc491dd5dbf3b432ff207d7ae2f6c220ae0b13cc5a048344",
                           hub(f"{FLOW_PATH}/model.safetensors")),
    "vae/config.json": ("c35e24d1543134f6dfa89791ba5e0b291f558c66", hub(f"{VAE_PATH}/config.json")),
    "vae/diffusion_pytorch_model.safetensors": (
        "33f15c37d3b85190cf5b5da3ed5dd1b53653232b6adecf6fe8a9f3cad843fb6a",
        hub(f"{VAE_PATH}/diffusion_pytorch_model.safetensors"),
    ),
}


def checksum(path, expected):
    if len(expected) == 40:
        content = path.read_bytes()
        header = f"blob {len(content)}\0".encode()
        return hashlib.sha1(header + content).hexdigest()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(root):
    for filename, (expected, urls) in FILES.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        if not path.exists():
            for url in urls:
                rc = subprocess.run(["curl", "-fsSL", "--connect-timeout", "8", "--max-time", "300",
                                     "--retry", "1", "--output", str(partial), url]).returncode
                if rc == 0 and checksum(partial, expected) == expected:
                    partial.replace(path)
                    break
            else:
                raise RuntimeError(f"Verified download unavailable: {filename}")
        if checksum(path, expected) != expected:
            raise ValueError(f"Unexpected hash: {path}")
        print("ECHOLVFM_ASSET_OK", filename, expected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
