import os
from pathlib import Path
import re
import shutil
import subprocess

from menu import choose, heading


NAME = "llama.cpp"
ROOT = Path(os.getenv("LLAMA_CPP_MODEL_DIR", "models"))


def unavailable():
    for binary in ("llama-cli", "llama-server"):
        if not shutil.which(binary):
            return f"Missing {binary}"


def models():
    return [path for path in sorted(ROOT.rglob("*")) if is_model(path)]


def is_model(path):
    name = path.name.lower()
    if not name.endswith(".gguf") or name.startswith(("ggml-vocab-", "projector-")) or "mmproj" in name:
        return False
    shard = re.search(r"-(\d{5})-of-\d{5}\.gguf$", name)
    if shard and shard[1] != "00001":
        return False
    return path.is_file() and os.access(path, os.R_OK)


def label(path):
    name = re.sub(r"[-.](I?Q\d[\w-]*|BF16|F16|F32)$", r"   \1", path.stem, flags=re.I)
    return f"{name}   {path.stat().st_size / 2**30:.2f} GiB"


def launch(path, server):
    args = ["llama-server" if server else "llama-cli", "--offline", "--model", str(path)]
    if os.getenv("NOSH_NVIDIA") == "1":
        devices = subprocess.check_output([args[0], "--list-devices"], text=True, stderr=subprocess.STDOUT)
        if not re.search(r"^\s*CUDA\d+:", devices, re.M):
            print("CUDA unavailable. Check nvidia-smi or disable NVIDIA in DEV host access.")
            return
        args.extend(["--gpu-layers", "auto"])
    else:
        args.extend(["--device", "none", "--gpu-layers", "0"])
    if server:
        args.extend(["--host", "0.0.0.0", "--port", "8080"])
        print("API server at http://127.0.0.1:8080 (default mapping). Press Ctrl+C to stop.", flush=True)
    subprocess.run(args, check=True)


def run():
    while True:
        heading(NAME)
        paths = models()
        if not paths:
            print(f"  No GGUF models found in {ROOT}.")
        choices = {str(i): label(path) for i, path in enumerate(paths, 1)}
        if len(set(choices.values())) != len(paths):
            choices = {str(i): f"{label(path)}   {path.parent.relative_to(ROOT)}" for i, path in enumerate(paths, 1)}
        choices.update(R="Refresh", B="Back")
        choice = choose(choices, "Select model")
        if choice == "B":
            return
        if choice == "R":
            continue
        path = paths[int(choice) - 1]
        heading(f"{NAME} / {path.name}")
        action = choose({"1": "Chat", "2": "API server", "I": "Model information", "B": "Back"}, "Action")
        if action == "I":
            print(f"  GGUF file  {path.resolve()}\n  File size  {path.stat().st_size:,} bytes")
        elif action != "B":
            try:
                launch(path, action == "2")
            except KeyboardInterrupt:
                print()
            except subprocess.CalledProcessError as error:
                print(f"  {error.cmd[0]} exited with status {error.returncode}.")
