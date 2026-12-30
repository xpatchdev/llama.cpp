import os
import subprocess


def hardware():
    if os.getenv("NOSH_NVIDIA") != "1":
        return "CPU"
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=4, check=True)
    except (OSError, subprocess.SubprocessError):
        return "GPU information unavailable"
    return " | ".join(query.stdout.splitlines()) + " | CUDA " + os.getenv("CUDA_VERSION", "unknown")
