# llama.cpp 1.2.0 in Nosh

Run these commands from the llama.cpp directory using the updated Nosh launcher.
Provide Docker with Buildx and the selected CUDA Ubuntu 24.04 devel and runtime images locally
and Ubuntu packages. After a clean install, register this project with Guard
before building. Run `nosh setup --rebuild` if you need to rebuild the UI.

```sh
nosh setup
```

Review the three linked recipes, `.nosh/docker/Dockerfile`, its ignore
files and `.nosh/serve.sh`. Choose **Save project** and then **Approve and
save project**. Run `nosh setup pull` to export the approved manifest and
revision. The project has no NET or EXEC policy enabled.

Use **Project → RUN → Settings → Local inference** to select one GGUF file.
The default is `models/model.gguf`. For a model outside this directory, save
its absolute path in **Settings → Host configuration → Host → Run Model File**
and select **Private host file** in RUN. The model stays on disk and is
mounted read-only. The server runs offline with the HTTP API and no chat UI.

## Compose and test

```sh
nosh setup compose dev
nosh setup build build
tar -tzf build-nosh.tar.gz
nosh setup compose run
```

BUILD compiles the CPU and CUDA backends, server and CLI, then exports them
under `bin/` in the archive. RUN copies the binaries from the same Dockerfile
build stage. Recompose RUN after editing source. Compilation needs no physical
GPU. CPU inference uses the same CUDA runtime image with GPU access disabled.

DEV and RUN initially request all NVIDIA GPUs. For CPU-only hosts, clear
**NVIDIA GPU** in each environment's **Settings → Host access** and save.
For GPU testing, keep Compute and Utility enabled, provide the NVIDIA
Container Toolkit configured for Docker, and check the host driver first.

```sh
nvidia-smi
docker info --format '{{json .Runtimes}}'
nosh setup start dev
```

Inside DEV run `nvcc --version` and, with NVIDIA enabled, `nvidia-smi`.
Exit DEV and stop its container before starting RUN. The two environments
use the same workspace container name. From the host, if DEV is still running,
verify its workspace label before stopping it.

```sh
docker inspect --format '{{index .Config.Labels "io.notty.setup.workspace"}}' llama.cpp
docker stop llama.cpp
nosh setup start run
```

From a second terminal, after loading finishes, check the default port.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","n_predict":8}'
```

Expect healthy status, a listed model and a completion. Stop RUN, toggle
**NVIDIA GPU**, save and start again to test the other backend. Check server
logs for CUDA device discovery and offloaded layers or CPU-only execution.
An unavailable CUDA device stops a GPU launch. No image rebuild is needed
when switching modes.

## CUDA selection

Setup compares the driver ceiling with the application's reviewed GPU targets.
CUDA 12.5.1 is the compilation default. CUDA 12.8.1 adds native SM 120.
The host nvcc version does not select the toolkit. Check the CUDA summary
before composing. A missing local base image must be provided separately.

To extend support, edit the NoshCUDA lines in the shared Dockerfile. Add a
pinned release with its full real (native) and virtual (PTX) target lists.
Check that both NVIDIA image tags exist and llama.cpp can build those targets.
Map the device SM in NoshCUDAApp.native or .ptx, and use nativeOnly when
generic PTX cannot run this application. Review the change in Guard, compose
and verify a real completion with layers offloaded before sharing the change.
The architecture-specific 120a target is valid only for SM 120.
