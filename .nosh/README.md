# llama.cpp 1.2.0 in Nosh

Run these commands from the llama.cpp directory using the updated Nosh launcher.
Provide Docker with Buildx and the selected CUDA Ubuntu 24.04 devel and runtime images locally
and Ubuntu packages. After a clean install, register this project with Guard
before building. Run `nosh setup --rebuild` if you need to rebuild the UI.

```sh
nosh setup
```

Review the linked recipes, Dockerfiles and ignore files under `.nosh/docker/`, the launcher under `.nosh/resources/frontend/` and `.nosh/serve.sh`.
Choose **Save project** and then **Approve and save project**. Run `nosh setup pull` to export the approved manifest and revision.
The project has no NET or EXEC policy enabled.

## Interactive DEV

Use a Nosh release that supports recipe port mappings. Update the installed Guard bundle before rebuilding the Setup UI.
After approval, compose DEV and replace any previous DEV container after closing its sessions.

```sh
nosh setup compose dev
nosh
```

DEV composes three linked recipes into one image. The final process runs as `kross` (UID 1000, GID 1001).
The first build needs network access to Ubuntu, PyTorch, NVIDIA and PyPI package repositories.

| Recipe | Provides |
| --- | --- |
| `llama-cpp-dev` | CUDA toolchain, llama-cli and llama-server |
| `pytorch-dev` | PyTorch 2.6.0 with CUDA 12.4, NumPy and Safetensors in `/opt/pytorch` |
| `ai-frontend` | Terminal launcher and localhost port mapping |

Choose **llama.cpp** to open a local GGUF for chat or API serving. Use `/exit` in chat or Ctrl+C in the server to return to the model list.
Choose **PyTorch** for the Daughter EIM1 sampler or press P there for a Python shell. Press B to go back and R to rescan.
At the top level, S opens Bash and Q leaves the session. Use `nosh setup start dev --shell` for direct shell access.

### Local models

Both backends search `models/` in the workspace. Set `LLAMA_CPP_MODEL_DIR` or `PYTORCH_MODEL_DIR` before starting the frontend to override either root.
Use a path already visible inside the container. The launcher never downloads weights.

Place the three files from [Sauers/daughter-eim1](https://huggingface.co/Sauers/daughter-eim1) in a `daughter-eim1/` subdirectory of the PyTorch root.
The sampler expects `config.json`, `model.safetensors` and the reviewed `daughter.py`. The interface checks the Python source digest before loading.
Daughter runs on CPU. Press G to sample, E to edit the opening, L to change the character count, T to set temperature, S to set a reproducible seed and V to see the vocabulary.
Leave the seed blank for a new random seed. The launcher supplies the poem start marker.

From a DEV shell, run `python3 -I -B .nosh/tests/test_frontend.py -v` to check discovery, input validation and fixed-seed generation beyond the context window.
The generation test skips when the local model or its dependencies are missing.

### Moving the recipes

Keep the three DEV recipe files and their matching `recipeFiles` entries together with the Dockerfiles, ignore files and `.nosh/resources/frontend/`.
Select `ai-frontend` as the DEV output and use `["python3", "-I", "-B", "/opt/ai-frontend"]` as its command.
The base build requires a llama.cpp source tree in its build context. When moving to another project, supply a compatible base image or update the base recipe.
The launcher's backend list is in `main.py`. Model-specific screens live under `interfaces/`.

### Local API

DEV publishes container TCP port 8080 on `127.0.0.1:8080`. Change the host port under **Recipe details > Port mappings** if it is in use.
The port stays reserved until the container stops, even with no server running. Stop DEV before starting RUN.
The server loads the selected workspace file. The RUN settings below apply only to the separate inference workload.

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
