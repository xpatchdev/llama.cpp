FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS dev
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git libssl-dev ninja-build python3 \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT []
CMD ["/bin/bash"]

FROM dev AS build
ENV NVIDIA_VISIBLE_DEVICES=void
WORKDIR /src
COPY . .
RUN cmake -S . -B /opt/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build /opt/build --parallel 4 --target llama-server llama-cli \
    && test -f /opt/build/bin/libggml-cuda.so && test -f /opt/build/bin/libggml-cpu.so

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS run
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3t64 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/llama
COPY --from=build /opt/build/bin/ ./
COPY --chmod=755 .nosh/serve.sh /usr/local/bin/serve-llama
ENV LD_LIBRARY_PATH=/opt/llama:${LD_LIBRARY_PATH}
EXPOSE 8080
HEALTHCHECK --start-period=2m CMD ["curl", "-fsS", "http://127.0.0.1:8080/health"]
ENTRYPOINT ["/usr/local/bin/serve-llama"]
