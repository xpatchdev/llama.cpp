# NoshCUDA {"version":"12.5.1","real":["86","89"],"virtual":["50","61","70","75","80","90"]}
# NoshCUDA {"version":"12.8.1","real":["86","89","120a"],"virtual":["50","61","70","75","80","90"]}
# NoshCUDAApp {"native":{"86":"86","89":"89","120":"120a"},"ptx":{"75":"75","80":"80","90":"90"},"nativeOnly":["120"],"unsupported":{},"allowUntestedPtx":true}
ARG NOSH_CUDA_VERSION=12.5.1
FROM nvidia/cuda:${NOSH_CUDA_VERSION}-devel-ubuntu24.04 AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git libssl-dev ninja-build python3 \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT []
CMD ["/bin/bash"]

FROM toolchain AS build
ARG NOSH_CUDA_ARCHITECTURES
ENV NVIDIA_VISIBLE_DEVICES=void
# CUDA 12.5 cannot parse the GCC 13 AMX tile intrinsics.
ENV NVCC_PREPEND_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED
WORKDIR /src
COPY . .
RUN cmake -S . -B /opt/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="$NOSH_CUDA_ARCHITECTURES" -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build /opt/build --parallel 4 --target llama-server llama-cli \
    && test -f /opt/build/bin/libggml-cuda.so && test -f /opt/build/bin/libggml-cpu.so

FROM toolchain AS dev
RUN groupmod -n kross -g 1001 ubuntu \
    && usermod -l kross -g kross -G '' -d /home/kross -m ubuntu \
    && chown -R kross:kross /home/kross
COPY --from=build /opt/build/bin/ /opt/llama/
ENV PATH=/opt/llama:${PATH} LD_LIBRARY_PATH=/opt/llama:${LD_LIBRARY_PATH} HOME=/home/kross
USER kross

FROM nvidia/cuda:${NOSH_CUDA_VERSION}-runtime-ubuntu24.04 AS run
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3t64 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/llama
COPY --from=build /opt/build/bin/ ./
COPY --chmod=755 .nosh/serve.sh /usr/local/bin/serve-llama
ENV LD_LIBRARY_PATH=/opt/llama:${LD_LIBRARY_PATH}
EXPOSE 8080
HEALTHCHECK --start-period=2m CMD ["curl", "-fsS", "http://127.0.0.1:8080/health"]
ENTRYPOINT ["/usr/local/bin/serve-llama"]
