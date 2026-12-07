# MeshGPU engine image: llama.cpp b12600 (29b52d398) with CUDA, backends as separate libraries
# (GGML_BACKEND_DL=ON), the MeshLLM0 virtual GPU backend, the meshgpu helper and the mesh-llm client.
# Defaults mirror meshgpu/versions.env; the workflows pass them as build arguments.
ARG CUDA_VERSION=12.8.1
ARG UBUNTU=ubuntu24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
ARG LLAMA_TAG=b12600
ARG LLAMA_COMMIT=29b52d398
ARG CUDA_ARCHS=75,80,86,89,90,120
ARG GO_VERSION=1.23.4
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git cmake ninja-build build-essential ca-certificates curl && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone --depth 1 --branch ${LLAMA_TAG} https://github.com/ggml-org/llama.cpp llama.cpp \
 && cd llama.cpp && test "$(git rev-parse --short=9 HEAD)" = "${LLAMA_COMMIT}"
COPY patches/ /src/patches/
RUN cd llama.cpp && for p in /src/patches/*.patch; do git apply "$p" || exit 1; done
RUN cmake -S llama.cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$(echo "${CUDA_ARCHS}" | tr , ';')" -DGGML_RPC=ON \
      -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
 && cmake --build build -j"$(nproc)" --target llama-server llama-completion ggml-rpc-server ggml-cpu ggml-cuda ggml-rpc
COPY backend/ggml-meshllm/ /src/ggml-meshllm/
RUN cmake -S ggml-meshllm -B build-meshllm -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CPP_DIR=/src/llama.cpp -DGGML_BASE_LIB=/src/build/bin/libggml-base.so \
 && cmake --build build-meshllm && cp build-meshllm/libggml-meshllm.so build/bin/
RUN curl -fsSL https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz | tar -C /usr/local -xz
COPY app/ /src/app/
RUN cd app && CGO_ENABLED=0 /usr/local/go/bin/go build -trimpath -ldflags "-s -w" -o /src/build/bin/meshgpu .
ARG MESH_LLM_VERSION=v0.80.0
RUN mkdir -p /opt/mesh-llm && curl -fsSL \
      https://github.com/Mesh-LLM/mesh-llm/releases/download/${MESH_LLM_VERSION}/mesh-llm-${MESH_LLM_VERSION}-x86_64-unknown-linux-gnu.tar.gz \
      | tar -C /opt/mesh-llm -xz

FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}
# procps: pgrep/ps for the acceptance tests (tests/run-pc.ps1 reads PIDs inside the container)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libgomp1 ca-certificates curl tini procps && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin/ /opt/llama/
COPY --from=build /opt/mesh-llm/ /opt/mesh-llm/
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && ln -s /opt/llama/meshgpu /usr/local/bin/meshgpu \
 && ln -s "$(find /opt/mesh-llm -name mesh-llm -type f | head -1)" /usr/local/bin/mesh-llm \
 && useradd -m -u 1001 meshgpu
ENV LD_LIBRARY_PATH=/opt/llama GGML_BACKEND_PATH=/opt/llama/libggml-meshllm.so MESHLLM_LOG=1
USER meshgpu
EXPOSE 8080 11434 3131
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["serve"]
