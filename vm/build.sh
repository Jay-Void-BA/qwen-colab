#!/bin/bash
# Builds llama.cpp at the commit the Qwen3.8 FastMTP release pins, with its own patch, for the A100 (sm_80).
set -uo pipefail
COMMIT=4df29be4f4c3673f428170fda944a5b19f743bb8
PATCH_SHA=981285400b59dc45cf99936b6ff66d4b3aa0f1b532f85fa51418cb407e51d615
PATCH_URL=https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/resolve/993a5971fda8f30dd1b7eb2654792ba4415c7460/HauhauCS-FastMTP-llama.cpp.patch
R=/content/res; P=/content/vm/patches; S=/content/src/llama.cpp; D=/content/llama/bin
st() { echo "$(date +%T) $*" >> $R/build.txt; }
st "build start"
command -v cmake > /dev/null || pip install -q cmake > $R/build_cmake.log 2>&1
mkdir -p /content/src $P
[ -d $S/.git ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp.git $S || { st "clone FAILED"; exit 1; }
git -C $S fetch -q --depth 1 origin $COMMIT && git -C $S checkout -q FETCH_HEAD || { st "checkout FAILED"; exit 1; }
[ "$(git -C $S rev-parse HEAD)" = "$COMMIT" ] || { st "commit mismatch $(git -C $S rev-parse HEAD) FAILED"; exit 1; }
# the FastMTP sidecar loads only into a patched runtime: the qwen35 loader needs the d2t draft-vocab trim
for k in 1 2 3; do
  curl -sfL --retry 3 ${HF_HDR:+-H @$HF_HDR} -o $P/fastmtp.patch "$PATCH_URL" && [ "$(sha256sum $P/fastmtp.patch | cut -d' ' -f1)" = "$PATCH_SHA" ] && break
  rm -f $P/fastmtp.patch; sleep 3
done
[ -s $P/fastmtp.patch ] || { st "FastMTP patch download FAILED"; exit 1; }
git -C $S apply $P/fastmtp.patch || { st "FastMTP patch FAILED"; exit 1; }
st "FastMTP patch applied"
export PATH=/usr/local/cuda/bin:$PATH
cmake -S $S -B $S/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=ON \
  -DCMAKE_BUILD_TYPE=Release > $R/build_cmake.log 2>&1 || { st "cmake FAILED: $(tail -3 $R/build_cmake.log | tr '\n' ' ')"; exit 1; }
nice -n 5 cmake --build $S/build -j "$(nproc)" --target llama-server > $R/build_make.log 2>&1 || { st "make FAILED: $(grep -m3 -i error $R/build_make.log | tr '\n' ' ')"; exit 1; }
mkdir -p $D && cp -a $S/build/bin/* $D/ && find $S/build -name "*.so*" -exec cp -a {} $D/ \; 2>/dev/null
for l in libcudart.so libcublas.so libcublasLt.so; do cp -a /usr/local/cuda/lib64/$l* $D/ 2>/dev/null; done
st "build done"
