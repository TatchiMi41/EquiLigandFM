FROM nvidia/cuda:12.9.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DEFAULT_TIMEOUT=1000

RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    git \
    curl \
    ca-certificates \
    zstd \
    libglib2.0-0 \
    libxext6 \
    libxrender-dev \
    libsm6 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.11 /usr/local/bin/python && \
    ln -s /usr/bin/python3.11 /usr/local/bin/python3

RUN python -m pip install --upgrade pip

RUN pip install torch==2.8.0 \
    torchvision==0.23.0 \
    torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu129

RUN pip install torch_geometric

RUN pip install pyg_lib \
    torch_scatter \
    torch_cluster \
    torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.8.0+cu129.html

RUN pip install huggingface_hub

WORKDIR /workspace

COPY entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh
ENTRYPOINT ["/workspace/entrypoint.sh"]