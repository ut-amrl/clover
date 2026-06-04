FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        python3 \
        python3-dev \
        python3-pip \
        python-is-python3 \
        tmux \
        vim \
        wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip

# Install Python dependencies that match pyproject.toml. Pinned to keep the
# build reproducible; the runtime bind-mount preserves the rest of the repo.
RUN python3 -m pip install --no-cache-dir \
        torch==2.7.1 \
        torchvision==0.22.1 \
        transformers==4.52.4 \
        opencv-python \
        numpy \
        pillow \
        hydra-core \
        natsort \
        loguru \
        rich \
        scikit-learn \
        wandb \
        tqdm

# Bake the editable install into the image. We copy just the files
# `pip install -e .` needs at build time — pyproject.toml plus the src/ tree
# so setuptools can discover packages. PEP 660 (modern pip + setuptools)
# writes the editable install metadata into site-packages, not into the
# source tree, so when run_docker.sh bind-mounts the host repo over /clover
# at runtime, the install's import hook still resolves /clover/src/ —
# which now refers to the host repo via the mount. Users no longer need
# to re-run `pip install -e .` after every container launch.
COPY pyproject.toml /clover/pyproject.toml
COPY README.md /clover/README.md
COPY src/ /clover/src/
WORKDIR /clover
RUN python3 -m pip install --no-cache-dir -e .

CMD ["/bin/bash"]
