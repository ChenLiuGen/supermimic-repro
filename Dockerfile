# GPU training / CPU rendering image for supermimic-repro.
# Build:  docker build -t supermimic-repro .
# Run:    docker run --rm -it --gpus all -v "$PWD/data:/workspace/data" supermimic-repro
FROM nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates libegl1 libosmesa6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# uv (pinned major)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /workspace
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
RUN uv sync --group dev --group render

ENV MUJOCO_GL=egl
CMD ["bash"]
