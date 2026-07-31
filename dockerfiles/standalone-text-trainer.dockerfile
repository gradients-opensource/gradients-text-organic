FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

# System dependencies
RUN apt-get update && apt-get install -y \
    vim \
    zip \
    tmux \
    iotop \
    nvtop \
    bmon \
    wget \
    nano \
    zsh \
    htop \
    && rm -rf /var/lib/apt/lists/*
# Default dir
RUN mkdir -p /workspace
RUN mkdir -p /cache
RUN mkdir -p /workspace/scripts/datasets
RUN mkdir -p /app/checkpoints
WORKDIR /workspace/scripts
COPY scripts/training_requirements.txt /tmp/training_requirements.txt
# Pytorch (Auto-selects backend https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)

# Create a virtual environment for data generation
RUN python -m venv /workspace/axo_py
RUN bash -c "source /workspace/axo_py/bin/activate && \
    pip install uv && \
    pip install -U packaging==23.2 setuptools==75.8.0 wheel ninja && \
    uv pip install --no-build-isolation axolotl==0.9.1 && \
    pip install requests==2.32.3 && \
    deactivate"


# vLLM pins the final PyTorch version, so FlashAttention must be compiled only
# after vLLM has established that ABI.
RUN pip install uv && \
    pip install -U packaging==23.2 setuptools==75.8.0 wheel ninja && \
    uv pip install -r /tmp/training_requirements.txt --system && \
    pip install hf_transfer==0.1.9 && \
    pip install tenacity==9.1.2 && \
    pip install tiktoken==0.9.0 && \
    uv pip install vllm==0.8.3 --system && \
    pip install flash-attn==v2.7.4.post1 --no-build-isolation && \
    pip install "fiber @ git+https://github.com/rayonlabs/fiber.git@2.4.0"

# Fail the image build early if the native Qwen3.5 architecture, the
# Transformers-v5 PEFT stack, or its minimum bitsandbytes version is missing.
RUN python -c "import peft; from transformers import Qwen3_5Config; from transformers.utils import is_bitsandbytes_available; assert is_bitsandbytes_available(), 'bitsandbytes is missing or too old for this Transformers version'"

COPY scripts /workspace/scripts
RUN chmod +x /workspace/scripts/entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
