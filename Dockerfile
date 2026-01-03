# Florence-2 Captioning Serverless Worker
# Lightweight image for auto-captioning training datasets

FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/workspace/.cache/huggingface

# System dependencies
RUN apt-get update && apt-get install -y \
    git wget curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download Florence-2 model to bake into image
# This avoids cold-start download delays
RUN python -c "\
from transformers import AutoProcessor, AutoModelForCausalLM; \
print('Downloading Florence-2 model...'); \
AutoProcessor.from_pretrained('microsoft/Florence-2-base', trust_remote_code=True); \
AutoModelForCausalLM.from_pretrained('microsoft/Florence-2-base', trust_remote_code=True); \
print('Florence-2 model downloaded successfully!')"

# Copy handler
COPY handler.py .

# Run handler
CMD ["python", "-u", "handler.py"]
