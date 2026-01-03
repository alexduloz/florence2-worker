# Florence-2 Captioning Worker

RunPod Serverless worker for auto-captioning images using Microsoft's Florence-2 model.

## Features

- **Florence-2-base** model pre-baked into image (no cold-start downloads)
- Prefix/suffix support for training-style captions (e.g., "photo of sks person, [caption], high quality")
- Base64 image input/output

## Docker Image

```
mipixi/florence2-worker:latest
```

## API

**Input:**
```json
{
  "image": "base64_encoded_image_data",
  "prefix": "optional prefix, e.g. 'photo of sks person,'",
  "suffix": "optional suffix, e.g. 'high quality, detailed'"
}
```

**Output:**
```json
{
  "caption": "generated caption text with prefix/suffix applied"
}
```

## RunPod Endpoint Configuration

| Parameter | Value |
|-----------|-------|
| Container Image | `mipixi/florence2-worker:latest` |
| Container Disk | 10-15 GB |
| GPU | RTX 3090, 4090, or A4000 (16GB VRAM) |
| Active Workers | 0 (scale-to-zero) |
| Max Workers | 2-3 |
| Idle Timeout | 5 seconds |
| Execution Timeout | 60 seconds |

## Local Build

```bash
docker build -t mipixi/florence2-worker:latest .
docker push mipixi/florence2-worker:latest
```

## Integration

Used by mipixi app (`app/blueprints/datasets.py`) for auto-captioning training datasets.
