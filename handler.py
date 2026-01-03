"""
Florence-2 Captioning Serverless Handler for mipixi

Accepts base64-encoded images and returns detailed captions.
Supports optional prefix/suffix for training-style captions.

Input:
{
    "image": "base64_encoded_image_data",
    "prefix": "optional prefix, e.g. 'photo of sks person,'",
    "suffix": "optional suffix, e.g. 'high quality, detailed'"
}

Output:
{
    "caption": "generated caption text with prefix/suffix applied"
}
"""

import runpod
import base64
import io
import torch
from PIL import Image

# Global model reference (loaded once on cold start)
model = None
processor = None
device = None


def load_model():
    """Load Florence-2 model on startup."""
    global model, processor, device

    if model is not None:
        return

    from transformers import AutoProcessor, AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Florence-2] Loading model on {device}...")

    processor = AutoProcessor.from_pretrained(
        "microsoft/Florence-2-base",
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/Florence-2-base",
        trust_remote_code=True
    ).to(device)

    model.eval()
    print("[Florence-2] Model loaded successfully!")


def caption_image(image_bytes, prefix="", suffix=""):
    """
    Generate a detailed caption for an image.

    Args:
        image_bytes: Raw image bytes
        prefix: Optional prefix to prepend to caption
        suffix: Optional suffix to append to caption

    Returns:
        Caption string with prefix/suffix applied
    """
    global model, processor, device

    # Load image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Process with Florence-2
    prompt = "<DETAILED_CAPTION>"
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=3,
            do_sample=False
        )

    # Decode caption
    caption = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0].strip()

    # Remove the prompt prefix if present in output
    if caption.startswith("<DETAILED_CAPTION>"):
        caption = caption[len("<DETAILED_CAPTION>"):].strip()

    # Apply prefix and suffix
    parts = []
    if prefix and prefix.strip():
        parts.append(prefix.strip())
    parts.append(caption)
    if suffix and suffix.strip():
        parts.append(suffix.strip())

    # Join with comma and space if prefix/suffix provided
    if len(parts) > 1:
        return ", ".join(parts)
    return caption


def handler(job):
    """
    RunPod serverless handler.

    Expected input format:
    {
        "image": "base64_encoded_image_data",
        "prefix": "optional prefix",
        "suffix": "optional suffix"
    }

    Returns:
    {
        "caption": "generated caption"
    }
    """
    job_input = job.get("input", {})

    # Validate input
    image_b64 = job_input.get("image")
    if not image_b64:
        return {"error": "No image provided. Expected 'image' field with base64 data."}

    prefix = job_input.get("prefix", "")
    suffix = job_input.get("suffix", "")

    try:
        # Decode base64 image
        # Handle data URL format if present
        if "," in image_b64:
            image_b64 = image_b64.split(",")[1]

        image_bytes = base64.b64decode(image_b64)

        # Generate caption
        caption = caption_image(image_bytes, prefix, suffix)

        return {"caption": caption}

    except Exception as e:
        return {"error": f"Failed to process image: {str(e)}"}


# === Startup ===
print("=" * 50)
print("[Florence-2] mipixi Captioning Worker")
print("=" * 50)

# Load model on cold start
load_model()

# Start RunPod serverless handler
runpod.serverless.start({"handler": handler})
