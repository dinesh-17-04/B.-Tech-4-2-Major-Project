from __future__ import annotations

import os
import base64
from typing import Optional
from ollama import Client


OLLAMA_API_KEY = "18265ee593214d8ea2245200e4b5c779.WdjEFg1g3fEKWgaf1alciLtO"

# 👉 Cloud endpoint
OLLAMA_HOST = "https://ollama.com"

# 👉 Model (multimodal)
OLLAMA_MODEL = "qwen3.5:cloud"

# 👉 Prompt
CAPTION_PROMPT = (
    "You are an advanced image captioning model. Generate a detailed and natural description of the image. "
    "Describe the main objects, their actions, the background, setting, colors, and any important details. "
    "Keep it clear and well-structured in 2 to 4 sentences. "
    "Do not add prefixes like 'This image shows'. "
    "Make the description human-like and easy to understand."
)



client = Client(
    host=OLLAMA_HOST,
    headers={
        "Authorization": f"Bearer {OLLAMA_API_KEY}"
    }
)



def encode_image_to_base64(image_path: str) -> Optional[str]:
    """
    Convert image to base64 (recommended for cloud usage)
    """
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")
    except Exception as e:
        print(f"[caption] Image encoding failed: {e}")
        return None




def _caption_with_ollama(image_path: str) -> Optional[str]:
    try:
        if not os.path.isfile(image_path):
            print("[caption] Invalid image path")
            return None

        # 🔄 Convert image → base64
        image_base64 = encode_image_to_base64(image_path)
        if not image_base64:
            return None

        # 📡 API Call
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": CAPTION_PROMPT,
                    "images": [image_base64],  # 👈 base64 image
                }
            ],
        )

        caption = response.get("message", {}).get("content", "").strip()
        return caption if caption else None

    except Exception as e:
        print(f"[caption] Ollama error: {e}")
        return None




def caption_image(image_path: str) -> Optional[str]:
    """
    Generate English caption for an image.
    Returns None on failure.
    """
    if not image_path:
        return None

    return _caption_with_ollama(image_path)



