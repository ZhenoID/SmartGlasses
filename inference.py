
import os

os.environ["HF_HOME"] = r"D:\AI_Models\HuggingFace"

import torch
import time
from transformers import AutoProcessor, AutoModelForVision2Seq

device = "cuda" if torch.cuda.is_available() else "cpu"

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"

processor = AutoProcessor.from_pretrained(
    model_id,
    local_files_only=True
)

model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    attn_implementation="eager",
    local_files_only=True
).to(device)

model.eval()

print("VLM loaded successfully:", device)


def analyze_image(image):

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": "Describe what you see in this image."
                }
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )

    start = time.perf_counter()

    inputs = processor(
        text=prompt,
        images=[image],
        return_tensors="pt"
    ).to(device)

    if device == "cuda":
        torch.cuda.synchronize()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False
        )

    if device == "cuda":
        torch.cuda.synchronize()

    response = processor.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    latency = time.perf_counter() - start

    return response, latency
