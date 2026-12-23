# scripts/smoke_test.py
from __future__ import annotations

import argparse
import time
import torch
from PIL import Image, ImageDraw
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from src.prompts import SYSTEM_PROMPT, build_grounding_prompt, build_spatial_qa_prompt

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
# Qwen2.5-VL merges 2x2 patches of size 14 -> each visual token covers 28x28 pixels.
MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 320 * 28 * 28  # Cap at 320 visual tokens (~504x504) for safe 24GB GRPO


def make_synthetic_scene() -> Image.Image:
    """Create a deterministic 640x480 test image with known ground-truth boxes."""
    img = Image.new("RGB", (640, 480), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    # Red square on the left: [80, 140, 240, 300]
    draw.rectangle([80, 140, 240, 300], fill=(220, 40, 40), outline=(120, 0, 0), width=3)
    # Blue circle on the right: [400, 160, 540, 300]
    draw.ellipse([400, 160, 540, 300], fill=(40, 90, 220), outline=(0, 30, 120), width=3)
    return img


def run_inference(model, processor, image: Image.Image, prompt: str) -> tuple[str, dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    thw = inputs["image_grid_thw"][0].tolist()
    visual_tokens = (thw[0] * thw[1] * thw[2]) // 4
    resized_hw = (thw[1] * 14, thw[2] * 14)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    new_tokens = output_ids[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    stats = {
        "resized_hw": resized_hw,
        "visual_tokens": visual_tokens,
        "gen_tokens": int(new_tokens.shape[1]),
        "latency_ms": round(latency_ms, 1),
    }
    return response, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-4bit", action="store_true", help="Test 4-bit NF4 QLoRA loading")
    args = parser.parse_args()

    print(f"Loading {MODEL_ID} (4-bit={args.load_4bit})...")
    torch.cuda.reset_peak_memory_stats()

    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    load_kwargs = {
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
    }
    if args.load_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, **load_kwargs)
    model.eval()

    img = make_synthetic_scene()
    img.save("results/smoke_scene.png")

    # 1) Grounding check (GT red square in 640x480 is [80, 140, 240, 300])
    g_out, g_stats = run_inference(model, processor, img, build_grounding_prompt("the red square"))
    print("\n--- [1] Grounding Test ---")
    print("Stats :", g_stats)
    print("Output:", g_out)

    # 2) Spatial QA check (GT is B)
    s_prompt = build_spatial_qa_prompt(
        "Is the blue circle to the left or to the right of the red square?",
        ["A. Left", "B. Right"],
    )
    s_out, s_stats = run_inference(model, processor, img, s_prompt)
    print("\n--- [2] Spatial QA Test ---")
    print("Stats :", s_stats)
    print("Output:", s_out)

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"\nPeak GPU VRAM: {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()