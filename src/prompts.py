# src/prompts.py
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a precise visual grounding and spatial reasoning assistant. "
    "Reason briefly inside <think>...</think>, then output ONLY the final result "
    "inside <answer>...</answer> following the requested format."
)


def build_grounding_prompt(referring_expr: str) -> str:
    """Prompt for 2D bounding-box grounding in Qwen2.5-VL native resized pixel coords."""
    return (
        f"Locate the object described as: \"{referring_expr}\".\n"
        "Return its 2D bounding box as a JSON object inside <answer>...</answer> "
        "using exact pixel coordinates [x1, y1, x2, y2]:\n"
        "<think>brief reasoning</think>\n"
        "<answer>{\"bbox_2d\": [x1, y1, x2, y2]}</answer>"
    )


def build_spatial_qa_prompt(question: str, options: list[str]) -> str:
    """Prompt for multiple-choice 2D/3D spatial reasoning (e.g., CV-Bench / SAT)."""
    formatted_opts = "\n".join(options)
    return (
        f"{question}\n{formatted_opts}\n"
        "Select the single best option letter (e.g., A, B, C, or D) inside <answer>...</answer>:\n"
        "<think>brief spatial reasoning</think>\n"
        "<answer>LETTER</answer>"
    )