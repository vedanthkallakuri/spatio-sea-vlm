"""Quick preliminary test: prompt Qwen2.5-VL-3B with images + questions.

Edit TESTS below (image path, question, optional marked points), then:
    python qwen_test.py
"""
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

# Each test: image path, question, and optional points {"A": (x, y), ...} drawn on the image.
FLSEA = "/mnt/workspace/datasets/FLSea/FLSea_VI/archive"

TESTS = [
    {
        "image": f"{FLSEA}/canyons/flatiron/imgs/16233053100769188.tiff",
        "points": {"A": (300, 400), "B": (800, 200)},
        "question": "Which marked point, A or B, is closer to the camera? Answer A or B. Answer in clear distinct tags. <think><think> for reasoning and <answer><answer> for the singular answer",
    },
    {
        "image": f"{FLSEA}/red_sea/pier_path/imgs/16315299884411750.tiff",
        "points": {"A": (300, 400)},
        "question": "Approximately how far is point A from the camera, in meters? Answer in clear distinct tags. <think><think> for reasoning and <answer><answer> for the singular answer",
    },
    {
        "image": f"{FLSEA}/red_sea/coral_table_loop/imgs/16315955746531398.tiff",
        "question": "Describe the spatial layout of this scene: what is near and what is far? Answer in clear distinct tags. <think><think> for reasoning and <answer><answer> for the singular answer",
    },
]


def draw_points(img, points):
    """Draw labelled dots so the model can refer to specific pixels."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    r = max(6, min(img.size) // 80)
    font = ImageFont.load_default(size=r * 3)
    for label, (x, y) in points.items():
        d.ellipse([x - r, y - r, x + r, y + r], fill="red", outline="black", width=2)
        d.text((x + r + 3, y - 2 * r), label, fill="yellow", font=font,
               stroke_width=3, stroke_fill="black")
    return img


model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="auto"
).eval()
processor = AutoProcessor.from_pretrained(MODEL)


def ask(image, question, max_new_tokens=256):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


for i, t in enumerate(TESTS):
    img = Image.open(t["image"]).convert("RGB")
    if t.get("points"):
        img = draw_points(img, t["points"])
        img.save(f"marked_{i}.jpg")  # check where the points landed
    print(f"\n[{i}] Q: {t['question']}\n    A: {ask(img, t['question'])}")
