"""
Run invoice extraction on a PDF, with or without the LoRA adapter.

Usage:
    python test.py path\\to\\invoice.pdf                # base + adapter (if present)
    python test.py path\\to\\invoice.pdf --no-adapter   # base only

If no PDF path is given, the first file in ./invoice_dataset is used.
"""

import argparse
import json
from pathlib import Path

import fitz
import torch
from PIL import Image
from peft import PeftModel
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


MODEL_PATH = "./models/Qwen2-VL-2B-Instruct"
ADAPTER_PATH = "./vlm_adapter/final"

# Must match finetune.py
PROMPT = (
    "You are an invoice information extraction system. "
    "Look at the invoice image and return ONLY a valid JSON object with the "
    "invoice's fields. No commentary, no markdown fences."
)

# Inference can afford a bit more pixels than training. Still small for 4 GB.
MAX_PIXELS = 768 * 768
MIN_PIXELS = 256 * 256
RENDER_DPI = 150


def render_pdf(pdf_path: Path, dpi: int = RENDER_DPI) -> Image.Image:
    doc = fitz.open(pdf_path)
    page = doc[0]
    scale = dpi / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def load_model(use_adapter: bool):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    # 4 GB VRAM is too small for fp16 weights of a 2B model, so on CUDA we
    # load the base in 4-bit (matches how it was trained). On CPU, fp32.
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
    if use_adapter:
        adapter_dir = Path(ADAPTER_PATH)
        if not adapter_dir.exists() or not any(adapter_dir.iterdir()):
            print(f"[warn] adapter not found at {ADAPTER_PATH}; running base model")
        else:
            print(f"Loading adapter: {ADAPTER_PATH}")
            model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model.eval()
    return model, processor


def extract(pdf_path: Path, model, processor) -> dict:
    image = render_pdf(pdf_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[image], return_tensors="pt", padding=True
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)

    gen_ids = out[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    start = response.find("{")
    end = response.rfind("}") + 1
    if start == -1 or end <= 0:
        return {"_error": "no JSON in response", "_raw": response}
    snippet = response[start:end]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError as e:
        return {"_error": f"JSON parse failed: {e}", "_raw": snippet}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", nargs="?", help="path to invoice PDF")
    parser.add_argument("--no-adapter", action="store_true",
                        help="run the base model without the LoRA adapter")
    args = parser.parse_args()

    if not args.pdf:
        candidates = sorted(Path("./invoice_dataset").glob("*.pdf"))
        if not candidates:
            raise SystemExit("No PDF given and ./invoice_dataset is empty.")
        args.pdf = str(candidates[0])
        print(f"No PDF specified, using {args.pdf}")

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    model, processor = load_model(use_adapter=not args.no_adapter)
    result = extract(pdf_path, model, processor)
    print("\nExtracted JSON:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
