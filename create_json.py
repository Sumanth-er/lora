"""
Auto-label invoice PDFs with the base Qwen2-VL-2B model.

Writes training_data.json:
    {
      "invoices": [
        {"pdf_path": "invoice_dataset/foo.pdf", "label": {...}},
        ...
      ]
    }

IMPORTANT: these labels come from the base VLM, so they will contain errors.
Open training_data.json and spot-check / hand-correct a sample before running
finetune.py. Garbage labels => garbage adapter.

Usage:
    python create_json.py                 # label 50 PDFs
    python create_json.py --limit 200     # label first 200
    python create_json.py --limit 0       # label all
    python create_json.py --resume        # skip PDFs already in training_data.json
"""

import argparse
import json
import os
from pathlib import Path

import fitz  # PyMuPDF
import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


MODEL_PATH = "./models/Qwen2-VL-2B-Instruct"
PDF_FOLDER = Path("./invoice_dataset")
OUTPUT_FILE = Path("training_data.json")

# Keep image-token count modest. 4 GB VRAM doesn't have room for huge images.
MAX_PIXELS = 768 * 768
MIN_PIXELS = 256 * 256
RENDER_DPI = 150

LABEL_PROMPT = """You are extracting structured data from an invoice image. Return ONLY a valid JSON object, no commentary, no markdown fences.

Schema:
{
  "vendor_name": "",
  "vendor_address": "",
  "invoice_number": "",
  "invoice_date": "YYYY-MM-DD",
  "due_date": "YYYY-MM-DD or empty",
  "bill_to": "",
  "ship_to": "",
  "currency": "3-letter ISO code",
  "subtotal": 0,
  "tax": 0,
  "total_amount": 0,
  "line_items": [
    {"description": "", "quantity": 0, "unit_price": 0, "amount": 0}
  ]
}

If a field is missing on the invoice, use an empty string or 0. Return JSON only."""


def render_pdf(pdf_path: Path) -> Image.Image:
    doc = fitz.open(pdf_path)
    page = doc[0]
    scale = RENDER_DPI / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def extract_one(pdf_path: Path, model, processor):
    image = render_pdf(pdf_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": LABEL_PROMPT},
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

    gen = out[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

    start = response.find("{")
    end = response.rfind("}") + 1
    if start == -1 or end <= 0:
        return None
    try:
        return json.loads(response[start:end])
    except json.JSONDecodeError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50,
                        help="number of PDFs to label (default 50; 0 = all)")
    parser.add_argument("--resume", action="store_true",
                        help="skip PDFs already labelled in training_data.json")
    args = parser.parse_args()

    pdfs = sorted(PDF_FOLDER.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {PDF_FOLDER}")
    if args.limit and args.limit > 0:
        pdfs = pdfs[: args.limit]

    existing: dict = {}
    if args.resume and OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for entry in json.load(f).get("invoices", []):
                existing[entry["pdf_path"]] = entry
        print(f"Resuming with {len(existing)} existing labels")

    print(f"Loading model from {MODEL_PATH}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    # 4-bit on CUDA so the 2B model fits in 4 GB VRAM; fp32 on CPU.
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
        ).eval()
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        ).eval()

    invoices = list(existing.values())
    for i, pdf in enumerate(pdfs, 1):
        rel = os.path.relpath(pdf).replace("\\", "/")
        if rel in existing:
            continue
        print(f"[{i}/{len(pdfs)}] {pdf.name}", flush=True)
        try:
            label = extract_one(pdf, model, processor)
        except Exception as e:
            print(f"  ! error: {e}")
            continue
        if label is None:
            print("  ! could not parse JSON, skipping")
            continue
        invoices.append({"pdf_path": rel, "label": label})

        if i % 10 == 0:
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump({"invoices": invoices}, f, indent=2, ensure_ascii=False)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"invoices": invoices}, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(invoices)} labels to {OUTPUT_FILE}")
    print("Spot-check the JSON, fix obvious mistakes, then run: python finetune.py")


if __name__ == "__main__":
    main()
