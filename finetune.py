"""
Fine-tune Qwen2-VL-2B-Instruct with a LoRA adapter on invoice PDFs.

Tuned for a 4 GB-VRAM Turing GPU (e.g. GTX 1650 Ti):
- 4-bit quantization (QLoRA)
- fp16 compute (Turing has no bf16)
- LoRA rank 8 on attention projections only
- Tiny images (max 512x512), batch 1, grad accumulation 16
- Gradient checkpointing

Output: ./vlm_adapter/final/
"""

import json
from pathlib import Path

import fitz  # PyMuPDF
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# ---------- Config ----------
MODEL_PATH = "./models/Qwen2-VL-2B-Instruct"
DATA_FILE = "training_data.json"
OUTPUT_DIR = "./vlm_adapter"

# Keep this identical to test.py.
PROMPT = (
    "You are an invoice information extraction system. "
    "Look at the invoice image and return ONLY a valid JSON object with the "
    "invoice's fields. No commentary, no markdown fences."
)

# Image budget. 4 GB VRAM is tight, so we keep images small during training.
MAX_PIXELS = 512 * 512
MIN_PIXELS = 256 * 256
RENDER_DPI = 120


class InvoiceDataset(Dataset):
    """Yields {image, messages} dicts. PDFs rendered on demand."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _render(pdf_path: Path) -> Image.Image:
        doc = fitz.open(pdf_path)
        page = doc[0]
        scale = RENDER_DPI / 72
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img

    def __getitem__(self, idx):
        s = self.samples[idx]
        pdf_path = Path(s["pdf_path"])
        if not pdf_path.exists():
            alt = Path("./invoice_dataset") / pdf_path.name
            if alt.exists():
                pdf_path = alt
        image = self._render(pdf_path)
        label_json = json.dumps(s["label"], separators=(",", ":"), ensure_ascii=False)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": label_json}],
            },
        ]
        return {"image": image, "messages": messages}


def main():
    print("=" * 60)
    print("FINE-TUNE Qwen2-VL-2B on invoice PDFs (4 GB QLoRA)")
    print("=" * 60)

    if not Path(DATA_FILE).exists():
        raise SystemExit(
            f"{DATA_FILE} not found. Run `python create_json.py` first."
        )
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        samples = json.load(f).get("invoices", [])
    if not samples:
        raise SystemExit(f"{DATA_FILE} has no invoices.")
    print(f"Loaded {len(samples)} samples")

    print("\nLoading processor + model...")
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # fp16 compute (NOT bf16 — Turing has no bf16 support)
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

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Freeze vision tower explicitly
    for name, p in model.named_parameters():
        if any(k in name.lower() for k in ("visual", "vision_tower", "vision_model")):
            p.requires_grad = False

    # Small LoRA: rank 8, attention-only, to keep VRAM minimal
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = InvoiceDataset(samples)

    assistant_marker_ids = processor.tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    image_token_ids = [151652, 151653, 151655]  # vision_start, vision_end, image_pad
    pad_id = processor.tokenizer.pad_token_id

    def collate(examples):
        texts = [
            processor.apply_chat_template(ex["messages"], tokenize=False)
            for ex in examples
        ]
        images = [ex["image"] for ex in examples]
        batch = processor(
            text=texts, images=images, return_tensors="pt", padding=True
        )

        labels = batch["input_ids"].clone()

        n = len(assistant_marker_ids)
        for i in range(labels.size(0)):
            ids = labels[i].tolist()
            cut = None
            for j in range(len(ids) - n + 1):
                if ids[j:j + n] == assistant_marker_ids:
                    cut = j + n
                    break
            if cut is None:
                labels[i, :] = -100
            else:
                labels[i, :cut] = -100

        labels[labels == pad_id] = -100
        for tid in image_token_ids:
            labels[labels == tid] = -100

        batch["labels"] = labels
        return batch

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=2,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,           # Turing-friendly
        bf16=False,
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collate,
    )

    print("\nStarting training...")
    trainer.train()

    final_dir = Path(OUTPUT_DIR) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print("\n" + "=" * 60)
    print(f"Adapter saved to: {final_dir}")
    print('Test it:  python test.py "invoice_dataset\\<file>.pdf"')
    print("=" * 60)


if __name__ == "__main__":
    main()
