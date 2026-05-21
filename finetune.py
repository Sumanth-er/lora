"""
FINETUNE: Create adapter from your training data
"""

import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer

# CONFIG
DATA_FILE = "training_data.json"  # Your training data
MODEL_PATH = "./models/Qwen3-VL-4B-Instruct"
OUTPUT_DIR = "./vlm_adapter"

print("="*60)
print("FINE-TUNE VLM")
print("="*60)

# 1. Load training data
print("\nLoading training data...")
with open(DATA_FILE, 'r') as f:
    data = json.load(f)

invoices = data.get("invoices", [])
print(f"Loaded {len(invoices)} invoices")

# 2. Format data
samples = []
for invoice in invoices:
    text = invoice.get("text", "")
    metadata = invoice.get("metadata", {})
    
    if not text or not metadata:
        continue
    
    output = {
        "vendor_name": metadata.get("vendor_name", ""),
        "invoice_number": metadata.get("invoice_number", ""),
        "invoice_date": metadata.get("invoice_date", ""),
        "total_amount": metadata.get("total_amount", ""),
        "items": metadata.get("items", []),
        "keywords": metadata.get("keywords", [])
    }
    
    samples.append({
        "instruction": "Extract invoice information",
        "input": text,
        "output": json.dumps(output)
    })

print(f"Created {len(samples)} samples")

# 3. Format for training
def format_sample(example):
    example["text"] = (
        "### Instruction:\n" + example["instruction"] +
        "\n\n### Input:\n" + example["input"] +
        "\n\n### Response:\n" + example["output"]
    )
    return example

dataset = Dataset.from_list(samples).map(format_sample)
print("Dataset formatted")

# 4. Setup model with quantization
print("\nLoading model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Model loaded")

# 5. Prepare for training
model = prepare_model_for_kbit_training(model)

# 6. Setup LoRA
print("\nSetting up LoRA...")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)
print("LoRA configured")

# 7. Training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
)

# 8. Trainer
print("\nCreating trainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    processing_class=processor,
    peft_config=lora_config,
    args=training_args,
    max_seq_length=2048,
)

# 9. Train
print("\nStarting training...")
trainer.train()

# 10. Save adapter
print("\nSaving adapter...")
model.save_pretrained(f"{OUTPUT_DIR}/final")
processor.save_pretrained(f"{OUTPUT_DIR}/final")

print("\n" + "="*60)
print(f"✓ Adapter saved to: {OUTPUT_DIR}/final")
print("="*60)
