"""
TEST: Test VLM with or without adapter
"""

import torch
import json
from pathlib import Path
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel

# CONFIG
MODEL_PATH = "./models/Qwen3-VL-4B-Instruct"
ADAPTER_PATH = "./vlm_adapter"  # Set to your adapter path if using fine-tuned model

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


def test_invoice_pdf(pdf_path):
    """Test model on invoice PDF"""
    
    import fitz
    from PIL import Image
    
    print(f"\nTesting: {pdf_path}")
    
    # Convert PDF to image
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    
    # Load processor
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto" if device == "cuda" else device,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    )
    
    # Load adapter if exists
    if Path(ADAPTER_PATH).exists():
        print(f"Loading adapter: {ADAPTER_PATH}")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    
    model.eval()
    
    # Prepare prompt
    prompt = """Extract invoice information in JSON format only:
{
    "vendor_name": "",
    "invoice_number": "",
    "invoice_date": "",
    "total_amount": 0,
    "currency": "",
    "items": [],
    "keywords": []
}"""
    
    # Process
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt").to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.3)
    
    response = processor.decode(outputs[0], skip_special_tokens=True)
    
    # Extract JSON
    start = response.find("{")
    end = response.rfind("}") + 1
    
    if start != -1 and end > 0:
        result = json.loads(response[start:end])
        print("\nExtracted Data:")
        print(json.dumps(result, indent=2))
        return result
    else:
        print("Could not extract JSON")
        return None


def test_invoice_text(text):
    """Test model on invoice text"""
    
    print(f"\nTesting text invoice")
    
    # Load processor
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto" if device == "cuda" else device,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    )
    
    # Load adapter if exists
    if Path(ADAPTER_PATH).exists():
        print(f"Loading adapter: {ADAPTER_PATH}")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    
    model.eval()
    
    # Prepare prompt
    prompt = f"""Extract invoice information from this text in JSON format:

Invoice Text:
{text}

Return only JSON:
{{
    "vendor_name": "",
    "invoice_number": "",
    "invoice_date": "",
    "total_amount": 0,
    "currency": "",
    "items": [],
    "keywords": []
}}"""
    
    # Process
    inputs = processor(text=prompt, return_tensors="pt").to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.3)
    
    response = processor.decode(outputs[0], skip_special_tokens=True)
    
    # Extract JSON
    start = response.find("{")
    end = response.rfind("}") + 1
    
    if start != -1 and end > 0:
        result = json.loads(response[start:end])
        print("\nExtracted Data:")
        print(json.dumps(result, indent=2))
        return result
    else:
        print("Could not extract JSON")
        return None


if __name__ == "__main__":
    # Test with PDF
    pdf_file = "invoice.pdf"  # Change to your PDF
    
    if Path(pdf_file).exists():
        test_invoice_pdf(pdf_file)
    else:
        print(f"PDF not found: {pdf_file}")
    
    # Or test with text
    # sample_text = "INVOICE\nFrom: ABC Corp\nInvoice #: INV-001\nTotal: $1500"
    # test_invoice_text(sample_text)
