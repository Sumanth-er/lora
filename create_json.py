"""
Create training_data.json from your PDF invoices
"""

import json
import fitz  # PyMuPDF
from pathlib import Path

# CONFIG
PDF_FOLDER = "./invoice_dataset"  # Your PDF folder
OUTPUT_FILE = "training_data.json"

print("="*60)
print("CREATE training_data.json FROM PDFs")
print("="*60)

# Find all PDFs
pdf_path = Path(PDF_FOLDER)
pdf_files = sorted(pdf_path.glob("*.pdf"))

if not pdf_files:
    print(f"\n❌ No PDFs found in: {PDF_FOLDER}")
    exit()

print(f"\nFound {len(pdf_files)} PDFs\n")

invoices = []

# Process each PDF
for i, pdf_file in enumerate(pdf_files):
    print(f"\n[{i+1}/{len(pdf_files)}] {pdf_file.name}")
    print("-"*60)
    
    # Extract text from PDF
    doc = fitz.open(pdf_file)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    
    # Show extracted text
    print("\nExtracted text (first 400 chars):")
    print(text[:400])
    print("...\n")
    
    # Get metadata from user
    vendor_name = input("Vendor name: ").strip()
    invoice_number = input("Invoice number: ").strip()
    invoice_date = input("Invoice date (YYYY-MM-DD): ").strip()
    total_amount = input("Total amount: ").strip()
    
    try:
        total_amount = float(total_amount)
    except:
        total_amount = 0
    
    # Add to list
    invoices.append({
        "text": text,
        "metadata": {
            "vendor_name": vendor_name,
            "invoice_number": invoice_number,
            "invoice_date": invoice_date,
            "total_amount": total_amount,
            "currency": "USD",
            "items": [],
            "keywords": [vendor_name.lower(), "invoice"]
        }
    })

# Save as JSON
data = {"invoices": invoices}
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"\n✓ Saved: {OUTPUT_FILE}")
print(f"Total invoices: {len(invoices)}")
