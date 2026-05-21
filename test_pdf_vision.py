"""
TEST: Direct PDF Invoice Extraction
Uses Qwen3-VL vision model directly on PDFs
"""

import sys
from pathlib import Path


def test_pdf_extraction(pdf_folder="./invoices_pdf"):
    """Test extraction directly from PDFs"""
    
    print("="*70)
    print("DIRECT PDF EXTRACTION TEST")
    print("="*70)
    
    pdf_path = Path(pdf_folder)
    
    # Check folder
    if not pdf_path.exists():
        print(f"\n⚠ Folder not found: {pdf_folder}")
        print("\nCreate your PDF folder:")
        print(f"  1. mkdir {pdf_folder}")
        print(f"  2. Copy your PDF invoices there")
        print(f"  3. Run this script again")
        return False
    
    # Check for PDFs
    pdfs = list(pdf_path.glob("*.pdf"))
    if not pdfs:
        print(f"\n❌ No PDF files found in: {pdf_folder}")
        return False
    
    print(f"\n✓ Found {len(pdfs)} PDF files\n")
    
    # Install PyMuPDF if needed
    try:
        import fitz
    except ImportError:
        print("Installing PyMuPDF...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "PyMuPDF"], check=False)
    
    # Extract from PDFs
    print("Initializing vision model...\n")
    
    try:
        from pdf_direct_vision import PDFToVisionExtractor
        
        extractor = PDFToVisionExtractor(
            model_path="./models/Qwen3-VL-4B-Instruct"
        )
        
        # Extract from all PDFs
        results = extractor.batch_extract_from_pdfs(pdf_folder)
        
        if not results:
            print("❌ No results")
            return False
        
        # Save results
        extractor.save_results(results, f"{pdf_folder}/extracted_invoices.json")
        
        # Show sample
        print("\n" + "="*70)
        print("SAMPLE RESULT")
        print("="*70)
        
        if results and "extracted_data" in results[0]:
            import json
            print(json.dumps(results[0]["extracted_data"], indent=2, ensure_ascii=False))
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_single_pdf(pdf_file):
    """Test extraction on single PDF"""
    
    pdf_path = Path(pdf_file)
    
    if not pdf_path.exists():
        print(f"❌ File not found: {pdf_file}")
        return False
    
    print(f"\nExtracting from: {pdf_file}\n")
    
    try:
        from pdf_direct_vision import PDFToVisionExtractor
        import json
        
        extractor = PDFToVisionExtractor(
            model_path="./models/Qwen3-VL-4B-Instruct"
        )
        
        result = extractor.extract_from_pdf(str(pdf_path))
        
        print("\nExtracted Invoice Data:")
        print("-"*70)
        print(json.dumps(result["extracted_data"], indent=2, ensure_ascii=False))
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def show_usage():
    """Show usage examples"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║         DIRECT PDF EXTRACTION WITH VISION MODEL                     ║
║              Qwen3-VL-4B-Instruct                                   ║
╚══════════════════════════════════════════════════════════════════════╝

QUICK START:

1. EXTRACT FROM SINGLE PDF:
   ────────────────────────────────────────
   from pdf_direct_vision import PDFToVisionExtractor
   
   extractor = PDFToVisionExtractor(
       model_path="./models/Qwen3-VL-4B-Instruct"
   )
   
   result = extractor.extract_from_pdf("invoice.pdf")
   print(result["extracted_data"])

2. BATCH EXTRACT FROM FOLDER:
   ────────────────────────────────────────
   results = extractor.batch_extract_from_pdfs("./invoices_pdf")
   extractor.save_results(results, "output.json")

3. PREPARE FOR FINE-TUNING:
   ────────────────────────────────────────
   # Extract all invoices
   results = extractor.batch_extract_from_pdfs("./invoices_pdf")
   
   # Convert to training format
   invoices = [{"source": r["pdf_file"], 
                "text": "", 
                "metadata": r["extracted_data"]} 
               for r in results]
   
   dataset = {"invoices": invoices}
   with open("training_data.json", 'w') as f:
       json.dump(dataset, f)
   
   # Fine-tune
   python invoice_finetuning.py

ADVANTAGES:
✓ No intermediate file saving
✓ Direct PDF to image conversion
✓ Vision model sees actual invoice layout
✓ Preserves formatting and structure
✓ Faster processing

REQUIREMENTS:
✓ PyMuPDF (installed automatically)
✓ Models downloaded (already done)

TROUBLESHOOTING:
- PyMuPDF issues? pip install --upgrade PyMuPDF
- Model loading slow? First run caches the model
- Memory error? Reduce batch size or process one at a time
""")


def main():
    """Main entry point"""
    
    import json
    
    print("\n" + "="*70)
    print("VISION MODEL DIRECT PDF EXTRACTION")
    print("="*70)
    
    show_usage()
    
    print("\nTEST OPTIONS:")
    print("  1. Test batch extraction from folder")
    print("  2. Test single PDF file")
    print("  3. Exit")
    
    choice = input("\nSelect option (1-3): ").strip()
    
    if choice == "1":
        pdf_folder = input("Enter PDF folder path (default: ./invoices_pdf): ").strip()
        if not pdf_folder:
            pdf_folder = "./invoices_pdf"
        
        success = test_pdf_extraction(pdf_folder)
        
        if success:
            print("\n✓ Extraction complete!")
            print(f"Check: {pdf_folder}/extracted_invoices.json")
    
    elif choice == "2":
        pdf_file = input("Enter PDF file path: ").strip()
        success = test_single_pdf(pdf_file)
        
        if success:
            print("\n✓ Extraction complete!")
    
    else:
        print("Exiting...")


if __name__ == "__main__":
    main()
