# scripts/diagnose_pdfs.py - NEW FILE

#!/usr/bin/env python3
"""
Diagnose PDF loading issues.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def diagnose_pdfs(data_dir: str, max_files: int = 10):
    """Check why PDFs are failing to load."""
    from src.pdf_processor import PDFProcessor
    from src.utils import load_config
    
    data_dir = Path(data_dir)
    
    print("\n" + "=" * 70)
    print("PDF DIAGNOSTIC TOOL")
    print("=" * 70)
    
    # Load config
    config = load_config("config.yaml")
    processor = PDFProcessor(config)
    
    # Check library availability
    print("\n📦 LIBRARY STATUS:")
    print(f"  PyMuPDF (fitz):    {'✓ Available' if processor.has_pymupdf else '✗ NOT INSTALLED'}")
    print(f"  pdfplumber:        {'✓ Available' if processor.has_pdfplumber else '✗ NOT INSTALLED'}")
    print(f"  Tesseract OCR:     {'✓ Available' if processor.has_ocr else '✗ NOT AVAILABLE'}")
    print(f"  pdf2image:         {'✓ Available' if processor.has_pdf2image else '✗ NOT INSTALLED'}")
    
    if processor.tesseract_path:
        print(f"  Tesseract path:    {processor.tesseract_path}")
    if processor.poppler_path:
        print(f"  Poppler path:      {processor.poppler_path}")
    
    # Get all PDFs
    all_pdfs = list(data_dir.rglob("*.[pP][dD][fF]"))
    print(f"\n📁 Found {len(all_pdfs)} PDF files in {data_dir}")
    
    # Sample PDFs from each category
    categories = {}
    for pdf in all_pdfs:
        cat = pdf.parent.name
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(pdf)
    
    print(f"\n📊 Categories found: {list(categories.keys())}")
    
    # Test a sample from each category
    results = {
        'success': [],
        'no_text': [],
        'scanned': [],
        'error': [],
    }
    
    print("\n" + "-" * 70)
    print("TESTING SAMPLE PDFs")
    print("-" * 70)
    
    for cat_name, pdfs in categories.items():
        print(f"\n📂 Category: {cat_name}")
        
        # Test first few files
        for pdf_path in pdfs[:max_files]:
            print(f"\n  Testing: {pdf_path.name}")
            
            try:
                result = processor.extract_text(pdf_path)
                
                text = result.get('text', '')
                text_length = len(text.strip())
                method = result.get('method', 'unknown')
                is_scanned = result.get('is_scanned', False)
                error = result.get('error')
                
                print(f"    Method: {method}")
                print(f"    Text length: {text_length} characters")
                print(f"    Is scanned: {is_scanned}")
                
                if error:
                    print(f"    ⚠️  Error: {error}")
                
                if result['success']:
                    print(f"    ✓ SUCCESS - Preview: {text[:100]}...")
                    results['success'].append(pdf_path.name)
                elif is_scanned:
                    print(f"    ✗ SCANNED PDF - OCR needed but not available/failed")
                    results['scanned'].append(pdf_path.name)
                elif text_length < 50:
                    print(f"    ✗ NO TEXT - PDF has no extractable text")
                    results['no_text'].append(pdf_path.name)
                else:
                    print(f"    ✗ FAILED - {error}")
                    results['error'].append(pdf_path.name)
                    
            except Exception as e:
                print(f"    ✗ EXCEPTION: {e}")
                results['error'].append(pdf_path.name)
    
    # Summary
    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)
    print(f"\n  ✓ Successful:     {len(results['success'])}")
    print(f"  ✗ Scanned (OCR):  {len(results['scanned'])}")
    print(f"  ✗ No text:        {len(results['no_text'])}")
    print(f"  ✗ Errors:         {len(results['error'])}")
    
    # Recommendations
    print("\n" + "-" * 70)
    print("RECOMMENDATIONS")
    print("-" * 70)
    
    if results['scanned']:
        print("""
🔧 SCANNED PDFs DETECTED - Install OCR:

   1. Install Tesseract OCR:
      - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
      - Install to: C:\\Program Files\\Tesseract-OCR
      
   2. Install Poppler (for pdf2image):
      - Windows: Download from https://github.com/oschwartz10612/poppler-windows/releases
      - Extract to: C:\\Program Files\\poppler
      
   3. Set environment variables:
      set TESSERACT_PATH=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
      set POPPLER_PATH=C:\\Program Files\\poppler\\Library\\bin
      
   4. Or add to config.yaml:
      pdf:
        ocr:
          enabled: true
          tesseract_path: "C:/Program Files/Tesseract-OCR/tesseract.exe"
          poppler_path: "C:/Program Files/poppler/Library/bin"
""")
    
    if results['no_text']:
        print("""
⚠️  PDFs WITH NO TEXT:
   These PDFs might be:
   - Image-only PDFs (need OCR)
   - Encrypted/protected PDFs
   - Corrupted files
   
   Try opening them manually to check their content.
""")
    
    if not processor.has_pymupdf and not processor.has_pdfplumber:
        print("""
⚠️  NO PDF LIBRARIES INSTALLED:
   pip install PyMuPDF pdfplumber
""")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Diagnose PDF loading issues")
    parser.add_argument("--data_dir", type=str, required=True, help="Data directory")
    parser.add_argument("--max_files", type=int, default=5, help="Max files to test per category")
    
    args = parser.parse_args()
    
    diagnose_pdfs(args.data_dir, args.max_files)