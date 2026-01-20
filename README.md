# Smart Document Classifier

CNN-RNN Hybrid Deep Learning Model for Legal Document Classification.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. For Scanned PDFs (OCR Support)

**Windows:**
- Install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
- Install Poppler: https://github.com/oschwartz10612/poppler-windows/releases
- Update paths in `src/pdf_processor.py`

### 3. Prepare Training Data

```
training_data/
├── AUTH_SUIT/
│   ├── doc1.pdf
│   └── doc2.pdf
├── DEFAULT_JMT/
│   └── doc3.pdf
└── WAGE_GARN/
    └── doc4.pdf
```

### 4. Train Model

```bash
python scripts/train.py --data_dir "training_data" --epochs 50
```

### 5. Classify Documents

```bash
# Single file
python scripts/classify.py --input "document.pdf" --model "models/"

# Folder
python scripts/classify.py --input "C:/documents" --output "classified/" --model "models/"
```

### 6. Web Interface

```bash
streamlit run ui/app.py
```

## Features

- OCR support for scanned PDFs
- CNN-RNN hybrid architecture with attention
- Legal domain-specific preprocessing
- Multi-class classification
- Confidence scoring
- Batch processing
- Web UI

## Project Structure

```
smart_doc_classifier/
├── src/
│   ├── model.py           # CNN-RNN model
│   ├── pdf_processor.py   # PDF extraction + OCR
│   ├── text_preprocessor.py
│   ├── embeddings.py
│   ├── dataset.py
│   ├── trainer.py
│   └── classifier.py
├── scripts/
│   ├── train.py
│   └── classify.py
├── ui/
│   └── app.py             # Streamlit UI
├── models/                # Saved models
├── config.yaml
└── requirements.txt
```
