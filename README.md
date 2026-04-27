# DocuFix AI 🇮🇳

AI-Powered Indian Document Mismatch Detector & Correction Assistant

## Stack
- **Frontend**: Vanilla HTML/CSS/JS (index.html) — dark themed, mobile-friendly
- **Backend**: Python Flask + ChromaDB + Sentence Transformers
- **Vector DB**: ChromaDB with `all-MiniLM-L6-v2` (384-dim embeddings)
- **OCR**: pytesseract (Tesseract)

## Run Locally

### Frontend only (demo mode)
Just open `index.html` in any browser — works standalone with simulated data.

### Full stack
```bash
# Install dependencies
pip install -r requirements.txt

# Start backend (port 5001)
python backend.py

# Open index.html in browser
```

## Features
- Upload 2+ Indian documents (Aadhaar, PAN, Passport, Marksheet, Voter ID)
- OCR field extraction (name, DOB, address, gender)
- ChromaDB vector embeddings for semantic similarity search
- Mismatch detection with severity scoring
- Step-by-step fix guide
- Cosine similarity scores per document

## API Endpoints
- `POST /api/analyze` — analyze documents, returns mismatches + vector stats
- `GET /api/vector-stats` — ChromaDB collection info
- `POST /api/reset` — clear vector store

## Vector DB Architecture
```
Document Upload
    → OCR field extraction
    → Sentence-transformer embeddings (384-dim)
    → ChromaDB upsert (cosine similarity space)
    → Cross-document query per field
    → Similarity scores → mismatch detection
```
