# Multi-Modal Document Intelligence

A powerful RAG-based Question Answering system that extracts and analyzes text, tables, and images from PDF documents using advanced AI techniques.

# Demo
<img width="2880" height="1800" alt="image" src="https://github.com/user-attachments/assets/953330c5-7c37-4c2f-984f-103b01656f6b" />
<img width="2880" height="1800" alt="image" src="https://github.com/user-attachments/assets/445b0cb9-784e-44c8-9a7f-930e64b9ce6d" />
<img width="2880" height="1800" alt="image" src="https://github.com/user-attachments/assets/9aa8a2d1-1a15-48a8-87d0-4e34b383a04b" />




## Features

- **Multi-Modal Extraction**: Extracts text, tables, and images from PDFs
- **OCR Technology**: Uses PaddleOCR to extract text from charts and images
- **Semantic Search**: FAISS vector store with OpenAI embeddings
- **Smart QA**: GPT-4 powered answers with source citations
- **Modern UI**: Clean, responsive web interface

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create `.env` file with your OpenAI API key:
```
OPENAI_API_KEY=your-api-key-here
```

## Usage

1. Start the server:
```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

2. Open your browser to: `http://localhost:8000`

3. Upload a PDF document

4. Ask questions about the document content

## Technology Stack

- **Backend**: FastAPI
- **Frontend**: HTML, CSS, JavaScript
- **PDF Processing**: pdfplumber, PyMuPDF
- **OCR**: PaddleOCR
- **Embeddings**: OpenAI text-embedding-3-large
- **Vector Database**: FAISS
- **LLM**: GPT-4-turbo-preview

## Project Structure

```
├── app.py                 # FastAPI application
├── qa_pipeline.py         # Main QA orchestration
├── ingestion/            
│   ├── pdf_processor.py   # PDF extraction
│   ├── chunker.py         # Document chunking
│   ├── embeddings.py      # Embedding generation
│   └── vector_store.py    # FAISS vector store
├── templates/
│   └── index.html         # Web interface
├── static/
│   ├── style.css          # Styling
│   └── script.js          # Client-side logic
└── uploads/               # Uploaded PDFs
```

## API Endpoints

- `GET /` - Web interface
- `POST /api/upload` - Upload PDF document
- `POST /api/query` - Ask questions
- `GET /api/status` - Get system status
- `POST /api/clear` - Clear all data

## License

MIT
