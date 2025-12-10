"""FastAPI backend for Multi-Modal RAG QA System."""

import os
import shutil
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qa_pipeline import QAPipeline

# Initialize FastAPI app
app = FastAPI(title="Multi-Modal RAG QA System")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Templates and static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/extracted_data", StaticFiles(directory="extracted_data"), name="extracted_data")

# Initialize QA pipeline
qa_pipeline = None

# Upload directory
UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


class QuestionRequest(BaseModel):
    """Request model for questions."""
    question: str
    top_k: int = 5


@app.on_event("startup")
async def startup_event():
    """Initialize QA pipeline on startup."""
    global qa_pipeline
    qa_pipeline = QAPipeline()
    print("QA Pipeline initialized")


@app.get("/")
async def index(request: Request):
    """Serve main page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process PDF document.
    
    Args:
        file: PDF file upload
        
    Returns:
        Processing statistics
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        # Save uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process document
        stats = qa_pipeline.process_document(str(file_path))
        
        return {
            "status": "success",
            "message": f"Document '{file.filename}' processed successfully",
            "stats": stats
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.post("/api/query")
async def query_document(request: QuestionRequest):
    """
    Answer question about uploaded document.
    
    Args:
        request: Question request with question and top_k
        
    Returns:
        Answer with sources
    """
    try:
        result = qa_pipeline.answer_question(
            question=request.question,
            top_k=request.top_k
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@app.get("/api/status")
async def get_status():
    """
    Get system status.
    
    Returns:
        Current system status
    """
    try:
        status = qa_pipeline.get_status()
        return {
            "status": "ready",
            **status
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.post("/api/clear")
async def clear_data():
    """
    Clear all indexed data.
    
    Returns:
        Confirmation message
    """
    try:
        qa_pipeline.clear_data()
        
        # Clear uploaded files
        for file in UPLOAD_DIR.glob("*.pdf"):
            file.unlink()
        
        return {
            "status": "success",
            "message": "All data cleared"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing data: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
