from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from models import AskRequest, AskResponse
import rag
from config import settings
from utils import extract_text

app = FastAPI(title="Document Q&A RAG System")

# Enable CORS for browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    # 415 Wrong Type
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=415, detail="Invalid file type. Only .txt files are supported.")
        
    content = await file.read()
    
    # 400 Empty content
    if not content:
         raise HTTPException(status_code=400, detail="File is empty.")
         
    try:
        text_content = extract_text(content)
        if not text_content.strip():
            raise HTTPException(status_code=400, detail="File does not contain valid text.")
    except ValueError as e:
        raise HTTPException(status_code=415, detail=str(e))

    try:
        # Process Document using RAG 
        result = rag.process_upload(text_content)
        return {
            "document_id": result["document_id"],
            "filename": file.filename,
            "total_chunks": result["total_chunks"]
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unavailable during processing: {str(e)}")


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    try:
        result = rag.answer_question(request.document_id, request.question)
        return AskResponse(
            answer=result["answer"],
            sources=result["sources"]
        )
    except ValueError as e:
        # Document search failures raise ValueError in RAG internals
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        # External calls e.g., to Groq LLM failed
        raise HTTPException(status_code=503, detail=f"LLM extraction failure: {str(e)}")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "llm": f"Groq - {settings.LLM_MODEL}",
        "embedding": settings.EMBEDDING_MODEL
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
