import os
import tempfile
import uvicorn

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, validator
from dotenv import load_dotenv

# Load environment variables BEFORE importing agent
load_dotenv()

from agent import CVCoachAgent

app = FastAPI(
    title="PathFinder TN API",
    version="2.0.0",
    description="Agentic RAG career coach powered by llama-3.1-8b-instant via Groq"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialise agent once at startup
try:
    agent = CVCoachAgent()
    print("PathFinder TN agent initialised successfully.")
    print("Model: llama-3.1-8b-instant (Groq)")
    print("Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local)")
except Exception as e:
    print(f"FATAL: Could not initialise agent: {e}")
    raise


# ── Request/Response Models ──────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

    @validator("message")
    def message_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Message cannot be empty.")
        return v.strip()

    @validator("session_id")
    def session_id_must_not_be_empty(cls, v):
        if not v or not v.strip():
            return "default"
        return v.strip()


class ResetRequest(BaseModel):
    session_id: str = "default"


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "status": "PathFinder TN API is running",
        "model": "llama-3.1-8b-instant",
        "provider": "Groq",
        "embeddings": "sentence-transformers/all-MiniLM-L6-v2",
        "version": "2.0.0"
    }


@app.get("/health")
async def health_check():
    """Quick health check endpoint."""
    return {"status": "ok", "model": "llama-3.1-8b-instant"}


@app.post("/upload")
async def upload_cv(
    file: UploadFile = File(...),
    session_id: str = Query(default="default")
):
    """
    Upload a PDF CV. The file is parsed, chunked, embedded into FAISS,
    and the agent generates an initial analysis response.
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted (.pdf extension required).")

    # Validate file size — reject files over 10 MB
    MAX_SIZE_BYTES = 10 * 1024 * 1024
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")

    tmp_path = None
    try:
        # Write to a temporary file for PyMuPDF to process
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        print(f"Processing CV for session '{session_id}' — file: {file.filename} ({len(content)} bytes)")
        result = agent.load_cv(tmp_path, session_id)

        return JSONResponse(content={
            "status": "success",
            "message": result["message"],
            "cv_summary": result["cv_summary"]
        })

    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        print(f"UPLOAD ERROR for session '{session_id}': {error_msg}")
        # Return a structured error so the frontend can display it properly
        raise HTTPException(status_code=500, detail=error_msg)

    finally:
        # Always clean up the temp file
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Send a message to the career coach agent.
    The agent uses conversation memory and CV context (if loaded) to respond.
    """
    try:
        response = agent.chat(request.message, request.session_id)
        return JSONResponse(content={
            "status": "success",
            "response": response
        })
    except Exception as e:
        error_msg = str(e)
        print(f"CHAT ERROR for session '{request.session_id}': {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)


@app.post("/reset")
async def reset_session(request: ResetRequest):
    """
    Clear agent memory and vector store for the given session.
    """
    try:
        agent.reset_session(request.session_id)
        return JSONResponse(content={
            "status": "success",
            "message": f"Session '{request.session_id}' has been reset."
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
