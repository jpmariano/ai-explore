from pathlib import Path
import subprocess

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import DB_DIR, DRUPAL_ROOT, ALLOWED_COMMANDS


app = FastAPI()


embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embedding,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 8})


# -------------------------
# Helpers
# -------------------------

def safe_path(relative_path: str) -> Path:
    """
    Prevents the API from reading/writing outside your Drupal project.
    """
    path = (DRUPAL_ROOT / relative_path).resolve()

    if not str(path).startswith(str(DRUPAL_ROOT.resolve())):
        raise HTTPException(status_code=400, detail="Unsafe path")

    return path


# -------------------------
# Request models
# -------------------------

class SearchRequest(BaseModel):
    query: str


class FileRequest(BaseModel):
    path: str


class WriteFileRequest(BaseModel):
    path: str
    content: str


class CommandRequest(BaseModel):
    command: list[str]


# -------------------------
# Tool 1: Search RAG
# -------------------------

@app.post("/search")
def search_docs(request: SearchRequest):
    docs = retriever.invoke(request.query)

    return {
        "results": [
            {
                "source": doc.metadata.get("source"),
                "type": doc.metadata.get("type"),
                "content": doc.page_content,
            }
            for doc in docs
        ]
    }


# -------------------------
# Tool 2: Read file
# -------------------------

@app.post("/read-file")
def read_file(request: FileRequest):
    path = safe_path(request.path)

    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    if not path.is_file():
        raise HTTPException(status_code=400, detail="Path is not a file")

    return {
        "path": request.path,
        "content": path.read_text(encoding="utf-8"),
    }


# -------------------------
# Tool 3: Write file
# -------------------------

@app.post("/write-file")
def write_file(request: WriteFileRequest):
    path = safe_path(request.path)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(request.content, encoding="utf-8")

    return {
        "status": "written",
        "path": request.path,
    }


# -------------------------
# Tool 4: Run safe command
# -------------------------

@app.post("/run-command")
def run_command(request: CommandRequest):
    if not request.command:
        raise HTTPException(status_code=400, detail="Empty command")

    executable = request.command[0]

    if executable not in ALLOWED_COMMANDS:
        raise HTTPException(
            status_code=403,
            detail=f"Command not allowed: {executable}",
        )

    result = subprocess.run(
        request.command,
        cwd=DRUPAL_ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )

    return {
        "command": request.command,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }