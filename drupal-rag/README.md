# Local Agentic Drupal Assistant

This project creates a local RAG-based assistant for a Drupal codebase. It indexes Drupal files, stores them in a local Chroma vector database, exposes search and file tools through FastAPI, and connects those tools to VS Code through MCP.

## Architecture

```text
Drupal Project
    ↓
config.py
    ↓
index.py
    ↓
Chroma Vector Database
    ↓
server.py
    ↓
mcp_server.py
    ↓
VS Code / Continue / MCP Client
```

# config.py 

config.py stores shared configuration used by the rest of the application.
It loads environment variables from .env, such as:

DRUPAL_ROOT points to the Drupal codebase that should be indexed and searched.
```python
DRUPAL_ROOT=</file-path/web>
```

DB_DIR points where the local Chroma vector database is stored.
```python
DB_DIR=</file-path/docs>
```

Other configuration includes:
```python
DOC_EXTS
CODE_EXTS
IGNORE_EXTS
IGNORE_DIRS
ALLOWED_COMMANDS
```
These control which files are indexed, which files are skipped, and which terminal commands the local agent is allowed to run.

# index.py
index.py builds the local knowledge base.

It scans the Drupal project defined by DRUPAL_ROOT, loads supported files, splits them into smaller chunks, creates embeddings, and stores those embeddings in Chroma.

```text
Drupal files
    ↓
Load files
    ↓
Convert to LangChain Documents
    ↓
Split into chunks
    ↓
Create embeddings
    ↓
Store in Chroma
```

Create embedding model: This model converts text into numerical vectors
```python
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

## Run this file when:
- setting up the project for the first time
- adding new Drupal files
- changing large parts of the Drupal codebase
- rebuilding the vector database

Command:
```python
python index.py
```

# server.py - RAG API
server.py exposes the RAG system as a local FastAPI server.
It loads the existing Chroma database and provides local HTTP endpoints.

Main endpoints:
```text
POST /search
POST /read-file
POST /write-file
POST /run-command
```

server.py uses Chroma like this:
```text
Question
  ↓
Embedding model converts question into a vector
  ↓
Chroma finds similar Drupal chunks
  ↓
server.py returns those chunks
  ↓
Ollama reads them and writes the answer
```


## /search
Searches the Chroma vector database for Drupal code or documentation related to a question.
Example:
```json
{
  "query": "How does CodeWsywygFormatter render output?"
}
```

## /read-file
Reads a file from the Drupal project. The path must be relative to DRUPAL_ROOT.
Example:
```json
{
  "path": "modules/custom/code_wyswyg/src/Plugin/Field/FieldFormatter/CodeWsywygFormatter.php"
}
```

## /write-file
Writes or updates a file inside the Drupal project.
Example:
```json
{
  "path": "tmp/test.txt",
  "content": "Hello Drupal RAG!"
}
```

## /run-command
Runs approved local commands such as Drush, Composer, or PHPUnit.
Only commands listed in ALLOWED_COMMANDS are allowed.
Start the server with:
Example:
```bash
uvicorn server:app --reload --port 8000
```
Then open:
http://127.0.0.1:8000/docs

## mcp_server.py - tool adapter
mcp_server.py connects the FastAPI tools to VS Code-compatible MCP clients.
MCP stands for Model Context Protocol. It allows tools like Continue, Cline, or other coding assistants to call local functions.

This file exposes tools such as:
```text
search_drupal_docs
read_drupal_file
write_drupal_file
run_drupal_command
```
Each MCP tool calls the FastAPI server running at:
```text
http://127.0.0.1:8000
```
For example:
```text
VS Code
    ↓
MCP tool call
    ↓
mcp_server.py
    ↓
FastAPI endpoint
    ↓
Drupal project / Chroma DB
```

This lets a VS Code assistant search the Drupal RAG, read project files, write files, and run safe local commands.

# Local Model - Brain
The assistant uses Ollama locally.

## Installing and Running Ollama on Mac
```bash
brew install ollama
brew services start ollama
brew services stop ollama
```

## Run and Download an AI Model
```bash
ollama pull qwen3
ollama run qwen3
```

## 1. Continue talks to Ollama
Continue can be configured to use Ollama with:
```ymal
name: Local Config
version: 1.0.0
schema: v1

models:
  - name: Qwen3
    provider: ollama
    model: qwen3
```
That tells Continue:
```text
Use local Ollama at localhost:11434
```
So when you type a question, Continue sends the prompt to:
```text
You ask Continue:
"Explain CodeWsywygFormatter"

Continue sends prompt to Qwen3:
"What should I do?"

Qwen3 decides:
"I should call search_drupal_docs"

Continue calls:
mcp_server.py → search_drupal_docs()

mcp_server.py calls:
server.py at http://127.0.0.1:8000/search

server.py searches:
Chroma DB

Result goes back:
server.py → mcp_server.py → Continue → Qwen3

Qwen3 writes the final answer.
```
## Continue talks to mcp_server.py
Your MCP config tells Continue:


# Typical Workflow
1. Set .env Environment
2. Run:
```bash
python index.py
```
3. Start the FastAPI server:
```bash
uvicorn server:app --reload --port 8000
```
4. On separate Terminal Run
```bash
python mcp_server.py
```
5. Run LLM
```bash
brew services start ollama
ollama run qwen3
```
6. Connect VS Code through Continue or MCP Client mcp_server.py
6. Ask the assistant questions about the Drupal project
Example prompts:
```text
Search the Drupal RAG for CodeWsywygFormatter and explain what it does.
Read the formatter plugin file and suggest improvements.
Find where this module defines its routes.
Run drush cr.   
```

# Full Process
```text
You
 ↓
VS Code / Continue
 ↓
Ollama / Qwen3
 ↓ decides to use tool
VS Code / Continue
 ↓
mcp_server.py
 ↓ HTTP request
server.py
 ↓
Chroma / Drupal files
 ↓
server.py
 ↓
mcp_server.py
 ↓
Continue
 ↓
Ollama / Qwen3
 ↓
Answer
```
# Commands
```bash
# Set Conda Environment
conda activate
conda deactivate
conda create -n drupal_rag python=3.12.2
conda activate drupal_rag 
# Removing Environment
conda env remove -n drupal_rag
# Set Default Conda
conda config --set auto_activate_base false
conda config --set auto_activate_base true

# Install Ollama
brew install ollama
# Starting and Stopping Ollama
brew services start ollama
brew services stop ollama
# List installed brew Services
brew services list

# Usual Process
conda activate drupal_rag 
uvicorn server:app --reload --port 8000
python mcp_server.py
```