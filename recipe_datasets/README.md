# Install Python Libraries

```bash
python -m pip install sentence-transformers

python -c "from sentence_transformers import SentenceTransformer; print('OK')"

```
To start or activate
```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install sentence-transformers
  deactivate
```
# RAG Steps
                ┌─────────────┐
                │  Recipes    │
                └──────┬──────┘
                       │
                       ▼
               Create Embeddings
                       │
                       ▼
                 Vector Store
                       │
                       │  ← Retrieval
User Question ─────────┘
       │
       ▼
Retrieve Top Recipes
       │
       ▼
Build Context
       │
       ▼
      LLM          ← Generation
       │
       ▼
     Answer