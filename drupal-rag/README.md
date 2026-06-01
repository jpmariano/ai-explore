
```bash

conda activate
conda deactivate
conda create -n drupal_rag python=3.12.2
conda activate drupal_rag 
conda env remove -n echomimic
conda activate myenv1
conda config --set auto_activate_base false
conda config --set auto_activate_base true

brew install ollama

brew services start ollama
brew services stop ollama
brew services list
conda activate drupal_rag 
uvicorn server:app --reload --port 8000

python mcp_server.py
```