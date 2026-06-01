from pathlib import Path

DRUPAL_ROOT = Path(
    "/Users/johnpaulmariano/Documents/huggingface/drupal-rag"
)

DB_DIR = "./docs"

DOC_EXTS = {".md", ".txt", ".rst"}
CODE_EXTS = {
    ".php", ".module", ".inc", ".install",
    ".theme", ".yml", ".twig", ".js", ".css"
}

IGNORE_DIRS = {
    "vendor",
    "node_modules",
    ".git",
    "web/sites/default/files",
}