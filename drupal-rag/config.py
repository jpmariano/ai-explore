from pathlib import Path
import os

from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

DRUPAL_ROOT = Path(
    os.getenv("DRUPAL_ROOT")
)
DB_DIR = os.getenv("DB_DIR")

DOC_EXTS = {".md", ".txt", ".rst"}
CODE_EXTS = {
    ".php", ".module", ".inc", ".install",
    ".theme", ".yml", ".twig", ".js", ".css"
}

# Files we never want to index.
IGNORE_EXTS = {
    ".sqlite",
    ".gz",
    ".zip",
    ".tar",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".pdf",
    ".mp4",
    ".mov",
    ".sql"
}

IGNORE_DIRS = {
    "vendor",
    "node_modules",
    ".git",
    "web/sites/default/files",
}

ALLOWED_COMMANDS = {
    "phpunit",
    "composer",
    "drush",
    "vendor/bin/phpunit",
}