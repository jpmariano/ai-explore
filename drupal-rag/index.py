# --------------------------------------------------
# Import Libraries
# Document: Every file we load will be converted into a Document so LangChain can process it consistently
# RecursiveCharacterTextSplitter: Splits large files into smaller chunks before embedding.
# Chroma is our vector database
# HuggingFaceEmbeddings: Converts text into vectors without requiring OpenAI
# --------------------------------------------------
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --------------------------------------------------
# Import and use configurations
# --------------------------------------------------
from config import DRUPAL_ROOT, DB_DIR, DOC_EXTS, CODE_EXTS, IGNORE_DIRS, IGNORE_EXTS

# --------------------------------------------------
# Create embedding model: This model converts text into numerical vectors
# --------------------------------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------------------
# Determine if IGNORE_DIRS and IGNORE_EXTS should be skipped
# --------------------------------------------------
def should_skip(path):
    return any(part in IGNORE_DIRS for part in path.parts)

def should_skip_file(path):
    return path.suffix.lower() in IGNORE_EXTS

# --------------------------------------------------
# Load Drupal files into LangChain Documents: Converts files into Document objects
# --------------------------------------------------
def load_files():
    docs = []
    # Recursively search every file and directory
    for path in DRUPAL_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if should_skip(path):
            continue

        if should_skip_file(path):
            continue
        
        if path.suffix in DOC_EXTS or path.suffix in CODE_EXTS:
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                # Create a LangChain Document.
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(path.relative_to(DRUPAL_ROOT)),
                            "extension": path.suffix,
                            "type": "doc" if path.suffix in DOC_EXTS else "code",
                        },
                    )
                )

    return docs

# --------------------------------------------------
# Load all Drupal files: documents = [Document(...),Document(...),Document(...)]
# --------------------------------------------------
documents = load_files()

# --------------------------------------------------
# Split documents into chunks for easy retrieval later
# --------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=[
        "\n## ",
        "\n### ",
        "\nfunction ",
        "\nclass ",
        "\npublic function ",
        "\n\n",
        "\n",
        " ",
        "",
    ],
)
# Split all documents into chunks.
chunks = splitter.split_documents(documents)


# --------------------------------------------------
# Create Chroma vector database: Chroma persists everything into DB_DIR
# --------------------------------------------------
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=DB_DIR,
)

print(f"Indexed {len(chunks)} chunks into {DB_DIR}")