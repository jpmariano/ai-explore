# --------------------------------------------------
# Import Libraries
# Chroma is our vector database
# ChatOllama lets LangChain talk to a local Ollama model
# Prompt template helps us structure what we send to the LLM
# Embedding model used to convert your question into a vector
# --------------------------------------------------
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings

# DB_DIR tells Chroma where your saved vector database lives.
from config import DB_DIR

# --------------------------------------------------
# Create embedding model
# --------------------------------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------------------
# Open existing Chroma database
# --------------------------------------------------
vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embedding,
)
# --------------------------------------------------
# Create retriever: k=6 means top 6 most relevant chunks.
# --------------------------------------------------
retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

# --------------------------------------------------
# Create local LLM
# --------------------------------------------------
llm = ChatOllama(model="qwen3")

# --------------------------------------------------
# Create prompt template
# --------------------------------------------------
prompt = ChatPromptTemplate.from_template("""
You are a Drupal expert.

Answer using only the supplied context.
Mention relevant file paths when useful.

Context:
{context}

Question:
{question}
""")

# --------------------------------------------------
# Start interactive question loop
# --------------------------------------------------
while True:
    question = input("\nQuestion: ")

    if question.lower() in {"quit", "exit"}:
        break
    
    # --------------------------------------------------
    # Retrieve relevant Drupal chunks
    # 1. Converts your question into an embedding
    # 2. Searches Chroma for similar chunks
    # 3. Returns the top matching documents
    # --------------------------------------------------
    docs = retriever.invoke(question)

    # --------------------------------------------------
    # Build context for the LLM: lets the LLM answer with file references
    # --------------------------------------------------
    context = "\n\n".join(
        f"FILE: {doc.metadata.get('source')}\n{doc.page_content}"
        for doc in docs
    )

    # --------------------------------------------------
    # Ask the LLM
    # We send two things into the prompt:
    # 1. context  = relevant Drupal chunks
    # 2. question = your actual question
    # --------------------------------------------------
    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question,
        )
    )
    
    # --------------------------------------------------
    # Print the answer
    # --------------------------------------------------
    print("\nANSWER:\n")
    print(response.content)

    # --------------------------------------------------
    # Print sources
    # --------------------------------------------------
    print("\nSOURCES:")
    for doc in docs:
        print("-", doc.metadata.get("source"))