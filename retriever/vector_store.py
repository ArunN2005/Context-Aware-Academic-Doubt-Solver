import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Resolve paths relative to the project root (doubt_solver/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_vector_store():
    """Load the FAISS vector store from disk."""
    load_dotenv(os.path.join(BASE_DIR, ".env"))

    store_path = os.path.join(BASE_DIR, "vector_store")
    if not os.path.exists(store_path) or len(os.listdir(store_path)) == 0:
        raise FileNotFoundError(
            "Vector store not found. Please run ingest.py first."
        )

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.load_local(
        store_path, embeddings, allow_dangerous_deserialization=True
    )
