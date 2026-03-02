import os
import glob
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Resolve paths relative to the project root (doubt_solver/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    load_dotenv(os.path.join(BASE_DIR, ".env"))

    pdf_dir = os.path.join(BASE_DIR, "data", "docs")
    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/docs/. Please add PDFs first.")
        return

    print(f"Found {len(pdf_files)} PDF(s) in {pdf_dir}")

    # Load all PDFs
    all_docs = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        all_docs.extend(docs)
        print(f"  Loaded: {pdf_path} ({len(docs)} pages)")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=50
    )
    chunks = splitter.split_documents(all_docs)

    # Parse metadata from filename
    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        stem = Path(source).stem
        parts = stem.split("_")
        chunk.metadata["subject"] = parts[0] if len(parts) >= 1 else "General"
        chunk.metadata["topic"] = "_".join(parts[1:]) if len(parts) >= 2 else "General"

    # Embed and save
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(os.path.join(BASE_DIR, "vector_store"))

    print(f"Ingestion complete. {len(chunks)} chunks indexed.")


if __name__ == "__main__":
    main()
