import streamlit as st
import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from retriever.vector_store import load_vector_store
from pipeline.classifier import classify_doubt
from pipeline.reranker import rerank_chunks
from pipeline.prompt_router import get_prompt
from pipeline.generator import generate_answer
from pipeline.evaluator import evaluate_answer

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Academic Doubt Solver", layout="centered")


@st.cache_resource
def get_vectorstore():
    return load_vector_store()


def process_uploaded_pdf(uploaded_file, subject, topic):
    """Process an uploaded PDF into a temporary FAISS vector store."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        if not pages:
            raise ValueError("PDF appears to be empty or could not be parsed.")

        splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError("No content could be extracted from this PDF.")

        for chunk in chunks:
            chunk.metadata["source"] = uploaded_file.name
            chunk.metadata["subject"] = subject if subject else "Uploaded"
            chunk.metadata["topic"] = topic if topic else "General"

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        temp_vectorstore = FAISS.from_documents(chunks, embeddings)

        return temp_vectorstore, len(chunks)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# Sidebar
st.sidebar.title("About")
st.sidebar.markdown("""
This system uses 5 custom AI components:
- **Auto Doubt Classifier** - detects doubt type automatically
- **Doubt-Type Reranker** - reranks by context alignment
- **Prompt Router** - picks the right prompt template
- **CoT Generator** - 2-stage chain-of-thought generation
- **LLM-as-Judge** - evaluates quality before showing answer
""")
st.sidebar.info("Built by Arun N & Adhithia Kumar M | Team 22 | CSE23475 Generative AI")

# Main UI
st.title("Context-Aware Academic Doubt Solver")
st.caption("For Engineering Students | Powered by RAG + Custom AI Pipeline")
st.divider()

mode = st.radio(
    "Choose Knowledge Source",
    ["Use Pre-loaded Knowledge Base", "Upload My Own PDF", "Use Both (Knowledge Base + Uploaded PDF)"],
    horizontal=True,
)

subject = None
uploaded_file = None

if mode == "Use Pre-loaded Knowledge Base":
    subject = st.selectbox("Select Subject", ["DSA", "DBMS", "Thermodynamics"])
    topic = st.text_input("Enter Topic", placeholder="e.g. Binary Trees, SQL Joins, Carnot Cycle")
    doubt = st.text_area("Type your doubt", height=150, placeholder="e.g. What is the difference between BFS and DFS?")

elif mode == "Upload My Own PDF":
    topic = st.text_input("Enter Topic", placeholder="e.g. Binary Trees, SQL Joins, Carnot Cycle")
    doubt = st.text_area("Type your doubt", height=150, placeholder="e.g. What is the difference between BFS and DFS?")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    st.caption("Your PDF is processed temporarily and is not stored anywhere.")

elif mode == "Use Both (Knowledge Base + Uploaded PDF)":
    subject = st.selectbox("Select Subject", ["DSA", "DBMS", "Thermodynamics"])
    topic = st.text_input("Enter Topic", placeholder="e.g. Binary Trees, SQL Joins, Carnot Cycle")
    doubt = st.text_area("Type your doubt", height=150, placeholder="e.g. What is the difference between BFS and DFS?")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    st.caption("Your PDF is processed temporarily and is not stored anywhere.")

submit = st.button("Solve My Doubt", type="primary")

if submit:
    if not doubt.strip():
        st.warning("Please enter a doubt first.")
    else:
        try:
            # --- Classification ---
            with st.spinner("Classifying your doubt..."):
                doubt_type = classify_doubt(doubt)
            st.info(f"Doubt Type Detected: **{doubt_type}**")

            # --- Retrieval ---
            chunks_retrieved = []

            if mode == "Use Pre-loaded Knowledge Base":
                vectorstore = get_vectorstore()
                with st.spinner("Retrieving relevant content..."):
                    search_query = f"{subject} {topic} {doubt}"
                    try:
                        # Try subject + topic filter first for precision
                        chunks_retrieved = vectorstore.similarity_search(search_query, k=8, filter={"subject": subject, "topic": topic})
                        if len(chunks_retrieved) == 0:
                            chunks_retrieved = vectorstore.similarity_search(search_query, k=8, filter={"subject": subject})
                        if len(chunks_retrieved) == 0:
                            chunks_retrieved = vectorstore.similarity_search(search_query, k=8)
                    except Exception:
                        try:
                            chunks_retrieved = vectorstore.similarity_search(search_query, k=8, filter={"subject": subject})
                        except Exception:
                            chunks_retrieved = vectorstore.similarity_search(search_query, k=8)

            elif mode == "Upload My Own PDF":
                if uploaded_file is None:
                    st.warning("Please upload a PDF file first.")
                    st.stop()
                search_query = f"{topic} {doubt}"
                try:
                    with st.spinner("Reading and indexing your PDF..."):
                        # Derive subject from filename if possible (e.g. DSA_Sorting.pdf -> DSA)
                        pdf_subject = Path(uploaded_file.name).stem.split("_")[0] if "_" in uploaded_file.name else "Uploaded"
                        temp_vectorstore, num_chunks = process_uploaded_pdf(uploaded_file, pdf_subject, topic)
                    st.success(f"Extracted and indexed {num_chunks} chunks from your PDF.")
                except ValueError as ve:
                    st.error(str(ve))
                    st.stop()
                except Exception:
                    st.error("Could not read the PDF. Make sure it is a valid non-scanned PDF.")
                    st.stop()
                with st.spinner("Retrieving relevant content..."):
                    chunks_retrieved = temp_vectorstore.similarity_search(search_query, k=8)

            elif mode == "Use Both (Knowledge Base + Uploaded PDF)":
                if uploaded_file is None:
                    st.warning("Please upload a PDF file first.")
                    st.stop()
                search_query = f"{subject} {topic} {doubt}"
                try:
                    with st.spinner("Reading and indexing your PDF..."):
                        temp_vectorstore, num_chunks = process_uploaded_pdf(uploaded_file, subject, topic)
                    st.success(f"Extracted and indexed {num_chunks} chunks from your PDF.")
                except ValueError as ve:
                    st.error(str(ve))
                    st.stop()
                except Exception:
                    st.error("Could not read the PDF. Make sure it is a valid non-scanned PDF.")
                    st.stop()
                vectorstore = get_vectorstore()
                with st.spinner("Retrieving relevant content..."):
                    try:
                        # Try subject + topic filter first for precision
                        results_kb = vectorstore.similarity_search(search_query, k=5, filter={"subject": subject, "topic": topic})
                        if len(results_kb) == 0:
                            results_kb = vectorstore.similarity_search(search_query, k=5, filter={"subject": subject})
                        if len(results_kb) == 0:
                            results_kb = vectorstore.similarity_search(search_query, k=5)
                    except Exception:
                        try:
                            results_kb = vectorstore.similarity_search(search_query, k=5, filter={"subject": subject})
                        except Exception:
                            results_kb = vectorstore.similarity_search(search_query, k=5)
                    results_pdf = temp_vectorstore.similarity_search(search_query, k=5)
                    for chunk in results_kb:
                        chunk.metadata["source_type"] = "Knowledge Base"
                    for chunk in results_pdf:
                        chunk.metadata["source_type"] = "Uploaded PDF"
                    chunks_retrieved = results_kb + results_pdf

            # --- Rerank + Generate + Evaluate (same for all modes) ---
            reranked = rerank_chunks(chunks_retrieved, doubt_type)
            top_chunks = reranked[:5]
            st.success(f"Retrieved and reranked {len(top_chunks)} relevant passages.")

            with st.spinner("Generating answer using Chain-of-Thought pipeline..."):
                prompt = get_prompt(doubt_type, doubt, top_chunks)
                answer = generate_answer(prompt)

            with st.spinner("Evaluating answer quality..."):
                scores = evaluate_answer(doubt, answer)
                avg = (scores["correctness"] + scores["clarity"] + scores["relevance"]) / 3

            if avg < 6:
                st.warning(f"Answer quality score was {avg:.1f}/10. Regenerating...")
                with st.spinner("Regenerating..."):
                    answer = generate_answer(prompt)
                    scores = evaluate_answer(doubt, answer)
                    avg = (scores["correctness"] + scores["clarity"] + scores["relevance"]) / 3

            st.divider()
            st.subheader("Answer")
            st.markdown(answer)

            st.divider()
            st.subheader("Answer Quality")
            col1, col2, col3 = st.columns(3)
            col1.metric("Correctness", f"{scores['correctness']}/10")
            col2.metric("Clarity", f"{scores['clarity']}/10")
            col3.metric("Relevance", f"{scores['relevance']}/10")
            st.caption(f"Evaluator feedback: {scores['feedback']}")

            st.divider()
            st.subheader("Sources Used")

            if mode == "Upload My Own PDF":
                st.info(f"Answer generated from your uploaded file: {uploaded_file.name}")
            elif mode == "Use Both (Knowledge Base + Uploaded PDF)":
                st.info(f"Answer generated from Knowledge Base + {uploaded_file.name}")

            for i, chunk in enumerate(top_chunks):
                source_type_label = ""
                if mode == "Use Both (Knowledge Base + Uploaded PDF)":
                    source_type_label = f"Source Type: {chunk.metadata.get('source_type', '?')} | "
                source_file = Path(chunk.metadata.get("source", "Unknown")).name
                st.caption(
                    f"[{i+1}] {source_type_label}"
                    f"Subject: {chunk.metadata.get('subject', '?')} | "
                    f"Topic: {chunk.metadata.get('topic', '?')} | "
                    f"Source: {source_file} | "
                    f"Page: {chunk.metadata.get('page', '?')} | "
                    f"Rerank Score: {chunk.metadata.get('rerank_score', 0):.2f}"
                )

        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")
