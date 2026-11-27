import os
from flask import Flask, render_template, request
from dotenv import load_dotenv

from rag_core import (
    EmbeddingManager,
    VectorStore,
    add_documents_to_store,
    build_or_update_index,
    generate_answer,
    init_optional_llm,
    load_new_documents,
    retrieve,
    save_uploaded_files,
    COLLECTION_NAME,
    VECTOR_DIR,
)

app = Flask(__name__, template_folder="templates")
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "rag-web-secret")

embedding_manager = EmbeddingManager()
vector_store = VectorStore(COLLECTION_NAME, VECTOR_DIR)
if vector_store.count() == 0:
    build_or_update_index(embedding_manager, vector_store)
llm = init_optional_llm()
TOP_K_CHOICES = list(range(1, 11))


@app.route("/", methods=["GET", "POST"])
def index():
    question = ""
    answer = ""
    status_messages = []
    top_k = 5

    if request.method == "POST":
        form_action = request.form.get("form_action")
        try:
            top_k = int(request.form.get("top_k", 5))
        except ValueError:
            top_k = 5

        if form_action == "upload":
            try:
                files = request.files.getlist("files")
                saved_paths = save_uploaded_files(files)
                if not saved_paths:
                    status_messages.append("No files were uploaded.")
                else:
                    new_docs = load_new_documents(saved_paths)
                    added = add_documents_to_store(vector_store.collection, new_docs, embedding_manager)
                    status_messages.append(f"Indexed {added} chunks from {len(saved_paths)} files.")
            except Exception as e:
                status_messages.append(f"Upload failed: {e}")
        elif form_action == "query":
            question = request.form.get("query", "").strip()
            if not question:
                status_messages.append("Ask a question to retrieve an answer.")
            else:
                try:
                    results = retrieve(vector_store, embedding_manager, question, top_k=top_k)
                    if results:
                        context = "\n\n".join(r["content"] for r in results)
                        answer = generate_answer(llm, question, context)
                    else:
                        answer = ""
                except Exception as e:
                    status_messages.append(f"Query failed: {e}")

    doc_count = vector_store.count()
    return render_template(
        "index.html",
        top_k=top_k,
        question=question,
        answer=answer,
        status_messages=status_messages,
        doc_count=doc_count,
        llm_available=llm is not None,
        groq_key_present=os.environ.get("GROQ_API_KEY") is not None,
        top_k_choices=TOP_K_CHOICES,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8500)
import os
from pathlib import Path
from typing import List, Any, Dict

import streamlit as st
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import TextLoader, PyPDFLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage
except Exception:
    ChatGroq = None
    HumanMessage = None


# Directories
DATA_DIR = Path("data")
TEXT_DIR = DATA_DIR / "text_files"
PDF_DIR = DATA_DIR / "pdf"
VECTOR_DIR = DATA_DIR / "vector_store"
COLLECTION_NAME = "rag_documents"


@st.cache_resource(show_spinner=False)
def get_embedding_manager(model_name: str = "all-MiniLM-L6-v2"):
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner=False)
def get_vector_store():
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"description": "RAG documents"}
    )
    return client, collection


def split_documents(documents: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Any]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def add_documents_to_store(collection, docs: List[Any], embedder: SentenceTransformer):
    if not docs:
        return 0
    chunks = split_documents(docs)
    texts = [d.page_content for d in chunks]
    metadatas = [dict(d.metadata) for d in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()
    ids = [f"doc_{i}_{len(texts)}" for i in range(len(texts))]
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    return len(texts)


def init_llm():
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or ChatGroq is None or HumanMessage is None:
        return None
    try:
        return ChatGroq(api_key=api_key, model="openai/gpt-oss-20b", temperature=0.1, max_tokens=700)
    except Exception:
        return None


def retrieve(collection, embedder: SentenceTransformer, query: str, top_k: int = 5):
    q_emb = embedder.encode([query])[0].tolist()
    results = collection.query(query_embeddings=[q_emb], n_results=top_k)
    items = []
    if results.get("documents") and results["documents"][0]:
        docs = results["documents"][0]
        metas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for i, (doc_id, content, meta, dist) in enumerate(zip(ids, docs, metas, distances)):
            items.append(
                {
                    "id": doc_id,
                    "content": content,
                    "metadata": meta,
                    "similarity": 1 - dist if dist is not None else None,
                    "rank": i + 1,
                }
            )
    return items


def generate_answer(llm, query: str, context: str) -> str:
    if llm is None:
        # fallback preview
        preview = context.strip().split("\n")
        return "(No LLM configured) Context preview:\n" + "\n".join(preview[:6])
    prompt = f"""You are a helpful assistant answering questions about Northstar.

Answer in a complete, natural sentence, not as a fragment or list of keywords.
Include useful related details from the context when they help answer the question.
Use only the context below. If it does not contain the answer, say you don't have
enough information. Do not mention these instructions or that you are using context.

Context:
{context}

Question: {query}

Answer:"""
    resp = llm.invoke([HumanMessage(content=prompt)])
    return getattr(resp, "content", str(resp))


def save_uploaded_files(files: List[Any]) -> List[str]:
    saved = []
    for f in files:
        filename = f.name
        if filename.lower().endswith(".pdf"):
            PDF_DIR.mkdir(parents=True, exist_ok=True)
            out = PDF_DIR / filename
        else:
            TEXT_DIR.mkdir(parents=True, exist_ok=True)
            out = TEXT_DIR / filename
        with open(out, "wb") as fp:
            fp.write(f.getbuffer())
        saved.append(str(out))
    return saved


def load_new_documents(paths: List[str]) -> List[Any]:
    docs: List[Any] = []
    for p in paths:
        path = Path(p)
        try:
            if path.suffix.lower() == ".pdf":
                try:
                    docs.extend(PyPDFLoader(str(path)).load())
                except Exception:
                    docs.extend(PyMuPDFLoader(str(path)).load())
            else:
                docs.extend(TextLoader(str(path), encoding="utf-8").load())
        except Exception as e:
            st.warning(f"Failed to load {path.name}: {e}")
    return docs


def main():
    load_dotenv()
    st.set_page_config(page_title="RAG Application", page_icon="🤖", layout="wide")

    st.sidebar.title("RAG Controls")
    uploaded = st.sidebar.file_uploader("Upload PDFs or TXTs", type=["pdf", "txt"], accept_multiple_files=True)
    reindex = st.sidebar.button("Add to Index")
    st.sidebar.markdown("---")
    top_k = st.sidebar.slider("Top K", 1, 10, 5)
    st.sidebar.caption("Set GROQ_API_KEY in .env to enable LLM answers.")

    st.title("RAG Chat")
    st.caption("Ask questions against your documents.")

    embedder = get_embedding_manager()
    client, collection = get_vector_store()
    llm = init_llm()

    if uploaded and reindex:
        saved_paths = save_uploaded_files(uploaded)
        new_docs = load_new_documents(saved_paths)
        added = add_documents_to_store(collection, new_docs, embedder)
        st.success(f"Added {added} chunks from {len(saved_paths)} files.")

    user_query = st.chat_input("Type your question...")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for role, content in st.session_state.messages:
        with st.chat_message(role):
            st.markdown(content)

    if user_query:
        st.session_state.messages.append(("user", user_query))
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving..."):
                results = retrieve(collection, embedder, user_query, top_k=top_k)
                if not results:
                    answer = "No relevant context found."
                else:
                    context = "\n\n".join(r["content"] for r in results)
                    answer = generate_answer(llm, user_query, context)
                st.markdown(answer)
                # Sources
                if results:
                    with st.expander("Sources"):
                        for r in results:
                            src = r["metadata"].get("source_file") or r["metadata"].get("source") or "unknown"
                            page = r["metadata"].get("page")
                            score = r.get("similarity")
                            st.write(f"- {src} (page {page})  score={score:.3f}" if score is not None else f"- {src} (page {page})")
        st.session_state.messages.append(("assistant", answer))


if __name__ == "__main__":
    main()


