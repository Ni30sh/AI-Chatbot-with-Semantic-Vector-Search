import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)
load_dotenv()

try:
    from langchain_core.messages import HumanMessage
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None  # type: ignore[assignment]
    HumanMessage = None  # type: ignore[assignment]

DATA_DIR = Path("data")
TEXT_DIR = DATA_DIR / "text_files"
PDF_DIR = DATA_DIR / "pdf"
VECTOR_DIR = DATA_DIR / "vector_store"
COLLECTION_NAME = "rag_documents"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)

    def encode(self, texts: List[str]):
        return self.model.encode(texts, show_progress_bar=True)


class VectorStore:
    def __init__(self, collection_name: str = COLLECTION_NAME, persist_directory: Path = VECTOR_DIR):
        ensure_directory(persist_directory)
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"description": "RAG documents"}
        )

    def add(self, ids: List[str], documents: List[str], metadatas: List[Dict], embeddings: List[List[float]]):
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def query(self, query_embedding: List[float], top_k: int = 5):
        return self.collection.query(query_embeddings=[query_embedding], n_results=top_k)

    def count(self) -> int:
        return self.collection.count()


def split_documents(documents: List[Any], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[Any]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def find_documents() -> List[Any]:
    docs: List[Any] = []
    if TEXT_DIR.exists():
        loader = DirectoryLoader(
            str(TEXT_DIR),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
        )
        docs.extend(loader.load())

    if PDF_DIR.exists():
        for pdf_path in PDF_DIR.rglob("*.pdf"):
            try:
                loader = PyPDFLoader(str(pdf_path))
                docs.extend(loader.load())
            except ImportError:
                try:
                    loader = PyMuPDFLoader(str(pdf_path))
                    docs.extend(loader.load())
                except Exception as e:
                    logger.warning("Failed to load %s: %s", pdf_path, e)
            except Exception:
                try:
                    loader = PyMuPDFLoader(str(pdf_path))
                    docs.extend(loader.load())
                except Exception as e:
                    logger.warning("Failed to load %s: %s", pdf_path, e)
    return docs


def build_or_update_index(embedding_manager: EmbeddingManager, vector_store: VectorStore):
    if not DATA_DIR.exists():
        ensure_directory(DATA_DIR)
    raw_docs = find_documents()
    if not raw_docs:
        logger.info("No documents found in data/. Add PDFs to data/pdf or TXT to data/text_files.")
        return

    chunks = split_documents(raw_docs)
    texts = [d.page_content for d in chunks]
    metadatas = [dict(d.metadata) for d in chunks]
    embeddings = embedding_manager.encode(texts)
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    existing_ids = vector_store.collection.get(include=[]).get("ids", [])
    if existing_ids:
        vector_store.collection.delete(ids=existing_ids)
    ids = [f"doc_{i}" for i in range(len(texts))]
    vector_store.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    logger.info("Indexed %s chunks. Store count: %s", len(chunks), vector_store.count())


def save_uploaded_files(files: Sequence[Any]) -> List[str]:
    saved: List[str] = []
    for uploaded in files:
        filename = getattr(uploaded, "filename", None) or getattr(uploaded, "name", None)
        if not filename:
            continue
        filename = Path(filename).name
        suffix = Path(filename).suffix.lower()
        target_dir = PDF_DIR if suffix == ".pdf" else TEXT_DIR
        ensure_directory(target_dir)
        target_path = target_dir / filename
        try:
            data = uploaded.read()
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to read %s: %s", filename, exc)
            continue
        with open(target_path, "wb") as out:
            out.write(data)
        saved.append(str(target_path))
    return saved


def load_new_documents(paths: Sequence[str]) -> List[Any]:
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
        except Exception as exc:
            logger.warning("Failed to load %s: %s", path.name, exc)
    return docs


def add_documents_to_store(collection, docs: List[Any], embedder: EmbeddingManager) -> int:
    if not docs:
        return 0
    chunks = split_documents(docs)
    texts = [d.page_content for d in chunks]
    metadatas = [dict(d.metadata) for d in chunks]
    embeddings = embedder.encode(texts)
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    ids = [f"doc_{i}_{len(texts)}" for i in range(len(texts))]
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    return len(texts)



def init_optional_llm():
    """Initialize Groq LLM using the project's .env file."""
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path)

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        print("ERROR: GROQ_API_KEY not found.")
        return None

    if ChatGroq is None or HumanMessage is None:
        print("ERROR: langchain-groq is not installed.")
        return None

    try:
        llm = ChatGroq(
            api_key=api_key,
            model="openai/gpt-oss-20b",
            temperature=0.1,
            max_tokens=600
        )

        print("Groq LLM initialized successfully.")
        return llm

    except Exception as e:
        print(f"Groq initialization failed: {type(e).__name__}: {e}")
        return None


def retrieve(vector_store: VectorStore, embedder: EmbeddingManager, query: str, top_k: int = 5) -> List[Dict]:
    q_emb = embedder.encode([query])[0]
    if hasattr(q_emb, "tolist"):
        q_emb = q_emb.tolist()
    results = vector_store.query(q_emb, top_k=top_k)
    items: List[Dict] = []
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
        return (
            "LLM is unavailable. Please check GROQ_API_KEY "
            "and Groq configuration."
        )

    prompt = f"""You are a helpful assistant answering questions about Northstar.

Answer in a complete, natural sentence, not as a fragment or list of keywords.
Include useful related details from the context when they help answer the question.
Use only the context below. If it does not contain the answer, say you don't have
enough information. Do not mention these instructions or that you are using context.

Context:
{context}

Question:
{query}

Answer:"""
    try:
        response = llm.invoke(
            [HumanMessage(content=prompt)]
        )

        return response.content

    except Exception as e:
        print(f"Groq generation error: {type(e).__name__}: {e}")
        return "Unable to generate an answer. Please check the Groq API configuration."
