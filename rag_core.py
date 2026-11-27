import logging
import os
from math import sqrt
from pathlib import Path
from typing import Any, List, Sequence, cast
from uuid import uuid4

from dotenv import load_dotenv
import chromadb
import numpy as np
from chromadb.api.types import Metadata, QueryResult
from langchain_core.documents import Document
from numpy.typing import NDArray
from pydantic import SecretStr
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)
load_dotenv()

try:
    from langchain_core.messages import HumanMessage as _HumanMessage
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None  # type: ignore[assignment]
    HumanMessage = None  # type: ignore[assignment]
else:
    HumanMessage = _HumanMessage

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

    def encode(self, texts: List[str]) -> NDArray[np.float32]:
        model = cast(Any, self.model)
        return cast(
            NDArray[np.float32],
            model.encode(texts, show_progress_bar=True),
        )


class VectorStore:
    def __init__(self, collection_name: str = COLLECTION_NAME, persist_directory: Path = VECTOR_DIR):
        ensure_directory(persist_directory)
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection: chromadb.Collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"description": "RAG documents"}
        )

    def add(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: List[Metadata],
        embeddings: NDArray[np.float32] | List[Sequence[float]],
    ) -> None:
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def query(
        self, query_embedding: NDArray[np.float32], top_k: int = 5
    ) -> QueryResult:
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

    def count(self) -> int:
        return self.collection.count()


def split_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def find_documents() -> List[Document]:
    docs: List[Document] = []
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


def build_or_update_index(
    embedding_manager: EmbeddingManager, vector_store: VectorStore
) -> None:
    if not DATA_DIR.exists():
        ensure_directory(DATA_DIR)
    raw_docs = find_documents()
    if not raw_docs:
        _clear_vector_store(vector_store)
        logger.info("No documents found in data/. Add PDFs to data/pdf or TXT to data/text_files.")
        return

    chunks = split_documents(raw_docs)
    if not chunks:
        _clear_vector_store(vector_store)
        logger.info("No text chunks were produced from documents in data/.")
        return

    texts = [d.page_content for d in chunks]
    metadatas = [cast(Metadata, dict(d.metadata)) for d in chunks]
    embeddings = embedding_manager.encode(texts)
    existing_ids = vector_store.collection.get(include=[]).get("ids", [])
    generation = uuid4().hex
    ids = [f"doc_{generation}_{i}" for i in range(len(texts))]
    try:
        vector_store.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
    except Exception:
        try:
            vector_store.collection.delete(ids=ids)
        except Exception:
            logger.exception("Failed to remove a partially indexed document batch.")
        raise

    if existing_ids:
        vector_store.collection.delete(ids=existing_ids)
    logger.info("Indexed %s chunks. Store count: %s", len(chunks), vector_store.count())


def _clear_vector_store(vector_store: VectorStore) -> None:
    existing_ids = vector_store.collection.get(include=[]).get("ids", [])
    if existing_ids:
        vector_store.collection.delete(ids=existing_ids)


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


def load_new_documents(paths: Sequence[str]) -> List[Document]:
    docs: List[Document] = []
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


def add_documents_to_store(
    collection: chromadb.Collection,
    docs: List[Document],
    embedder: EmbeddingManager,
) -> int:
    if not docs:
        return 0
    chunks = split_documents(docs)
    if not chunks:
        return 0
    texts = [d.page_content for d in chunks]
    metadatas = [cast(Metadata, dict(d.metadata)) for d in chunks]
    embeddings = embedder.encode(texts)
    ids = [f"upload_{uuid4().hex}" for _ in texts]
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
            api_key=SecretStr(api_key),
            model="openai/gpt-oss-20b",
            temperature=0.1,
            max_tokens=600
        )

        print("Groq LLM initialized successfully.")
        return llm

    except Exception as e:
        print(f"Groq initialization failed: {type(e).__name__}: {e}")
        return None


def retrieve(
    vector_store: VectorStore,
    embedder: EmbeddingManager,
    query: str,
    top_k: int = 5,
) -> List[dict[str, Any]]:
    if not query.strip():
        raise ValueError("Query must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    q_emb = embedder.encode([query])[0]
    results = vector_store.query(q_emb, top_k=top_k)
    documents = results["documents"]
    if not documents or not documents[0]:
        return []

    ids = results["ids"][0]
    metadatas = results["metadatas"]
    distances = results["distances"]
    embeddings = results["embeddings"]
    docs = documents[0]
    metas = metadatas[0] if metadatas else []
    dists = distances[0] if distances else []
    doc_embeddings = embeddings[0] if embeddings else []

    items: List[dict[str, Any]] = []
    query_norm = sqrt(sum(float(value) ** 2 for value in q_emb))
    for i, (doc_id, content) in enumerate(zip(ids, docs)):
        meta: Metadata = metas[i] if i < len(metas) else cast(Metadata, {})
        similarity = None
        if i < len(doc_embeddings) and query_norm:
            doc_embedding = doc_embeddings[i]
            dot_product = sum(
                float(query_value) * float(document_value)
                for query_value, document_value in zip(q_emb, doc_embedding)
            )
            document_norm = sqrt(
                sum(float(value) ** 2 for value in doc_embedding)
            )
            if document_norm:
                similarity = dot_product / (query_norm * document_norm)

        items.append(
            {
                "id": doc_id,
                "content": content,
                "metadata": meta,
                "similarity": similarity,
                "rank": i + 1,
                "distance": dists[i] if i < len(dists) else None,
            }
        )
    return items



def generate_answer(llm: Any, query: str, context: str) -> str:
    if llm is None:
        return (
            "LLM is unavailable. Please check GROQ_API_KEY "
            "and Groq configuration."
        )
    if HumanMessage is None:
        return "LLM is unavailable because langchain-core is not installed."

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
