from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


REPO_ROOT = Path(__file__).resolve().parents[2]
LABS_DIR = REPO_ROOT / "01_materials" / "labs"
PERSIST_DIR = Path(__file__).resolve().parent / "chroma_db"
STATE_PATH = Path(__file__).resolve().parent / "retrieval_state.pkl"
COLLECTION_NAME = "assignment2_course_labs"


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict


def _iter_lab_files() -> list[Path]:
    return sorted(LABS_DIR.glob("*.ipynb"))


def _signature(paths: list[Path]) -> list[dict]:
    return [
        {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "mtime_ns": path.stat().st_mtime_ns,
            "size": path.stat().st_size,
        }
        for path in paths
    ]


def _chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def _extract_chunks() -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    paths = _iter_lab_files()

    for path in paths:
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        rel_path = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
        for cell_index, cell in enumerate(notebook.get("cells", [])):
            source = "".join(cell.get("source", [])).strip()
            if len(source) < 120:
                continue

            cell_type = cell.get("cell_type", "unknown")
            prefix = "Markdown note:\n" if cell_type == "markdown" else "Code example:\n"
            for i, chunk in enumerate(_chunk_text(prefix + source)):
                chunk_id = f"{path.stem}_c{cell_index}_k{i}"
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=chunk,
                        metadata={
                            "source_file": rel_path,
                            "cell_index": cell_index,
                            "cell_type": cell_type,
                        },
                    )
                )
    return chunks


class CourseSemanticService:
    def __init__(self) -> None:
        PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(PERSIST_DIR))
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.tfidf_matrix = None
        self.semantic_matrix: np.ndarray | None = None
        self.ids: list[str] = []
        self.id_to_pos: dict[str, int] = {}

        self._load_or_build()

    def _load_or_build(self) -> None:
        paths = _iter_lab_files()
        expected_sig = _signature(paths)

        if STATE_PATH.exists():
            try:
                with STATE_PATH.open("rb") as file:
                    state = pickle.load(file)
                if state.get("signature") == expected_sig:
                    self.vectorizer = state["vectorizer"]
                    self.svd = state["svd"]
                    self.tfidf_matrix = state["tfidf_matrix"]
                    self.semantic_matrix = state["semantic_matrix"]
                    self.ids = state["ids"]
                    self.id_to_pos = {doc_id: i for i, doc_id in enumerate(self.ids)}
                    if self.collection.count() == len(self.ids):
                        return
            except Exception:
                pass

        self._rebuild(expected_sig)

    def _rebuild(self, expected_sig: list[dict]) -> None:
        chunks = _extract_chunks()
        if not chunks:
            raise RuntimeError("No lab content was extracted for semantic search.")

        texts = [chunk.text for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

        n_docs, n_features = self.tfidf_matrix.shape
        n_components = min(256, max(32, min(n_docs - 1, n_features - 1)))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.semantic_matrix = normalize(self.svd.fit_transform(self.tfidf_matrix))

        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

        batch_size = 128
        for i in range(0, len(ids), batch_size):
            j = i + batch_size
            self.collection.add(
                ids=ids[i:j],
                documents=texts[i:j],
                metadatas=metadatas[i:j],
                embeddings=self.semantic_matrix[i:j].tolist(),
            )

        self.ids = ids
        self.id_to_pos = {doc_id: i for i, doc_id in enumerate(self.ids)}

        with STATE_PATH.open("wb") as file:
            pickle.dump(
                {
                    "signature": expected_sig,
                    "vectorizer": self.vectorizer,
                    "svd": self.svd,
                    "tfidf_matrix": self.tfidf_matrix,
                    "semantic_matrix": self.semantic_matrix,
                    "ids": self.ids,
                },
                file,
            )

    def ask(self, question: str, k: int = 4) -> str:
        if not self.vectorizer or self.svd is None or self.semantic_matrix is None:
            raise RuntimeError("Semantic service is not initialized.")

        query_tfidf = self.vectorizer.transform([question])
        query_semantic = normalize(self.svd.transform(query_tfidf))

        lexical_scores = cosine_similarity(query_tfidf, self.tfidf_matrix).ravel()
        semantic_scores = cosine_similarity(query_semantic, self.semantic_matrix).ravel()
        hybrid_scores = 0.35 * lexical_scores + 0.65 * semantic_scores

        top_positions = np.argsort(hybrid_scores)[::-1][:k]
        top_ids = [self.ids[pos] for pos in top_positions]

        records = self.collection.get(ids=top_ids, include=["documents", "metadatas"])
        docs = records.get("documents", [])
        metas = records.get("metadatas", [])

        lines = ["From course materials/labs, the most relevant evidence is:"]
        for idx, (doc, meta) in enumerate(zip(docs, metas), start=1):
            short = " ".join(doc.split())[:420]
            lines.append(
                f"{idx}. Source {meta.get('source_file')} (cell {meta.get('cell_index')}): {short}..."
            )

        lines.append("Use this evidence to answer succinctly and practically.")
        return "\n".join(lines)


_SERVICE: CourseSemanticService | None = None


def course_semantic_answer(question: str) -> str:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = CourseSemanticService()
    return _SERVICE.ask(question)

