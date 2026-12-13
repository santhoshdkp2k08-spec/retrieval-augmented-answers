import io
import re
import numpy as np
from typing import List, Dict

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

class RAGEngine:
    """Simple local RAG pipeline: chunk -> embed -> retrieve -> answer with citations."""
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise RuntimeError("Install dependencies with: pip install -r requirements.txt")
        self.model = SentenceTransformer(model_name)
        self.chunks: List[Dict] = []
        self.embeddings = None

    def chunk_text(self, text: str, source: str, chunk_size=900, overlap=150):
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []
        output, start, chunk_id = [], 0, 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Prefer ending at a sentence boundary without making tiny chunks.
            if end < len(text):
                boundary = text.rfind(". ", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary + 1
            piece = text[start:end].strip()
            if piece:
                output.append({
                    "source": source,
                    "chunk_id": chunk_id,
                    "text": piece
                })
                chunk_id += 1
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
        return output

    def add_chunks(self, chunks):
        if not chunks:
            return
        self.chunks.extend(chunks)
        new_embeddings = self.model.encode(
            [c["text"] for c in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        self.embeddings = np.asarray(new_embeddings, dtype=np.float32)

    def retrieve(self, question: str, top_k=4, min_score=0.22):
        if not self.chunks or self.embeddings is None:
            return []
        q = self.model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in indices:
            score = float(scores[idx])
            if score >= min_score:
                item = dict(self.chunks[int(idx)])
                item["score"] = score
                results.append(item)
        return results

    def answer(self, question: str, use_ollama=False, ollama_model="llama3.2"):
        passages = self.retrieve(question)
        if not passages:
            return {
                "answer": "Not found in the documents. The uploaded documents do not contain a sufficiently relevant passage to answer this question.",
                "passages": []
            }

        if use_ollama:
            try:
                import requests
                context = "\n\n".join(
                    f"[{i}] Source: {p['source']}\n{p['text']}"
                    for i, p in enumerate(passages, 1)
                )
                prompt = (
                    "Answer the question using ONLY the context below. "
                    "Cite claims with bracket citations such as [1]. "
                    "If the context does not answer the question, say "
                    "'Not found in the documents.' Do not invent facts.\n\n"
                    f"CONTEXT:\n{context}\n\nQUESTION: {question}"
                )
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": ollama_model, "prompt": prompt, "stream": False},
                    timeout=120
                )
                response.raise_for_status()
                answer = response.json().get("response", "").strip()
                if not answer:
                    raise ValueError("Ollama returned an empty answer.")
            except Exception as exc:
                answer = (
                    "The optional Ollama answer could not be generated. "
                    "Here are the most relevant passages instead. "
                    f"(Details: {exc})"
                )
        else:
            answer = (
                "The following passages are the most relevant evidence found in your documents. "
                "Use the source citations below to verify the answer:\n\n"
                + "\n\n".join(
                    f"[{i}] {p['text']}" for i, p in enumerate(passages, 1)
                )
            )
        return {"answer": answer, "passages": passages}


def read_document(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".txt") or name.endswith(".md"):
        return data.decode("utf-8", errors="replace")
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError("Unsupported file type.")
