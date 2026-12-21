import os
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

POLICY_DIR = Path("data/policies")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks(policy_dir: Path, chunk_words: int = 40, overlap: int = 10):
    chunks = []
    for path in sorted(policy_dir.glob("*.txt")):
        words = path.read_text(encoding="utf-8").split()
        step = max(1, chunk_words - overlap)
        for i in range(0, len(words), step):
            text = " ".join(words[i : i + chunk_words]).strip()
            if text:
                chunks.append({"source": path.name, "text": text})
    return chunks


class DensePolicyRAG:
    def __init__(self, policy_dir: Path = POLICY_DIR, model_name: str = EMBED_MODEL_NAME):
        self.chunks = load_chunks(policy_dir)
        self.model = SentenceTransformer(model_name)
        texts = [c["text"] for c in self.chunks]
        self.embeddings = (
            self.model.encode(texts, normalize_embeddings=True)
            if texts
            else np.array([])
        )

    def retrieve(self, question: str, k: int = 3):
        if len(self.chunks) == 0:
            return []
        q_emb = self.model.encode([question], normalize_embeddings=True)[0]
        scores = np.dot(self.embeddings, q_emb)
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            {
                "source": self.chunks[i]["source"],
                "score": round(float(scores[i]), 4),
                "text": self.chunks[i]["text"],
            }
            for i in top_idx
        ]

    def answer_with_gemini(self, question: str, k: int = 3):
        hits = self.retrieve(question, k=k)
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return {"mode": "retrieval_only", "sources": hits, "answer": None}

        from google import genai

        client = genai.Client(api_key=api_key)
        context = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
        prompt = (
            "Answer the support question using ONLY the policy context below. "
            "If the context does not contain the answer, say you cannot verify it.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return {"mode": "gemini_grounded", "sources": hits, "answer": resp.text}


if __name__ == "__main__":
    rag = DensePolicyRAG()
    sample = "What is the refund policy for damaged grocery items?"
    print(rag.answer_with_gemini(sample, k=3))