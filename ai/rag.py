# ai/rag.py

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

knowledge = [
    "Use strong action verbs like developed, designed, implemented",
    "Quantify achievements using numbers like increased revenue by 20%",
    "Keep resume to 1-2 pages maximum",
    "Include relevant technical skills based on job description",
    "Avoid generic statements like hardworking or team player"
]

data_store = [{"text": k} for k in knowledge]

texts = [item["text"] for item in data_store]
embeddings = embed_model.encode(texts, normalize_embeddings=True)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))


def rag_search(query: str, k=3):
    query_embedding = embed_model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(query_embedding), k)

    return [data_store[i]["text"] for i in I[0]]