from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle

MODEL_NAME = "all-MiniLM-L6-v2"

def load_docs(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def chunk_docs(docs, chunk_size=200):
    chunks = []
    for doc in docs:
        for i in range(0, len(doc), chunk_size):
            chunks.append(doc[i:i+chunk_size])
    return chunks

def build_index(docs):
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(docs, convert_to_numpy=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    return index, docs

def save_index(index, docs, path="embeddings"):
    os.makedirs(path, exist_ok=True)

    faiss.write_index(index, f"{path}/index.faiss")

    with open(f"{path}/docs.pkl", "wb") as f:
        pickle.dump(docs, f)

if __name__ == "__main__":
    docs = load_docs("data/docs.txt")
    chunks = chunk_docs(docs)

    index, docs = build_index(chunks)
    save_index(index, docs)

    print("Index criado com sucesso!")