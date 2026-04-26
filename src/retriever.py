import faiss
import pickle
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

class Retriever:
    def __init__(self, index_path="embeddings"):
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(f"{index_path}/index.faiss")

        with open(f"{index_path}/docs.pkl", "rb") as f:
            self.docs = pickle.load(f)

    def search(self, query, k=5):
        query_vec = self.model.encode([query])
        distances, indices = self.index.search(query_vec, k)

        return [self.docs[i] for i in indices[0]]