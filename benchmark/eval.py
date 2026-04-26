import mlflow
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from src.rag_pipeline import RAG

mlflow.set_experiment("RAG Benchmark")

model = SentenceTransformer("all-MiniLM-L6-v2")
rag = RAG()

dataset = [
    {"question": "O que é hipertrofia?", "expected": "Aumento do tamanho muscular"},
    {"question": "O que é progressão de carga?", "expected": "Aumento gradual do peso"}
]

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

with mlflow.start_run():
    scores = []
    latencies = []

    for sample in dataset:
        start = time.time()

        result = rag.run(sample["question"])
        answer = result["answer"]

        latency = time.time() - start
        latencies.append(latency)

        emb1 = model.encode(sample["expected"])
        emb2 = model.encode(answer)

        sim = cosine_sim(emb1, emb2)
        scores.append(sim)

        mlflow.log_metric("similarity", sim)
        mlflow.log_metric("latency", latency)

    mlflow.log_metric("avg_similarity", np.mean(scores))
    mlflow.log_metric("avg_latency", np.mean(latencies))

    mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")
    mlflow.log_param("top_k", 5)

    print("Score médio:", np.mean(scores))