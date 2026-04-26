from src.retriever import Retriever
from src.generator import generate_answer

class RAG:
    def __init__(self):
        self.retriever = Retriever()

    def run(self, query):
        docs = self.retriever.search(query)
        context = "\n\n".join(docs)

        answer = generate_answer(query, context)

        return {
            "query": query,
            "docs": docs,
            "answer": answer
        }