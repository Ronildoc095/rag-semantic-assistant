from src.rag_pipeline import RAG

if __name__ == "__main__":
    rag = RAG()

    while True:
        query = input("Pergunta: ")

        result = rag.run(query)

        print("\nResposta:")
        print(result["answer"])

        print("\nDocumentos usados:")
        for doc in result["docs"]:
            print("-", doc)