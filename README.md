# RAG Semantic Assistant

Sistema de perguntas e respostas baseado em Retrieval-Augmented Generation (RAG), com busca semântica via embeddings, FAISS e geração de respostas com LLM.

---

## 🧠 O que esse projeto faz?

* Recebe uma pergunta
* Busca documentos relevantes
* Usa esses documentos como contexto
* Gera uma resposta com um modelo de linguagem

---

## ⚙️ Tecnologias

* Python
* Sentence Transformers
* FAISS
* OpenAI API
* MLflow

---

## 🚀 Como rodar

### 1. Clone o repositório

git clone https://github.com/seu-usuario/rag-semantic-assistant.git

cd rag-semantic-assistant

---

### 2. Instale as dependências

pip install -r requirements.txt

---

### 3. Configure sua API key

No arquivo:

src/generator.py

Substitua:

client = OpenAI(api_key="SUA_API_KEY")

---

### 4. Crie os embeddings

python src/ingest.py

---

### 5. Execute o sistema

python main.py

---

## 🔎 Exemplo

Pergunta:
"O que é hipertrofia?"

Resposta:
"Hipertrofia é o aumento do tamanho das fibras musculares."

---

## 📊 Benchmark

Execute:

python benchmark/eval.py

---

## 📈 Dashboard de métricas

Execute:

mlflow ui

Abra no navegador:

http://localhost:5000

---

## 💡 Diferenciais

* Pipeline completo de RAG
* Busca vetorial com FAISS
* Avaliação com similaridade semântica
* Tracking de experimentos com MLflow

---

## 🚀 Próximos passos

* API com FastAPI
* Deploy em cloud
* Re-ranking com modelos mais avançados
* Interface web

---
