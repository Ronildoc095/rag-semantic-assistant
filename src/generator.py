from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_answer(query, context):
    prompt = f"""
Você é um assistente técnico.

Responda com base no contexto abaixo.
Se não souber, diga que não sabe.

Pergunta:
{query}

Contexto:
{context}

Resposta:
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content