import requests
from bs4 import BeautifulSoup
from openai import OpenAI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 🔑 Set your OpenAI API key
#client = OpenAI(add key)

# 📄 Step 1: Download and extract text from RFC
def get_rfc_text(url):
    res = requests.get(url)
    soup = BeautifulSoup(res.text, 'html.parser')
    return soup.get_text()

# 📚 Step 2: Split text into manageable chunks
def chunk_text(text, chunk_size=1000, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+chunk_size])
        start += chunk_size - overlap
    return chunks

# 🤖 Step 3: Embed text using OpenAI
def get_embedding(text):
    response = client.embeddings.create(
        input=[text],
        model="text-embedding-3-small"
    )
    return response.data[0].embedding


# 🔍 Step 4: Find the most similar chunk
def find_best_chunk(query_embed, chunk_embeds):
    sims = cosine_similarity([query_embed], chunk_embeds)[0]
    best_idx = int(np.argmax(sims))
    return best_idx, sims[best_idx]

# 🧠 Step 5: Ask GPT based on context
def ask_chatgpt(question, context):
    prompt = f"Use the following context to answer the question:\n\n{context}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a helpful assistant for understanding RFCs."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


# 🛠️ Run the full test
def main():
    print("Fetching RFC...")
    rfc_text = get_rfc_text("https://www.rfc-editor.org/rfc/rfc7523.html")

    print("Chunking text...")
    chunks = chunk_text(rfc_text)

    print("Generating embeddings (this may take a minute)...")
    chunk_embeddings = [get_embedding(chunk) for chunk in chunks]

    while True:
        question = input("\nAsk something about RFC 7522 (or type 'exit'): ")
        if question.lower() == "exit":
            break

        query_embedding = get_embedding(question)
        idx, score = find_best_chunk(query_embedding, chunk_embeddings)
        context = chunks[idx]

        print(f"\n🔎 Best match (score: {score:.2f}):\n{context[:300]}...\n")
        answer = ask_chatgpt(question, context)
        print(f"\n🧠 Answer: {answer}\n")

if __name__ == "__main__":
    main()
