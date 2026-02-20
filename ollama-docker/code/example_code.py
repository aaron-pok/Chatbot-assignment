import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
import chromadb
import os

chat_bot = ollama.Client(host="http://localhost:11434")

client = chromadb.PersistentClient()
collection = client.get_or_create_collection(name="simple_knowledge")
remote_client = ollama.Client(host="http://localhost:11434")

counter = 0
if os.path.exists("counter.txt"):
    with open("counter.txt", "r") as f:
        counter = int(f.read())

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separators=['\n']
)

with open("articles.jsonl", "r", encoding="utf-8") as f:
    for article_index,line in enumerate(f):
        if article_index <= counter:
            print(f"Skipped line {article_index, counter}")
            continue
        article = json.loads(line)
        content = article["content"]
        title = article["title"]


        chunks = [c.strip() for c in splitter.split_text(content) if c.strip()]

        for chunk_index, chunk in enumerate(chunks):
            response = remote_client.embed(
                model="nomic-embed-text",
                input=f"search_document: {chunk}"
            )

            collection.add(
                ids=[f"article_{article_index}_chunk_{chunk_index}"],
                embeddings=[response["embeddings"][0]],
                documents=[chunk],
                metadatas=[{
                    "title": title,
                    "article_id": article_index,
                    "chunk_id": chunk_index
                }]
            )
        counter += 1
print("Database built successfully!")



template = """
You are a helpful assistant.
Answer ONLY from the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
"""

with open("counter.txt", "w") as f:
    json.dump(counter, f)

while True:
    query = input("\nAsk a question (type 'exit' to quit): ")
    if query.lower() == "exit":
        break

    query_embed = remote_client.embed(
        model="nomic-embed-text",
        input=f"query: {query}"
    )["embeddings"][0]

    results = collection.query(
        query_embeddings=[query_embed],
        n_results=2
    )

    # print("DEBUG results:", results)

    if not results["documents"] or not results["documents"][0]:
        print("⚠ No relevant context found")
        continue

    context = "\n".join(results["documents"][0])

    final_prompt = template.format(context=context, question=query)
    print("\nPROMPT SENT TO MODEL:\n", final_prompt)

    response = chat_bot.generate(
        model="llama3:8b-instruct-q5_K_M",
        prompt=final_prompt,
        options={"temperature": 0.1}
    )

    print("\n:", response["response"])


