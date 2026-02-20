import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
import chromadb
import os

chat_bot = ollama.Client(host="http://localhost:11434")
remote_client = ollama.Client(host="http://localhost:11434")

client = chromadb.PersistentClient()
collection = client.get_or_create_collection(name="simple_knowledge")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separators=['\n']
)

counter = 0
if os.path.exists("counter.txt"):
    with open("counter.txt", "r") as f:
        counter = int(f.read())

if collection.count() == 0:
    print("Building database...")
    with open("articles.jsonl", "r", encoding="utf-8") as f:
        for article_index, line in enumerate(f):
            if article_index < counter:
                print(f"Skipped line {article_index}")
                continue
            article = json.loads(line)
            chunks = [c.strip() for c in splitter.split_text(article["content"]) if c.strip()]
            for chunk_index, chunk in enumerate(chunks):
                response = remote_client.embed(
                    model="nomic-embed-text",
                    input=f"search_document: {chunk}"
                )
                collection.upsert(
                    ids=[f"article_{article_index}_chunk_{chunk_index}"],
                    embeddings=[response["embeddings"][0]],
                    documents=[chunk],
                    metadatas=[{"title": article["title"], "article_id": article_index, "chunk_id": chunk_index}]
                )
            counter += 1
            with open("counter.txt", "w") as f:
                f.write(str(counter))
    print("Database built successfully!")
else:
    print(f"Database already exists with {collection.count()} chunks. Skipping embedding.")

template = """
You are a helpful assistant.
Answer ONLY from the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
"""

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
        n_results=1
    )

    if not results["documents"] or not results["documents"][0]:
        print("No relevant context found")
        continue

    context = "\n".join(results["documents"][0])
    final_prompt = template.format(context=context, question=query)
    print("\nPROMPT SENT TO MODEL:\n", final_prompt)

    response = chat_bot.generate(
        model="qwen2.5:3b",
        prompt=final_prompt,
        options={"temperature": 0.1}
    )
    print("\nAnswer:", response["response"])