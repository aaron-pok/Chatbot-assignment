import json
import chromadb
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import Client

# 1. Setup ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="chunking_demo")
ollama_client = Client(host="http://localhost:11434")

# 2. Load counter for resuming progress
counter = 0
if os.path.exists("counter.txt"):
    with open("counter.txt", "r") as f:
        content = f.read().strip()
        counter = int(content) if content else 0

print(f"Resuming from article {counter}")

# 3. Split text into chunks using LangChain splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0,
    separators=['\n']
)

# 4. Read articles and embed chunks into ChromaDB
with open("articles.jsonl", "r", encoding="utf-8") as f:
    for article_index, line in enumerate(f):
        if article_index < counter:
            print(f"Skipped article {article_index}")
            continue

        article = json.loads(line)
        content = article["content"]
        title = article["title"]

        chunks = [c.strip() for c in splitter.split_text(content) if c.strip()]

        for chunk_index, chunk in enumerate(chunks):
            response = ollama_client.embed(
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
        with open("counter.txt", "w") as f:
            f.write(str(counter))
        print(f"Processed article {article_index}: {title}")

print(f"Database built successfully! Total chunks: {collection.count()}")

# 5. User query: vectorize and retrieve
user_query = "how many people were injured in bus accident?"
query_embed = ollama_client.embed(
    model="nomic-embed-text",
    input=f"query: {user_query}"
)["embeddings"][0]

results = collection.query(query_embeddings=[query_embed], n_results=1)

print("\nMost relevant chunk:")
for doc in results["documents"][0]:
    print(doc)