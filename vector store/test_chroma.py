import chromadb

# Create a persistent client with modern API
client = chromadb.PersistentClient(path="./test_chroma_db")

# Create collection with metadata
collection = client.create_collection(
    name="test_collection",
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    documents=["This is a test document"],
    ids=["1"]
)

print("Collection created successfully!")
print(collection.get())

# Clean up for next run
client.reset()