import chromadb
from pathlib import Path # Note: In standard python, it's usually `from pathlib import Path`

client = chromadb.PersistentClient(path="storage/chroma")
collection = client.get_collection("enterprise_kb")
print("Total records:", collection.count())

result = collection.get(
    limit=3,
    include=["documents", "metadatas", "embeddings"],
)

for i, doc_id in enumerate(result["ids"]):
    print("=" * 80)
    print("ID:", doc_id)
    print("\nMETADATA:")
    print(result["metadatas"][i])
    print("\nCHUNK TEXT:")
    print(result["documents"][i][:1000])
    embedding = result["embeddings"][i]
    print("\nEMBEDDING VECTOR:")
    print("Dimension:", len(embedding))
    print("First 10 values:", embedding[:10])