import numpy as np
from indexes.flat import FlatIndex
from core.vector import normalize
from sentence_transformers import SentenceTransformer
import time

sentences = [
    "Vector databases store embeddings for fast similarity search",
    "Cosine similarity measures the angle between vectors",
    "I love playing football on weekends",
    "Machine learning models generate embeddings",
    "Graph-based ANN methods like HNSW are very fast",
    "Pizza tastes better with extra cheese"
]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(sentences, normalize_embeddings=True)

index = FlatIndex()

for i, emb in enumerate(embeddings):
    index.add(emb, i)
    
query = input("Enter a query: ")

query_emb = model.encode(query, normalize_embeddings=True)
start = time.perf_counter()
index_top3 = index.search(query_emb, k=3)
end = time.perf_counter()
print(f"Time taken: {end - start} seconds")
print("Query:", query)
print("\nTop results:")
for idx in index_top3:
    print("-", sentences[idx])
    print("Score:", np.dot(query_emb, embeddings[idx]))

