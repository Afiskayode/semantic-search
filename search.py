import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


documents = [
    "Mars is the fourth planet from the Sun and the second-smallest planet in the Solar System.",
    "Baking chocolate chip cookies requires flour, butter, sugar, chocolate chips, and baking soda.",
    "The James Webb Space Telescope is a space telescope designed primarily to conduct infrared astronomy.",
    "Artificial intelligence involves training machines to learn patterns and make decisions.",
    "A good recipe for chocolate chip cookies is to mix wet ingredients first, then add dry ones, and bake at 350F."
]


model = SentenceTransformer("all-MiniLM-L6-v2")


doc_embeddings = model.encode(documents, convert_to_numpy=True)
dimension = doc_embeddings.shape[1]


index = faiss.IndexFlatIP(dimension)
faiss.normalize_L2(doc_embeddings)
index.add(doc_embeddings)


query = "Tell me how to bake a dessert with chocolate chips."
k = 2


query_embedding = model.encode([query], convert_to_numpy=True)
faiss.normalize_L2(query_embedding)


distances, indices = index.search(query_embedding, k)

print(f"Query: {query}\n")
print(f"Top {k} Results:")
for i in range(k):
    idx = indices[0][i]
    score = distances[0][i]
    print(f"Result {i+1} (Score: {score:.4f})")
    print(f"Document: {documents[idx]}\n")
