import numpy as np
from indexes.flat import FlatIndex
from core.vector import normalize



np.random.seed(42)

dim = 128
num_vectors = 200

index = FlatIndex()
raw_vectors = []

# add random vectors
for i in range(num_vectors):
    v = normalize(np.random.randn(dim))
    raw_vectors.append(v)
    index.add(v, i)

# random query
query = normalize(np.random.randn(dim))

# brute force truth
true_scores = [(np.dot(query, v), i) for i, v in enumerate(raw_vectors)]
true_scores.sort(reverse=True)
true_top10 = [i for _, i in true_scores[:10]]

# index result
index_top10 = index.search(query, k=10)

print("True top-10 :", true_top10)
print("Index top-10:", index_top10)
