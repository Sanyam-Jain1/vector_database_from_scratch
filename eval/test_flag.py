import numpy as np
from indexes.flat import FlatIndex
from core.vector import normalize


index = FlatIndex()

# 5D vectors with structure
vectors = {
    1: np.array([1, 0, 0, 0, 0]),
    2: np.array([0, 1, 0, 0, 0]),
    3: np.array([1, 1, 0, 0, 0]),
    4: np.array([1, 1, 1, 0, 0]),
    5: np.array([0, 0, 1, 1, 1]),
}

# add normalized vectors
for idx, v in vectors.items():
    index.add(normalize(v), idx)

# query leaning toward first two dimensions
query = normalize(np.array([1, 1, 0.2, 0, 0]))

result = index.search(query, k=5)
print("Ranking:", result)

# print actual similarities
print("\nDetailed scores:")
for i in result:
    print(i, np.dot(normalize(vectors[i]), query))
