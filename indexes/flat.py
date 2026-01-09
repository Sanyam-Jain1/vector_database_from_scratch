import numpy as np

class FlatIndex:
    def __init__(self):
        self.vectors = []
        self.ids = []
        
    def add(self, vector, idx):
        self.vectors.append(vector)
        self.ids.append(idx)
        
    def search(self, query, k=10):
        vec = []
        for v, idx in zip(self.vectors, self.ids):
            vec.append((np.dot(v, query), idx))
        vec.sort(reverse=True)
        ans = []
        for score, idx in vec[:k]:
            ans.append(idx)
        return ans
        