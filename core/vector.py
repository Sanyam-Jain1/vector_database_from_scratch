import numpy as np

def l2_distance(a, b):
    return np.linalg.norm(a - b)

def dot(a, b):
    return np.dot(a, b)

def normalize(a):
    norm = np.linalg.norm(a)
    if norm==0: return a
    return a/norm


