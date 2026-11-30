import numpy as np

v = np.array([1.2,1.3,1.4,1.5])
M = np.array([[1.2,1.3,1.4,1.5],
             [1.6,1.7,1.8,1.9]])
v_row = v.reshape(1,4)
print(v.shape, M.shape, v_row.shape)

v_norm = v / np.linalg.norm(v)
M_norm = M / np.linalg.norm(M, axis=1, keepdims=True)

print(v_norm)
print("\n")
print(M_norm)

print(M_norm @ v_norm)

scores = np.array([0.45, 0.99])
top_indices = np.argsort(scores)[::-1]
print(scores[top_indices])
print(M[top_indices])
query = np.array([1.0,2.0,0.0,0.0])
docs = np.array([[2.0,4.0,0.0,0.0],
                 [0.0,0.0,1.0,2.0],
                 [-1.0,-2.0,0.0,0.0]])

def cosine_similarity(query: np.ndarray,vectors: np.ndarray) -> np.ndarray:
    query_norm = query / np.maximum(np.linalg.norm(query),1e-12)
    vectors_norm = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True),1e-12)
    return  vectors_norm @ query_norm
scores = cosine_similarity(query, docs)
top_indices = np.argsort(scores)[::-1]
print(docs[top_indices])


