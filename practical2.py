import numpy as np

def cosine_similarity(vec1, vec2):
  return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

text1 = "AI is transforming the world"
text2 = "artificial intelligence is changing industries"

emb1 = client.models.embed_content(
      model="text-embedding-004",
      contents=text1
  )

emb2 = client.models.embed_content(
      model="text-embedding-004",
      contents=text2
  )

emb1 = np.array(emb1.embeddings[0].values)
emb2 = np.array(emb2.embeddings[0].values)

similarity = cosine_similarity(emb1, emb2)
print("Similarity:", similarity)