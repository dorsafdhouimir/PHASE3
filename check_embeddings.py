import numpy as np

data = np.load("faces_embeddings.npz", allow_pickle=True)

print("Clés dans le fichier :", data.files)

print("Shape des embeddings :", data['embeddings'].shape)
print("Shape des labels :", data['labels'].shape)
