import cv2
import os
from os import listdir
from numpy import asarray, savez_compressed

def extract_face(filename, required_size=(160,160)):
    
    face_cascade = cv2.CascadeClassifier(
        "C:/Users/LENOVO/Desktop/projet-final/haarcascade_frontalface_default.xml"
    )

    
    img = cv2.imread(filename)
    if img is None:
        print(" Impossible de lire :", filename)
        return None

    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)

    print(f"{filename} → {len(faces)} visage(s) détecté(s)")

    
    if len(faces) == 0:
        return None

    
    x, y, w, h = faces[0]
    face = img[y:y+h, x:x+w]

    
    face = cv2.resize(face, required_size)
    return face


def load_faces(directory):
    faces = []
    for filename in listdir(directory):
        path = os.path.join(directory, filename)
        face = extract_face(path)
        if face is not None:
            faces.append(face)
    return faces

def load_dataset(directory):
    X, y = [], []
    for subdir in listdir(directory):
        path = os.path.join(directory, subdir)
        if not os.path.isdir(path):
            continue
        faces = load_faces(path)
        labels = [subdir for _ in range(len(faces))]
        X.extend(faces)
        y.extend(labels)
    return asarray(X), asarray(y)


print("Chargement du dataset depuis data_raw...")


X, y = load_dataset("C:/Users/LENOVO/Desktop/projet-final/data_raw")

print("Dataset généré :", X.shape, y.shape)


savez_compressed("C:/Users/LENOVO/Desktop/projet-final/faces-dataset.npz", X, y)
print("Dataset sauvegardé dans faces-dataset.npz")
