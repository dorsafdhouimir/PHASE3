import streamlit as st
import numpy as np
import cv2
from PIL import Image
from mtcnn import MTCNN
from keras_facenet import FaceNet
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Face Recognition System", layout="centered")
st.image("Capture d'écran 2025-08-21 140359.png", width=200)  
st.title("Système de Reconnaissance Faciale")
st.write("Téléchargez une image et choisissez le modèle pour reconnaître le visage.")

model_choice = st.selectbox("Choisir le modèle d'embedding :", ["FaceNet", "VGG16"])


uploaded_file = st.file_uploader("Téléchargez une image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    frame = np.array(image)
    st.image(frame, caption="Image téléchargée", use_column_width=True)


    detector = MTCNN()
    embedder_facenet = FaceNet()
    base_model_vgg = VGG16(weights='imagenet', include_top=False, input_shape=(160,160,3))
    embedder_vgg = Model(inputs=base_model_vgg.input, outputs=base_model_vgg.output)

    svm_model = joblib.load("face_recognition_svm.pkl")
    encoder = joblib.load("label_encoder.pkl")


    faces = detector.detect_faces(frame)
    if len(faces) == 0:
        st.warning("Aucun visage détecté.")
    else:
        for i, face in enumerate(faces):
            x, y, w, h = face['box']
            face_img = frame[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (160,160))

            if model_choice == "FaceNet":
                face_pixels = face_img.astype('float32') / 255.0
                face_pixels = face_pixels.reshape(1,160,160,3)
                embedding = embedder_facenet.embeddings(face_pixels)
            else:  # VGG16
                face_pixels = np.expand_dims(face_img, axis=0)
                face_pixels = preprocess_input(face_pixels)
                embedding = embedder_vgg.predict(face_pixels)
                embedding = embedding.flatten().reshape(1, -1)

            prob = svm_model.predict_proba(embedding)[0]
            if max(prob) < 0.6:
                name = "Inconnu"
                confidence = max(prob) * 100
            else:
                pred = svm_model.predict(embedding)
                name = encoder.inverse_transform(pred)[0]
                confidence = max(prob) * 100

            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"{name} ({confidence:.1f}%)", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            st.success(f"Visage reconnu : {name} ({confidence:.2f} % de confiance)")

            
            plt.figure(figsize=(4,2))
            plt.bar(encoder.classes_, prob, color='skyblue')
            plt.title(f"Probabilités pour {name}")
            plt.ylabel("Confidence")
            st.pyplot(plt)

            plt.figure(figsize=(4,4))
            plt.pie(prob, labels=encoder.classes_, autopct='%1.1f%%', startangle=140)
            plt.title(f"Distribution de confiance pour {name}")
            st.pyplot(plt)

        st.image(frame, caption="Résultat final", use_column_width=True)
