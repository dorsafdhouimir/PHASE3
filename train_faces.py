import numpy as np
import cv2
from mtcnn import MTCNN
from keras_facenet import FaceNet
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
import joblib



data = np.load("C:/Users/LENOVO/Desktop/projet-final/faces-dataset.npz")
print("Clés dans le fichier :", data.files)

X, y = data["arr_0"], data["arr_1"]
X_train, y_train = X[::2], y[::2]
X_test, y_test = X[1::2], y[1::2]

print("Train:", X_train.shape, y_train.shape)
print("Test:", X_test.shape, y_test.shape)

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0


datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8,1.2],
    horizontal_flip=True
)

augmented_images = []
augmented_labels = []

for i, img in enumerate(X_train):
    img = img.reshape((1, *img.shape))
    label = y_train[i]
    it = datagen.flow(img, batch_size=1)
    for _ in range(5):
        batch = next(it)
        augmented_images.append(batch[0])
        augmented_labels.append(label)

X_train_aug = np.vstack([X_train, np.array(augmented_images)])
y_train_aug = np.hstack([y_train, np.array(augmented_labels)])
print("Train après augmentation:", X_train_aug.shape, y_train_aug.shape)


embedder = FaceNet()
def get_embedding_facenet(model, face_pixels):
    face_pixels = face_pixels.astype('float32') / 255.0
    face_pixels = face_pixels.reshape(1,160,160,3)
    embedding = model.embeddings(face_pixels)
    return embedding[0]

embeddings_train = embedder.embeddings(X_train_aug)
embeddings_test = embedder.embeddings(X_test)


np.savez_compressed("faces_embeddings_train.npz",
                    embeddings=embeddings_train,
                    labels=y_train_aug)
np.savez_compressed("faces_embeddings_test.npz",
                    embeddings=embeddings_test,
                    labels=y_test)
print("Embeddings train et test sauvegardés !")


base_model = VGG16(weights='imagenet', include_top=False, input_shape=(160,160,3))
model_vgg = Model(inputs=base_model.input, outputs=base_model.output)
def get_embedding_vgg(model, face_pixels):
    face_pixels = np.expand_dims(face_pixels, axis=0)
    face_pixels = preprocess_input(face_pixels)
    embedding = model.predict(face_pixels)
    return embedding.flatten()



encoder = LabelEncoder()
y_train_enc = encoder.fit_transform(y_train_aug)
y_test_enc = encoder.transform(y_test)

model = SVC(kernel='linear', probability=True)
model.fit(embeddings_train, y_train_enc)

score = model.score(embeddings_test, y_test_enc)
print("Accuracy sur test set:", score)

joblib.dump(model, "face_recognition_svm.pkl")
joblib.dump(encoder, "label_encoder.pkl")
print("Modèle et encodeur sauvegardés !")



detector = MTCNN()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect_faces(frame)

    for face in faces:
        x, y, w, h = face['box']
        if w < 20 or h < 20:
            continue

        face_img = frame[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (160,160))
        face_img = face_img.astype('float32') / 255.0
        face_img = face_img.reshape(1,160,160,3)

        embedding = embedder.embeddings(face_img)
        prob = model.predict_proba(embedding)[0]

        if max(prob) < 0.6:
            name = "Inconnu"
        else:
            pred = model.predict(embedding)
            name = encoder.inverse_transform(pred)[0]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow('Reconnaissance faciale', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
