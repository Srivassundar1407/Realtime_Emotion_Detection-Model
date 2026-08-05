import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load Model
model = load_model(r"C:\Users\sriva\Deep_learning_project\model\emotion_mobilenet.keras")

# Class mapping (adjust based on your printed class_indices)
labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Face detector
face_classifier = cv2.CascadeClassifier("C:/Users/sriva/Deep_learning_project/haarcascade_frontalface_default.xml")

model = load_model("C:/Users/sriva/Deep_learning_project/model/emotion_mobilenet.keras")


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Crop + Resize to MobileNet size
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (224, 224))
        face = face.astype("float32") / 255
        face = np.expand_dims(face, axis=0)

        preds = model.predict(face, verbose=0)
        label = labels[np.argmax(preds)]

        # Draw box + label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
