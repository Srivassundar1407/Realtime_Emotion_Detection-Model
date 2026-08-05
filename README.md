# Real-Time Emotion Detection using Deep Learning

A real-time facial emotion recognition system that detects human faces from a webcam and classifies them into one of seven emotions using a Convolutional Neural Network (CNN). The application combines OpenCV for face detection and TensorFlow/Keras for emotion classification, enabling fast and accurate real-time predictions.

---

## Features

- Real-time emotion detection using a webcam
- Face detection using Haar Cascade Classifier
- CNN-based emotion classification
- Supports 7 emotion classes:
  - Angry
  - Disgust
  - Fear
  - Happy
  - Neutral
  - Sad
  - Surprise
- Model trained using data augmentation techniques
- Achieved approximately **90% validation accuracy**
- Low-latency inference for real-time performance

---

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Haar Cascade Classifier
- Deep Learning (CNN)

---

## Project Structure

```
Realtime-Emotion-Detection/

├── src/
│   ├── realtime_emotion_detection.py
│   └── train_emotion_model.py
│
├── models/
│   ├── emotion_model.keras
│   └── emotion_mobilenet.keras
│
├── dataset/
│
├── haarcascade_frontalface_default.xml
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/realtime-emotion-detection.git
```

Navigate to the project directory

```bash
cd realtime-emotion-detection
```

Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

This project uses the **FER-2013 Facial Expression Recognition Dataset**.

Due to GitHub file size limitations, the dataset is not included in this repository.

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/msambare/fer2013

After downloading, place the dataset inside the `dataset/` folder.

---

## Running the Project

### Train the model

```bash
python src/train_emotion_model.py
```

### Start real-time emotion detection

```bash
python src/realtime_emotion_detection.py
```

---

## Model Performance

- Validation Accuracy: **~90%**
- Emotion Classes: **7**
- Real-Time Webcam Detection
- Optimized using Data Augmentation

---

## Future Improvements

- Improve accuracy using transfer learning (EfficientNet/ResNet)
- Add emotion probability visualization
- Deploy as a web application using Flask or Streamlit
- Optimize for mobile and edge devices

---

## Author

**Srivas Sundar**

LinkedIn: https://www.linkedin.com/in/your-linkedin/

GitHub: https://github.com/your-username
