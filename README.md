# 🩸 AI-Powered Real-Time Computer Vision System

An AI-powered real-time computer vision application developed using **Python**, **OpenCV**, **TensorFlow**, **MediaPipe**, and **YOLOv8**. The system combines multiple computer vision and deep learning modules into a single application capable of performing real-time analysis through a webcam.

---

## 📌 Overview

This project demonstrates the integration of various computer vision technologies into one unified system. It performs multiple real-time AI tasks such as:

- Face Recognition
- Face Mask Detection
- Emotion Recognition
- Hand Gesture Recognition
- Object Detection using YOLOv8

The project is designed in a modular way, allowing each feature to run independently while also supporting integration into a single application.

---

## ✨ Features

### 👤 Face Recognition
- Detects human faces from live webcam feed
- Recognizes registered users
- Displays user identity in real time

### 😷 Face Mask Detection
- Detects whether a person is wearing a mask
- Uses a custom-trained CNN model
- Provides live prediction with confidence scores

### 😊 Emotion Recognition
- Detects facial emotions in real time
- Recognizes multiple emotions such as:
  - Happy
  - Sad
  - Angry
  - Surprise
  - Neutral
- Built using TensorFlow deep learning models

### ✋ Hand Gesture Recognition
- Tracks hand landmarks using MediaPipe
- Detects finger positions
- Supports real-time gesture recognition

### 📦 Object Detection
- Uses YOLOv8 for real-time object detection
- Detects multiple objects simultaneously
- Displays bounding boxes with confidence scores

---

# 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| OpenCV | Image Processing |
| TensorFlow / Keras | Deep Learning |
| MediaPipe | Hand Tracking |
| YOLOv8 | Object Detection |
| face_recognition | Face Recognition |
| NumPy | Numerical Computing |

---

# 📂 Project Structure

```
Face-AI-Project
│
├── face_recognition/
├── models/
├── screenshots/
├── src/
│   ├── hand_gesture.py
│   ├── mask_detection.py
│   ├── object_detection.py
│   ├── train_mask_model.py
│   
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└──yolov8s.pt
```

# 🚀 Installation

### Download the zip file from GitHub and extract it to your desired location.

### Move into Project

```bash
cd AI-Powered-Computer-Vision-System
```

---

### Create Virtual Environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

Run the main application:

```bash
python main.py
```

Or run individual modules:

```bash
python src/object_detection.py
```

```bash
python src/mask_detection.py
```

```bash
python src/face_emotion.py
```

```bash
python src/hand_gesture.py
```

---

# 📸 Screenshots

Screenshots of the application are available inside the **screenshots/** folder.

Example outputs include:

- Face Recognition
- Mask Detection
- Hand Gesture Recognition
- Object Detection

---

# 📈 Future Improvements

- Voice Assistant Integration
- Face Attendance System
- Multiple Face Recognition
- Gesture-based Computer Control
- Emotion Analytics Dashboard
- GPU Optimization
- Mobile Deployment

# 📄 License

This project is developed for educational and learning purposes.

---

# 👨‍💻 Author

**Somya Menariya**

B.Tech Computer Science Engineering

Interested in:
- Artificial Intelligence
- Machine Learning
- Computer Vision
- Full Stack Development

If you found this project useful, consider giving it a ⭐ on GitHub.