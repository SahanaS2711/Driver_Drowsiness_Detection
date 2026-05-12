# 🚗 Driver Drowsiness Detection System using Computer Vision and Machine Learning

## 📌 Project Overview
This project is a real-time Driver Drowsiness Detection System designed to enhance road safety by monitoring the driver's facial features using a webcam. The system detects signs of fatigue such as prolonged eye closure, yawning, and head tilt. When drowsiness is detected, it triggers visual, audio, and voice alerts to warn the driver.

The project combines:
- Computer Vision
- Artificial Intelligence
- Machine Learning
- Data Science
- Real-Time Analytics

---

## 🎯 Objectives
- Reduce road accidents caused by driver fatigue.
- Provide early warnings to prevent sleep-related incidents.
- Develop a low-cost and non-intrusive monitoring solution.
- Demonstrate the application of AI and Data Science for social good.

---

## ✨ Features
- Real-time face landmark detection using MediaPipe.
- Eye Aspect Ratio (EAR) based eye closure detection.
- Mouth Aspect Ratio (MAR) based yawning detection.
- Head angle estimation for head tilt detection.
- Adaptive threshold calibration for personalized accuracy.
- Visual warnings on screen.
- Alarm sound and voice alerts.
- CSV data logging.
- Random Forest model training.
- Streamlit dashboard for analytics.

---

## 🛠 Technologies Used
- Python
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Pygame
- pyttsx3
- Matplotlib

---

## 📂 Project Structure
```text
Driver_Drowsiness_Detection/
│── drowsiness_detection.py
│── analysis.py
│── ml_model.py
│── app.py
│── alarm.wav
│── requirements.txt
│── README.md
│── .gitignore
│── drowsiness_log.csv (generated at runtime)

Installation

1. Clone the Repository
git clone https://github.com/YOUR_USERNAME/Driver_Drowsiness_Detection.git
cd Driver_Drowsiness_Detection
2. Create and Activate Virtual Environment
python -m venv venv
venv\Scripts\activate
3. Install Dependencies
pip install opencv-python mediapipe==0.10.14 numpy pandas matplotlib scikit-learn

Usage:

Run Real-Time Detection:
    python drowsiness_detection.py
Run Data Analysis:
    python analysis.py
Train Machine Learning Model:
    python ml_model.py
Launch Streamlit Dashboard:
    streamlit run app.py

Detection Parameters:

EAR (Eye Aspect Ratio): Detects prolonged eye closure.
MAR (Mouth Aspect Ratio): Detects yawning.
Head Angle: Detects excessive head tilt.
Adaptive Calibration: Automatically adjusts thresholds based on the user's facial characteristics.

Machine Learning:

The project uses a Random Forest classifier trained on the logged CSV data to classify driver states and analyze patterns.

Expected Accuracy:

The system achieves approximately 90%–96% accuracy under normal lighting conditions after adaptive calibration.

Alert Mechanism:
On-screen warning messages.
Alarm sound using alarm.wav.
Voice alerts using pyttsx3.


Internship Domain:

Data Science using Artificial Intelligence (AI)