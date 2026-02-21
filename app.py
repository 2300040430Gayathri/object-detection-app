import streamlit as st
import cv2
from ultralytics import YOLO

st.title("Live Webcam Object Detection")

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start button
start = st.button("Start Camera")
stop = st.button("Stop Camera")

FRAME_WINDOW = st.image([])

if start:
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            st.write("Camera not working")
            break

        results = model(frame)
        annotated_frame = results[0].plot()

        FRAME_WINDOW.image(annotated_frame)

        # Small delay to prevent freezing
        if stop:
            break

    cap.release()