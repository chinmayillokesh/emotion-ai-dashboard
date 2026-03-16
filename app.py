import streamlit as st
import cv2
import pandas as pd
import plotly.express as px
from deepface import DeepFace

st.set_page_config(page_title="AI Emotion Dashboard", layout="wide")

st.title("🧠 AI Emotion Analytics Dashboard")

col1, col2 = st.columns([1.5,1])

video_placeholder = col1.empty()
chart_placeholder = col2.empty()
emotion_box = col2.empty()

cap = cv2.VideoCapture(0)

frame_count = 0

if "run" not in st.session_state:
    st.session_state.run = False

start = st.button("▶ Start Camera")
stop = st.button("⏹ Stop Camera")

if start:
    st.session_state.run = True

if stop:
    st.session_state.run = False

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

while st.session_state.run:

    ret, frame = cap.read()

    if not ret:
        st.error("Webcam not detected")
        break

    frame_count += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    if frame_count % 10 == 0:

        try:
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

            emotions = result[0]['emotion']
            dominant = result[0]['dominant_emotion']

            df = pd.DataFrame(emotions.items(), columns=["Emotion","Confidence"])

            # SINGLE GRAPH UPDATE
            fig = px.bar(
                df,
                x="Emotion",
                y="Confidence",
                color="Confidence",
                color_continuous_scale="viridis",
                title="Emotion Confidence"
            )

            chart_placeholder.plotly_chart(fig, use_container_width=True)

            # Aesthetic Emotion Display
            emoji = {
                "happy":"😊",
                "sad":"😢",
                "angry":"😡",
                "surprise":"😲",
                "fear":"😨",
                "disgust":"🤢",
                "neutral":"😐"
            }

            emotion_box.markdown(
                f"""
                ## Current Emotion  
                # {emoji.get(dominant,'😐')} **{dominant.upper()}**
                """
            )

        except:
            emotion_box.markdown("### 😶 No face detected")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    video_placeholder.image(frame)