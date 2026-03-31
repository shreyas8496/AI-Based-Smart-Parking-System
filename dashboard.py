import streamlit as st
import cv2
import pickle
import numpy as np
from ultralytics import YOLO
import pandas as pd
import altair as alt

# --- CONFIGURATION ---
MODEL_PATH = 'yolov8n.pt'
VIDEO_PATH = r'C:\ParkingDetection\parking_video.mp4'
POS_FILE = 'car_park_pos'
SPOT_WIDTH = 90
SPOT_HEIGHT = 45
MAX_CAR_WIDTH = 160
MAX_CAR_HEIGHT = 120

st.set_page_config(page_title="Smart Parking System", layout="wide")
st.title("🅿️ Smart Parking System (Stabilized)")

try:
    with open(POS_FILE, 'rb') as f:
        posList = pickle.load(f)
except:
    st.error("Error: Map file not found.")
    st.stop()

# --- SETTINGS ---
st.sidebar.header("System Tuning")
# Keeping confidence low to catch everything, but Smoothing will fix the noise
confidence = st.sidebar.slider("AI Sensitivity", 0.0, 1.0, 0.10) 
overlap_limit = st.sidebar.slider("Overlap Accuracy", 0.0, 1.0, 0.20)

col1, col2 = st.columns([3, 1])
with col1:
    st_frame = st.empty()
with col2:
    st.markdown("### 📊 Live Counts")
    kpi1, kpi2 = st.columns(2)
    with kpi1:
        st.markdown("**Free**")
        kpi_free = st.markdown("0")
    with kpi2:
        st.markdown("**Busy**")
        kpi_busy = st.markdown("0")
    
    st.markdown("---")
    st.markdown("**Stability Graph**")
    chart_holder = st.empty()

model = YOLO(MODEL_PATH)

# --- THE SMOOTHING LOGIC ---
def check_parking_space(frame, car_boxes, status_buffer):
    free_counter = 0
    busy_counter = 0
    
    for i, pos in enumerate(posList):
        x, y = pos
        spot_box = [x, y, x + SPOT_WIDTH, y + SPOT_HEIGHT]
        
        # 1. Check if ANY car overlaps this spot right now
        current_frame_busy = False
        for car_box in car_boxes:
            cx1 = max(spot_box[0], car_box[0])
            cy1 = max(spot_box[1], car_box[1])
            cx2 = min(spot_box[2], car_box[2])
            cy2 = min(spot_box[3], car_box[3])
            
            overlap_area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
            spot_area = SPOT_WIDTH * SPOT_HEIGHT
            
            if (overlap_area / spot_area) > overlap_limit:
                current_frame_busy = True
                break

        # 2. Update History Buffer (Anti-Flicker)
        if current_frame_busy:
            status_buffer[i] += 1  # Add "Busy" point
        else:
            status_buffer[i] -= 1  # Add "Free" point
            
        # Keep buffer between 0 and 10
        # If it stays busy, it goes to 10. If free, it goes to 0.
        status_buffer[i] = max(0, min(status_buffer[i], 10))

        # 3. Final Decision: Only turn Red if buffer > 5 (Stable detection)
        if status_buffer[i] > 5:
            busy_counter += 1
            cv2.rectangle(frame, (x, y), (x + SPOT_WIDTH, y + SPOT_HEIGHT), (0, 0, 255), 3) # RED
        else:
            free_counter += 1
            cv2.rectangle(frame, (x, y), (x + SPOT_WIDTH, y + SPOT_HEIGHT), (0, 255, 0), 3) # GREEN

    return frame, free_counter, busy_counter, status_buffer

if st.button('Start Stabilized System'):
    cap = cv2.VideoCapture(VIDEO_PATH)
    chart_data = pd.DataFrame(columns=['Frame', 'Free'])
    frame_count = 0
    
    # Initialize the buffer with 0s (Assume all free at start)
    status_buffer = [0] * len(posList)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        frame_count += 1
        
        # 1. Detect
        results = model.predict(frame, conf=confidence, imgsz=640, verbose=False)
        
        car_boxes = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            w, h = x2 - x1, y2 - y1
            
            # Filter Giant Boxes
            if w < MAX_CAR_WIDTH and h < MAX_CAR_HEIGHT:
                car_boxes.append([x1, y1, x2, y2])

        # 2. Process with Buffer
        processed_frame, free, busy, status_buffer = check_parking_space(frame, car_boxes, status_buffer)
        
        # 3. Display
        st_frame.image(processed_frame, channels="BGR", use_container_width=True)
        kpi_free.write(f"<h1 style='color: green;'>{free}</h1>", unsafe_allow_html=True)
        kpi_busy.write(f"<h1 style='color: red;'>{busy}</h1>", unsafe_allow_html=True)
        
        if frame_count % 10 == 0:
            new_row = pd.DataFrame({'Frame': [frame_count], 'Free': [free]})
            chart_data = pd.concat([chart_data, new_row], ignore_index=True)
            chart = alt.Chart(chart_data).mark_line().encode(x='Frame', y='Free')
            chart_holder.altair_chart(chart, use_container_width=True)

    cap.release()