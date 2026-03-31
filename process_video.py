from ultralytics import YOLO
import cv2
import os

# --- PATHS ---
# 1. Your trained model
model_path = r'C:\ParkingDetection\runs\detect\runs\parking\exp1\weights\best.pt'
# 2. The video you want to test (Make sure this file exists!)
input_video = r'C:\ParkingDetection\parking_video.mp4'
# 3. Where to save the result
output_video = r'C:\ParkingDetection\parking_output.mp4'

# Check if video exists
if not os.path.exists(input_video):
    print(f"Error: Could not find video file at: {input_video}")
    print("Please make sure you put a video named 'parking_video.mp4' in your folder.")
    exit()

model = YOLO(model_path)

# Open video
cap = cv2.VideoCapture(input_video)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create Video Writer to save the output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

print(f"Processing video... This may take a while.")
print("Press Ctrl+C to stop early if needed.")

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    if frame_count % 10 == 0:
        print(f"Processing frame {frame_count}...", end='\r')
    
    # Run AI detection
    results = model.predict(source=frame, conf=0.25, imgsz=150, verbose=False)
    
    # Draw boxes on the frame
    annotated_frame = results[0].plot()
    
    # Save the frame
    out.write(annotated_frame)

cap.release()
out.release()
print(f"\nDone! Video saved as: {output_video}")