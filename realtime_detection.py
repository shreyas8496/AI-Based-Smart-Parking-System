from ultralytics import YOLO
import cv2

# --- CORRECTED PATH ---
# Using the absolute path where your training saved the file
model_path = r'C:\ParkingDetection\runs\detect\runs\parking\exp1\weights\best.pt'
model = YOLO(model_path)

# Open webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

print("Starting Webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Is webcam connected?")
        break
    
    # Run AI detection on the frame
    results = model.predict(
        source=frame,
        conf=0.25,      # Sensitivity threshold
        imgsz=150,      # Image size we trained on
        verbose=False,
        stream=True
    )
    
    # Draw results on the frame
    for r in results:
        annotated_frame = r.plot()
        
        # Display the frame
        cv2.imshow('Parking Detection - Press q to quit', annotated_frame)
    
    # Quit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()