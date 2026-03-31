from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# --- CORRECTED PATH BASED ON YOUR LOG ---
# We use the absolute path to be 100% safe
model_path = r'C:\ParkingDetection\runs\detect\runs\parking\exp1\weights\best.pt'

print(f"Loading model from: {model_path}")
model = YOLO(model_path)

# Path to test images
test_images_dir = Path('yolo_dataset/test/images')
output_dir = Path('predictions')
output_dir.mkdir(exist_ok=True)

# Get the first 10 images from the test folder
sample_images = list(test_images_dir.glob('*.jpg'))[:10]

print(f"Testing on {len(sample_images)} images...")

for img_path in sample_images:
    # Run prediction
    results = model.predict(source=str(img_path), conf=0.25, save=False, verbose=False)
    result = results[0]
    
    # Read image to draw on it
    img = cv2.imread(str(img_path))
    
    # Draw boxes
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cls = int(box.cls[0].cpu().numpy())
        conf = box.conf[0].cpu().numpy()
        
        # Green for 'free' (0), Red for 'busy' (1)
        color = (0, 255, 0) if cls == 0 else (0, 0, 255)
        label = "Free" if cls == 0 else "Busy"
        
        # Draw rectangle and text
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(img, f"{label} {conf:.2f}", (int(x1), int(y1)-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Save the result
    output_path = output_dir / img_path.name
    cv2.imwrite(str(output_path), img)
    print(f"Saved: {output_path}")

print("\nDone! Check the 'predictions' folder.")