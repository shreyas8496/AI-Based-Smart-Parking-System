from ultralytics import YOLO

# Load a pre-trained YOLOv8 model (Nano version is fastest)
model = YOLO('yolov8n.pt')

# Train the model
results = model.train(
    data='parking_data.yaml',
    epochs=50,               # Training for 50 rounds (good start)
    imgsz=150,               # Matches our image size
    batch=8,                 # Small batch size to be safe for memory
    patience=10,             # Stop early if no improvement
    save=True,               # Save the best model
    project='runs/parking',  # Where to save results
    name='exp1',             # Experiment name
    exist_ok=True,           # Overwrite if exists
    verbose=True
)

print("Training completed!")