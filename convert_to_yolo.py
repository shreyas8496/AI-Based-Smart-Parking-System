import os
import shutil
from pathlib import Path
import random

# Set random seed for reproducibility
random.seed(42)

# Paths
base_dir = Path("C:/ParkingDetection")
dataset_dir = base_dir / "dataset"
yolo_dir = base_dir / "yolo_dataset"

# Create YOLO directory structure
for split in ['train', 'val', 'test']:
    (yolo_dir / split / 'images').mkdir(parents=True, exist_ok=True)
    (yolo_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

# Process CNRPark subset
cnrpark_dir = dataset_dir / "PATCHES"

# Check if folder exists
if not cnrpark_dir.exists():
    print(f"ERROR: Could not find folder: {cnrpark_dir}")
    print("Please check Step 1 again!")
    exit()

print("Processing images... this may take a minute.")

for camera in ['A', 'B']:
    for class_name in ['free', 'busy']:
        class_dir = cnrpark_dir / camera / class_name
        if class_dir.exists():
            images = list(class_dir.glob('*.jpg'))
            
            # Split: 70% train, 15% val, 15% test
            random.shuffle(images)
            train_split = int(len(images) * 0.70)
            val_split = int(len(images) * 0.85)
            
            splits = [
                ('train', images[:train_split]),
                ('val', images[train_split:val_split]),
                ('test', images[val_split:])
            ]
            
            for split_name, img_list in splits:
                for img_path in img_list:
                    # Copy image
                    new_name = f"{camera}_{class_name}_{img_path.name}"
                    dest_img = yolo_dir / split_name / 'images' / new_name
                    shutil.copy(img_path, dest_img)
                    
                    # Create label file (0=free, 1=busy)
                    class_id = 0 if class_name == 'free' else 1
                    label_content = f"{class_id} 0.5 0.5 1.0 1.0\n"
                    
                    label_file = yolo_dir / split_name / 'labels' / f"{new_name.replace('.jpg', '.txt')}"
                    label_file.write_text(label_content)

print("Dataset conversion completed successfully!")