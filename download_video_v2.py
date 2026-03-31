import urllib.request
import os

# List of backup URLs (in case one fails, it tries the next)
urls = [
    "https://github.com/murtazahassan/Car-Park-Pos-Detector/raw/master/carPark.mp4",
    "https://github.com/bhupender0415/CarParkingDetection/raw/master/carPark.mp4",
    "https://github.com/TheODDYSEY/Parking-OpenCv/raw/master/carPark.mp4"
]

save_path = r"C:\ParkingDetection\parking_video.mp4"

print("Attempting to download sample video...")

for i, url in enumerate(urls):
    try:
        print(f"Trying Source {i+1}...")
        urllib.request.urlretrieve(url, save_path)
        
        # Check if file size is valid (>1MB) to ensure it's not a broken file
        if os.path.getsize(save_path) > 1000000:
            print(f"\nSUCCESS! Video saved to: {save_path}")
            break
    except Exception as e:
        print(f"Source {i+1} failed: {e}")

if not os.path.exists(save_path):
    print("\nAll automated downloads failed.")
    print("Please manually download a video and name it 'parking_video.mp4'")
else:
    print("\nYou are ready to run 'py process_video.py' now!")