import urllib.request
import os

# URL of a public sample parking video
url = "https://github.com/harshbafnaa/car-parking-detection/raw/master/carPark.mp4"
save_path = "C:/ParkingDetection/parking_video.mp4"

print(f"Downloading video from {url}...")
try:
    urllib.request.urlretrieve(url, save_path)
    print(f"\nSuccess! Video saved to: {save_path}")
except Exception as e:
    print(f"\nError downloading: {e}")