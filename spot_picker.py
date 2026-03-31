import cv2
import pickle

# --- HORIZONTAL SETTINGS ---
SPOT_WIDTH = 90   # WIDER
SPOT_HEIGHT = 45  # SHORTER
VIDEO_PATH = r'C:\ParkingDetection\parking_video.mp4'

try:
    with open('car_park_pos', 'rb') as f:
        posList = pickle.load(f)
except:
    posList = []

def mouseClick(events, x, y, flags, params):
    # Left Click = Add Spot
    if events == cv2.EVENT_LBUTTONDOWN:
        posList.append((x, y))
    # Right Click = Remove Spot
    if events == cv2.EVENT_RBUTTONDOWN:
        for i, pos in enumerate(posList):
            x1, y1 = pos
            if x1 < x < x1 + SPOT_WIDTH and y1 < y < y1 + SPOT_HEIGHT:
                posList.pop(i)

    # Save automatically
    with open('car_park_pos', 'wb') as f:
        pickle.dump(posList, f)

while True:
    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, frame = cap.read()
    if not ret: break
    
    # Draw all spots
    for pos in posList:
        cv2.rectangle(frame, pos, (pos[0] + SPOT_WIDTH, pos[1] + SPOT_HEIGHT), (255, 0, 255), 2)

    cv2.imshow("MARK HORIZONTAL SPOTS (Right Click to Remove old ones!)", frame)
    cv2.setMouseCallback("MARK HORIZONTAL SPOTS (Right Click to Remove old ones!)", mouseClick)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()