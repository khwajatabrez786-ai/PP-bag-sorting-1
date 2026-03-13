import cv2
import time
import numpy as np

print("Testing camera with proper initialization...")

# Open camera with DirectShow
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Could not open camera!")
    exit()

print("✅ Camera opened with DirectShow")

# Give camera time to warm up
print("Warming up camera (2 seconds)...")
time.sleep(2)

# Set properties that might help
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # Enable autofocus
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # Enable auto exposure

# Try to read multiple frames to wake up camera
print("Reading initial frames to wake camera...")
for i in range(10):
    ret, frame = cap.read()
    if ret:
        brightness = np.mean(frame)
        print(f"Frame {i}: Shape {frame.shape}, Brightness: {brightness:.1f}")
        if brightness > 10:  # Not black
            print(f"✅ Got good frame at attempt {i}!")
            break
    time.sleep(0.1)

# Now show live feed
print("\n📹 Live feed - Press 'q' to quit")
print("If screen is black, press 'b' to toggle brightness or 'e' to adjust exposure")

while True:
    ret, frame = cap.read()
    if ret:
        # Add info text
        brightness = np.mean(frame)
        cv2.putText(frame, f"Brightness: {brightness:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Camera Test - Working Version', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            # Manually adjust brightness
            cap.set(cv2.CAP_PROP_BRIGHTNESS, 
                   cap.get(cv2.CAP_PROP_BRIGHTNESS) + 10)
            print("Adjusted brightness")
        elif key == ord('e'):
            # Toggle exposure
            exp = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if exp < 1 else 0.25)
            print("Toggled exposure")
    else:
        print("❌ Failed to read frame")
        break

cap.release()
cv2.destroyAllWindows()