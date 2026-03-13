import cv2
import numpy as np
import time

print("Testing camera with different resolutions...")

# Try different resolutions
resolutions = [
    (640, 480),
    (320, 240),
    (1280, 720),
    (800, 600),
    (424, 240),  # Common laptop camera resolution
    (640, 360)
]

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Could not open camera!")
    exit()

print("✅ Camera opened with DirectShow")

for width, height in resolutions:
    print(f"\nTrying resolution {width}x{height}...")
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    # Wait for camera to adjust
    time.sleep(0.5)
    
    # Try to read a frame
    ret, frame = cap.read()
    if ret:
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        brightness = np.mean(frame)
        
        print(f"  Actual resolution: {actual_width}x{actual_height}")
        print(f"  Brightness: {brightness:.1f}")
        print(f"  Frame shape: {frame.shape}")
        
        if brightness > 5:
            print(f"  ✅ GOOD FRAME at {actual_width}x{actual_height}!")
            # Show the frame
            cv2.imshow(f'Resolution {actual_width}x{actual_height}', frame)
            cv2.waitKey(1000)
            cv2.destroyAllWindows()
        else:
            print(f"  ⚠️ Frame is still black (brightness: {brightness:.1f})")
    else:
        print(f"  ❌ Failed to read frame at {width}x{height}")

cap.release()
cv2.destroyAllWindows()