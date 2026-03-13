import cv2
import numpy as np
import time

print("Testing camera with different property combinations...")

# Try different backends
backends = [
    (cv2.CAP_DSHOW, "DirectShow"),
    (cv2.CAP_MSMF, "MSMF"),
    (cv2.CAP_ANY, "Auto")
]

# Try different property combinations
properties = [
    {"AUTO_EXPOSURE": 0.25, "BRIGHTNESS": 0},
    {"AUTO_EXPOSURE": 0.75, "BRIGHTNESS": 50},
    {"AUTO_EXPOSURE": 1.0, "BRIGHTNESS": 100},
    {"AUTO_EXPOSURE": 0.25, "BRIGHTNESS": 0, "CONTRAST": 50},
]

for backend_id, backend_name in backends:
    print(f"\n=== Testing {backend_name} ===")
    
    cap = cv2.VideoCapture(0, backend_id)
    
    if not cap.isOpened():
        print(f"❌ Could not open camera with {backend_name}")
        continue
    
    print(f"✅ Camera opened with {backend_name}")
    
    for props in properties:
        print(f"\nTrying properties: {props}")
        
        # Set properties
        for prop, value in props.items():
            prop_id = getattr(cv2, f"CAP_PROP_{prop}", None)
            if prop_id:
                cap.set(prop_id, value)
                print(f"  Set {prop} = {value}")
        
        # Give camera time to adjust
        time.sleep(1)
        
        # Read multiple frames
        for i in range(5):
            ret, frame = cap.read()
            if ret:
                brightness = np.mean(frame)
                print(f"  Frame {i}: brightness = {brightness:.1f}")
                if brightness > 10:
                    print(f"  ✅ GOOD FRAME at frame {i}!")
                    cv2.imshow(f'Good Frame - {backend_name}', frame)
                    cv2.waitKey(1000)
                    cv2.destroyAllWindows()
                    break
            time.sleep(0.1)
    
    cap.release()