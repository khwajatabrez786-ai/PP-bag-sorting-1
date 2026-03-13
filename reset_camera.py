import cv2
import time
import os
import subprocess

print("🔧 ULTIMATE CAMERA RESET TOOL")
print("=" * 40)

# Step 1: Try to release any camera locks
print("\n1. Attempting to release camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if cap.isOpened():
    cap.release()
    print("   ✅ Camera released")
else:
    print("   ⚠️ Camera was not open")

time.sleep(1)

# Step 2: Try to open with different settings
print("\n2. Testing camera with safe settings...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if cap.isOpened():
    print("   ✅ Camera opened")
    
    # Set safe settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)  # Lower FPS
    
    time.sleep(1)
    
    # Try to read
    for i in range(10):
        ret, frame = cap.read()
        if ret:
            brightness = frame.mean()
            print(f"   Frame {i}: brightness = {brightness:.1f}")
            if brightness > 10:
                print(f"   ✅ SUCCESS! Camera working at frame {i}")
                cv2.imshow('Camera Working!', frame)
                cv2.waitKey(2000)
                cv2.destroyAllWindows()
                break
        time.sleep(0.2)
    
    cap.release()
else:
    print("   ❌ Could not open camera")

# Step 3: Show Windows Camera app as alternative
print("\n3. Testing Windows Camera app...")
print("   Opening Windows Camera app - check if it works there")
try:
    subprocess.Popen("start microsoft.windows.camera:", shell=True)
    print("   ✅ Camera app launched")
    print("   If camera works there, the issue is with OpenCV")
except:
    print("   ❌ Could not launch Camera app")

print("\n" + "=" * 40)
print("Next steps:")
print("1. If camera works in Windows Camera app, restart your computer")
print("2. If camera doesn't work anywhere, check Device Manager")
print("3. Try updating camera drivers")