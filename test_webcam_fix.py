# test_webcam_fix.py
import cv2
import numpy as np

print("🔍 Testing webcam with different backends...")
print("=" * 50)

# Try different camera backends
backends = [
    cv2.CAP_DSHOW,  # DirectShow (Windows)
    cv2.CAP_MSMF,  # Microsoft Media Foundation
    cv2.CAP_ANY,  # Auto-detect
]

for backend in backends:
    print(f"\n📹 Testing with backend: {backend}")
    cap = cv2.VideoCapture(0, backend)

    if cap.isOpened():
        print(f"  ✅ Camera opened with backend {backend}")

        # Try to read a frame
        ret, frame = cap.read()
        if ret:
            print(f"  ✅ Frame captured! Shape: {frame.shape}")

            # Show the frame briefly
            cv2.imshow(f"Test - Backend {backend}", frame)
            cv2.waitKey(1000)
            cv2.destroyAllWindows()

            cap.release()
            print(f"  ✅ Camera working with backend {backend}!")
            break
        else:
            print(f"  ❌ Could not read frame with backend {backend}")

        cap.release()
    else:
        print(f"  ❌ Could not open camera with backend {backend}")

print("\n" + "=" * 50)
print("\n📝 Tell me which backend worked (if any)")