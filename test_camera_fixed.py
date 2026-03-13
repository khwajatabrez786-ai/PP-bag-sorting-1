import cv2
import numpy as np

print("Testing camera with different backends...")

# Try different backends
backends = [
    (cv2.CAP_DSHOW, "DirectShow (Windows)"),
    (cv2.CAP_MSMF, "Microsoft Media Foundation"),
    (cv2.CAP_ANY, "Auto-detect")
]

for backend, name in backends:
    print(f"\nTrying {name}...")
    cap = cv2.VideoCapture(0, backend)
    
    if cap.isOpened():
        print(f"✅ Camera opened with {name}")
        
        # Try to read a frame
        ret, frame = cap.read()
        if ret:
            print(f"✅ Frame captured! Shape: {frame.shape}")
            
            # Check if frame is all black
            if np.mean(frame) < 5:  # Very dark image
                print("⚠️ Frame is black! Camera may be in use or not initialized properly")
            else:
                print("✅ Frame has valid content")
                
            # Show the frame
            cv2.imshow(f'Test - {name}', frame)
            print("Press any key to close...")
            cv2.waitKey(2000)
            cv2.destroyAllWindows()
        else:
            print("❌ Could not read frame")
        
        cap.release()
    else:
        print(f"❌ Could not open camera with {name}")

print("\n✅ Test complete")