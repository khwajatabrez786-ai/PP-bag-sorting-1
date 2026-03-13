"""
Ultra simple camera test - just shows camera feed
"""

import cv2

print("=" * 60)
print("📸 CAMERA TEST")
print("=" * 60)

# Try different camera indexes
for camera_id in [0, 1, -1]:
    print(f"\nTrying camera {camera_id}...")
    cap = cv2.VideoCapture(camera_id)
    
    if cap.isOpened():
        print(f"✅ Camera {camera_id} opened!")
        
        # Try to read a frame
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"✅ Frame captured! Size: {frame.shape}")
            
            # Show the frame
            cv2.imshow(f'Camera {camera_id} - Press any key', frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("❌ Could not read frame")
        
        cap.release()
    else:
        print(f"❌ Could not open camera {camera_id}")

print("\n" + "=" * 60)
print("If no camera worked, check:")
print("1. Is your camera connected?")
print("2. Is it being used by another app?")
print("3. Try restarting your computer")
print("=" * 60)