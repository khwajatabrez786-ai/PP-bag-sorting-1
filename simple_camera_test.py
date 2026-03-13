"""
simple_camera_test.py

Very simple camera test - just shows what the camera sees
with basic threshold adjustment
"""

import cv2
import numpy as np

def main():
    print("=" * 60)
    print("📸 SIMPLE CAMERA TEST")
    print("=" * 60)
    print("\nInstructions:")
    print("  • Hold a BLACK shape on WHITE paper")
    print("  • Adjust trackbars until you see white shapes on black background")
    print("  • Press 'q' to quit")
    print("  • Press 's' to save current settings")
    print("=" * 60)
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        print("   Try: python simple_camera_test.py")
        return
    
    # Create window with trackbars
    cv2.namedWindow('Camera')
    cv2.createTrackbar('Threshold', 'Camera', 127, 255, lambda x: None)
    cv2.createTrackbar('Blur', 'Camera', 5, 20, lambda x: None)
    
    print("\n✅ Camera opened! Look at the window...")
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to get frame")
            break
        
        # Get trackbar values
        threshold = cv2.getTrackbarPos('Threshold', 'Camera')
        blur_size = cv2.getTrackbarPos('Blur', 'Camera')
        if blur_size % 2 == 0:
            blur_size += 1  # Blur size must be odd
        
        # Process frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if blur_size > 1:
            blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        else:
            blurred = gray
        
        # Apply threshold
        _, binary = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw contours on original
        result = frame.copy()
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Only show larger shapes
                cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)
                x, y, w, h = cv2.boundingRect(contour)
                cv2.putText(result, f"{area:.0f}", (x, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Show all views
        cv2.imshow('Original', frame)
        cv2.imshow('Binary (white shapes on black)', binary)
        cv2.imshow('Detected Shapes (green)', result)
        
        # Show info
        print(f"\rThreshold: {threshold}, Blur: {blur_size}, Contours: {len(contours)}", end="")
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            print(f"\n✅ Current settings - Threshold: {threshold}, Blur: {blur_size}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n\n✅ Test complete!")

if __name__ == "__main__":
    main()