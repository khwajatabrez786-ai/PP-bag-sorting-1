"""
Simple shape test - shows exactly what the camera sees
"""

import cv2
import numpy as np

def main():
    print("=" * 60)
    print("🔷 SIMPLE SHAPE TEST")
    print("=" * 60)
    print("\nInstructions:")
    print("1. Hold your BLACK shape on WHITE paper")
    print("2. Adjust the threshold slider until you see white shape on black")
    print("3. Press 'q' to quit")
    print("=" * 60)
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera not found")
        return
    
    # Create window with slider
    cv2.namedWindow('Controls')
    cv2.createTrackbar('Threshold', 'Controls', 127, 255, lambda x: None)
    
    print("\n✅ Camera opened. Look at the windows...")
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get threshold value
        threshold = cv2.getTrackbarPos('Threshold', 'Controls')
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold (INVERSE - black shapes become white)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw on original
        result = frame.copy()
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Only show larger shapes
            if area > 500:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Draw contour in green
                cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)
                
                # Show area
                cv2.putText(result, f"Area: {int(area)}", (x, y-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Show vertex count
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                cv2.putText(result, f"Vertices: {len(approx)}", (x, y-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Show all windows
        cv2.imshow('Original', frame)
        cv2.imshow('Binary (White = shape)', binary)
        cv2.imshow('Detected', result)
        
        # Show info
        print(f"\rThreshold: {threshold} | Contours: {len(contours)} | Press 'q' to quit", end="")
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n\n✅ Test complete!")

if __name__ == "__main__":
    main()