"""
debug_detector.py

Diagnostic tool to see why shapes aren't being detected
Shows each step of the detection pipeline
"""

import cv2
import numpy as np
import pickle
from pathlib import Path

def debug_frame(frame, step_name="Current"):
    """Display debug info for a frame"""
    print(f"\n=== {step_name} Frame ===")
    print(f"Shape: {frame.shape}")
    print(f"Data type: {frame.dtype}")
    print(f"Min value: {frame.min()}, Max value: {frame.max()}")
    return frame

def main():
    print("=" * 60)
    print("🔍 DETECTION DEBUGGER")
    print("=" * 60)
    
    # Load model
    try:
        with open("models/shape_model_latest.pkl", 'rb') as f:
            data = pickle.load(f)
            model = data['model']
            scaler = data['scaler']
            print("✅ Model loaded")
    except Exception as e:
        print(f"❌ Model load error: {e}")
        return
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    
    print("\n📸 Camera opened successfully")
    print("\nPress keys:")
    print("  'd' - Show debug info")
    print("  'q' - Quit")
    print("-" * 60)
    
    debug_mode = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Make a copy for display
        display = frame.copy()
        
        # STEP 1: Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # STEP 2: Apply blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # STEP 3: Threshold
        _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
        
        # STEP 4: Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Show debug info if enabled
        if debug_mode:
            print(f"\n--- Frame Info ---")
            print(f"Contours found: {len(contours)}")
            
            # Show each step
            cv2.imshow('1. Original', frame)
            cv2.imshow('2. Grayscale', gray)
            cv2.imshow('3. Blurred', blurred)
            cv2.imshow('4. Binary', binary)
        
        # Draw contours on display
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            
            # Filter small contours
            if area < 100:
                color = (0, 0, 255)  # Red - too small
                label = f"small:{area:.0f}"
            elif area < 500:
                color = (0, 255, 255)  # Yellow - medium but below threshold
                label = f"medium:{area:.0f}"
            else:
                color = (0, 255, 0)  # Green - large enough
                label = f"large:{area:.0f}"
            
            # Draw contour
            cv2.drawContours(display, [contour], -1, color, 2)
            
            # Add area label
            x, y, w, h = cv2.boundingRect(contour)
            cv2.putText(display, label, (x, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Add instructions
        cv2.putText(display, "Press 'd' for debug, 'q' to quit", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"Contours: {len(contours)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Show main display
        cv2.imshow('Detection Debugger', display)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"\n🔍 Debug mode: {'ON' if debug_mode else 'OFF'}")
            if not debug_mode:
                cv2.destroyWindow('1. Original')
                cv2.destroyWindow('2. Grayscale')
                cv2.destroyWindow('3. Blurred')
                cv2.destroyWindow('4. Binary')
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()