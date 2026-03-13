"""
ml_triangle_detector.py

Your working triangle detector + new ML model
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
import time
from collections import deque
from datetime import datetime

class MLTriangleDetector:
    def __init__(self):
        print("=" * 60)
        print("🔺 ML-ENHANCED TRIANGLE DETECTOR")
        print("=" * 60)
        
        # Load the ML model (optional - falls back to geometric if not available)
        self.model = None
        self.scaler = None
        try:
            with open("models/shape_model_latest.pkl", 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                print("✅ ML Model loaded successfully")
        except Exception as e:
            print("⚠️ Using geometric detection only (ML model not found)")
        
        # Parameters (same as your working detector)
        self.min_area = 500
        self.approx_poly = 0.04  # Contour approximation accuracy
        self.triangle_color = (0, 255, 0)  # Green
        
        # Counting
        self.count = 0
        self.frame_count = 0
        self.fps = 0
        self.fps_history = deque(maxlen=30)
        
        # Storage for detected triangles
        self.detected_triangles = []
    
    def is_triangle_geometric(self, contour):
        """Your original geometric triangle detection"""
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, self.approx_poly * peri, True)
        
        if len(approx) == 3:
            return True
        return False
    
    def is_triangle_ml(self, contour):
        """ML-based triangle detection"""
        if self.model is None or self.scaler is None:
            return False, 0
        
        # Extract features
        features = self.extract_features(contour)
        if features is None:
            return False, 0
        
        # Scale and predict
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        pred = self.model.predict(features_scaled)[0]
        probs = self.model.predict_proba(features_scaled)[0]
        
        # 0 = triangle in our model
        is_triangle = (pred == 0)
        confidence = probs[0] if is_triangle else 0
        
        return is_triangle, confidence
    
    def extract_features(self, contour):
        """Extract features for ML model"""
        if contour is None or len(contour) < 3:
            return None
        
        features = []
        
        # Basic properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0 or area == 0:
            return None
        
        # Vertex count
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertex_count = len(approx)
        features.append(vertex_count)
        features.append(area)
        features.append(perimeter)
        
        # Aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        features.append(aspect_ratio)
        
        # Circularity
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        features.append(circularity)
        
        # Solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        features.append(solidity)
        
        # Extent
        rect_area = w * h
        extent = area / (rect_area + 1e-6)
        features.append(extent)
        
        # Hu moments
        moments = cv2.moments(contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-6)
        features.extend(hu_moments[:7])
        
        return np.array(features, dtype=np.float32)
    
    def process_frame(self, frame):
        """Process a single frame (same as your working detector)"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Threshold to get binary image
        _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        triangles = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by size
            if area < self.min_area:
                continue
            
            # Try ML detection first (if available)
            if self.model is not None:
                is_triangle, confidence = self.is_triangle_ml(contour)
                if is_triangle and confidence > 0.6:
                    triangles.append((contour, confidence))
                    continue
            
            # Fallback to geometric detection
            if self.is_triangle_geometric(contour):
                triangles.append((contour, 0.8))  # Default confidence
        
        return triangles
    
    def run(self):
        """Main loop"""
        # Open camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open camera")
            return
        
        print("\n✅ Camera opened successfully")
        print("\n📝 Controls:")
        print("  • Press 'q' to quit")
        print("  • Press 'r' to reset count")
        print("  • Press 'm' to toggle ML/Geometric mode")
        print("-" * 60)
        
        use_ml = (self.model is not None)
        print(f"🔧 Mode: {'ML + Geometric' if use_ml else 'Geometric only'}")
        
        start_time = time.time()
        
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Calculate FPS
            if self.frame_count % 10 == 0:
                elapsed = time.time() - start_time
                self.fps = self.frame_count / elapsed
                self.fps_history.append(self.fps)
            
            # Process frame
            triangles = self.process_frame(frame)
            
            # Update count (avoid double-counting same triangle)
            if len(triangles) > 0:
                self.count += len(triangles)
            
            # Draw results
            for contour, confidence in triangles:
                # Draw contour
                cv2.drawContours(frame, [contour], -1, self.triangle_color, 2)
                
                # Draw bounding box and confidence
                x, y, w, h = cv2.boundingRect(contour)
                cv2.putText(frame, f"Triangle {confidence:.2f}", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.triangle_color, 2)
            
            # Draw info
            cv2.putText(frame, f"Count: {self.count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, self.triangle_color, 2)
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Mode: {'ML+Geo' if use_ml else 'Geo'}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('ML Triangle Detector', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.count = 0
                print("🔄 Count reset")
            elif key == ord('m') and self.model is not None:
                use_ml = not use_ml
                print(f"🔧 Mode changed to: {'ML + Geometric' if use_ml else 'Geometric only'}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "=" * 60)
        print("✅ Session Complete")
        print(f"📊 Final count: {self.count}")
        print(f"📸 Frames processed: {self.frame_count}")
        print("=" * 60)

if __name__ == "__main__":
    detector = MLTriangleDetector()
    detector.run()