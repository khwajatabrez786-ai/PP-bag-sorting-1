"""
ml_triangle_detector_fixed.py

Fixed version with complete feature extraction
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
        print("🔺 ML-ENHANCED TRIANGLE DETECTOR (FIXED)")
        print("=" * 60)
        
        # Load the ML model
        try:
            with open("models/shape_model_latest.pkl", 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                print(f"✅ ML Model loaded successfully")
                print(f"   Expects {len(data['feature_names'])} features")
        except Exception as e:
            print(f"❌ Could not load model: {e}")
            self.model = None
            self.scaler = None
        
        # Parameters (same as your working detector)
        self.min_area = 500
        self.approx_poly = 0.04
        self.triangle_color = (0, 255, 0)  # Green
        
        # Counting
        self.count = 0
        self.frame_count = 0
        self.fps = 0
        self.fps_history = deque(maxlen=30)
        
        # Mode
        self.use_ml = (self.model is not None)
    
    def extract_all_features(self, contour):
        """Extract ALL 19 features that the model expects"""
        if contour is None or len(contour) < 3:
            return None
        
        features = []
        
        # Basic properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0 or area == 0:
            return None
        
        # 1. Vertex count
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertex_count = len(approx)
        features.append(vertex_count)  # 1
        
        # 2. Area
        features.append(area)  # 2
        
        # 3. Perimeter
        features.append(perimeter)  # 3
        
        # 4. Aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        features.append(aspect_ratio)  # 4
        
        # 5. Circularity
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        features.append(circularity)  # 5
        
        # 6. Solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        features.append(solidity)  # 6
        
        # 7. Extent
        rect_area = w * h
        extent = area / (rect_area + 1e-6)
        features.append(extent)  # 7
        
        # 8-14. Hu moments (7 features)
        moments = cv2.moments(contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-6)
        features.extend(hu_moments[:7])  # 8-14
        
        # 15-16. Angle mean and std (2 features)
        if vertex_count >= 3:
            points = approx.reshape(-1, 2)
            angles = []
            for i in range(vertex_count):
                p1 = points[i-1]
                p2 = points[i]
                p3 = points[(i+1)%vertex_count]
                
                v1 = p1 - p2
                v2 = p3 - p2
                
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.arccos(cos_angle) * 180 / np.pi
                angles.append(angle)
            
            features.append(np.mean(angles))  # 15
            features.append(np.std(angles))   # 16
        else:
            features.extend([0, 0])  # 15-16
        
        # 17-18. Side ratio mean and std (2 features)
        if vertex_count >= 3:
            sides = []
            for i in range(vertex_count):
                p1 = points[i]
                p2 = points[(i+1)%vertex_count]
                length = np.linalg.norm(p2 - p1)
                sides.append(length)
            
            if len(sides) >= 2:
                side_ratios = []
                for i in range(len(sides)):
                    for j in range(i+1, len(sides)):
                        ratio = sides[i] / (sides[j] + 1e-6)
                        side_ratios.append(min(ratio, 1/ratio))
                features.append(np.mean(side_ratios) if side_ratios else 0)  # 17
                features.append(np.std(side_ratios) if side_ratios else 0)   # 18
            else:
                features.extend([0, 0])  # 17-18
        else:
            features.extend([0, 0])  # 17-18
        
        # 19. Convexity defects
        defect_count = 0
        try:
            if len(contour) >= 3:
                hull_idx = cv2.convexHull(contour, returnPoints=False)
                if hull_idx is not None and len(hull_idx) >= 3:
                    if len(hull_idx) > 1 and np.all(np.diff(hull_idx.flatten()) >= 0):
                        defects = cv2.convexityDefects(contour, hull_idx)
                        if defects is not None:
                            defect_count = len(defects)
        except:
            pass
        features.append(defect_count)  # 19
        
        return np.array(features, dtype=np.float32)
    
    def is_triangle_geometric(self, contour):
        """Original geometric triangle detection"""
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, self.approx_poly * peri, True)
        return len(approx) == 3
    
    def is_triangle_ml(self, contour):
        """ML-based triangle detection"""
        if self.model is None or self.scaler is None:
            return False, 0
        
        features = self.extract_all_features(contour)
        if features is None:
            return False, 0
        
        # Check if we got all 19 features
        if len(features) != 19:
            print(f"⚠️ Warning: Got {len(features)} features, expected 19")
            return False, 0
        
        # Scale and predict
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        pred = self.model.predict(features_scaled)[0]
        probs = self.model.predict_proba(features_scaled)[0]
        
        # 0 = triangle in our model
        is_triangle = (pred == 0)
        confidence = probs[0]
        
        return is_triangle, confidence
    
    def process_frame(self, frame):
        """Process a single frame"""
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
            
            # Choose detection method based on mode
            if self.use_ml:
                is_triangle, confidence = self.is_triangle_ml(contour)
                if is_triangle:
                    triangles.append((contour, confidence))
            else:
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
        
        print(f"🔧 Mode: {'ML + Geometric' if self.use_ml else 'Geometric only'}")
        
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
            
            # Update count (simple increment per detection)
            if len(triangles) > 0:
                self.count += len(triangles)
            
            # Draw results
            for contour, confidence in triangles:
                # Draw contour
                cv2.drawContours(frame, [contour], -1, self.triangle_color, 2)
                
                # Draw bounding box and confidence
                x, y, w, h = cv2.boundingRect(contour)
                label = f"Triangle"
                if self.use_ml:
                    label += f" {confidence:.2f}"
                cv2.putText(frame, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.triangle_color, 2)
            
            # Draw info
            cv2.putText(frame, f"Count: {self.count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, self.triangle_color, 2)
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show mode
            mode_text = "ML Mode" if self.use_ml else "Geometric Mode"
            mode_color = (0, 255, 0) if self.use_ml else (255, 255, 0)
            cv2.putText(frame, mode_text, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)
            
            # Show frame
            cv2.imshow('ML Triangle Detector (Fixed)', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.count = 0
                print("🔄 Count reset")
            elif key == ord('m') and self.model is not None:
                self.use_ml = not self.use_ml
                print(f"🔧 Mode changed to: {'ML' if self.use_ml else 'Geometric'}")
        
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