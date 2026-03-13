"""
enhanced_triangle_detector.py

Modified version of ultimate_auto_triangle_detector.py
that uses our new trained model
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
import time
from collections import deque
import threading
from datetime import datetime

class EnhancedTriangleDetector:
    def __init__(self, model_path="models/shape_model_latest.pkl"):
        print("=" * 60)
        print("🔺 ENHANCED TRIANGLE DETECTOR")
        print("=" * 60)
        
        # Load model
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                print(f"✅ Loaded model from {model_path}")
        except Exception as e:
            print(f"❌ Could not load model: {e}")
            print("   Using geometric detection only")
            self.model = None
            self.scaler = None
        
        # Detection parameters (same as ultimate detector)
        self.min_area = 500
        self.accuracy = 0.04  # Contour approximation accuracy
        
        # Colors
        self.triangle_color = (0, 255, 0)    # Green
        self.square_color = (255, 0, 0)      # Blue
        self.circle_color = (0, 0, 255)       # Red
        
        # Counting
        self.count = 0
        self.detected_contours = []
        self.frame_count = 0
        self.fps = 0
        self.fps_history = deque(maxlen=30)
        
        # Camera
        self.camera = None
        self.running = False
        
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
        
        # Simple angle features if we have vertices
        if vertex_count >= 3:
            points = approx.reshape(-1, 2)
            # Just add mean and std of angles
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
            
            features.append(np.mean(angles))
            features.append(np.std(angles))
        else:
            features.extend([0, 0])
        
        # Simple side ratios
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
                features.append(np.mean(side_ratios) if side_ratios else 0)
                features.append(np.std(side_ratios) if side_ratios else 0)
            else:
                features.extend([0, 0])
        else:
            features.extend([0, 0])
        
        # Convexity defects
        try:
            if len(contour) >= 3:
                hull_idx = cv2.convexHull(contour, returnPoints=False)
                if hull_idx is not None and len(hull_idx) >= 3:
                    if len(hull_idx) > 1 and np.all(np.diff(hull_idx.flatten()) >= 0):
                        defects = cv2.convexityDefects(contour, hull_idx)
                        if defects is not None:
                            defect_count = len(defects)
                        else:
                            defect_count = 0
                    else:
                        defect_count = 0
                else:
                    defect_count = 0
            else:
                defect_count = 0
        except:
            defect_count = 0
        features.append(defect_count)
        
        return np.array(features, dtype=np.float32)
    
    def detect_with_ml(self, contour):
        """Use ML model to detect shape"""
        if self.model is None:
            return None, 0
        
        features = self.extract_features(contour)
        if features is None:
            return None, 0
        
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Predict
        pred = self.model.predict(features_scaled)[0]
        probs = self.model.predict_proba(features_scaled)[0]
        confidence = np.max(probs)
        
        # Map prediction to shape
        if pred == 0:
            return 'triangle', confidence
        elif pred == 1:
            return 'square', confidence
        elif pred == 2:
            return 'circle', confidence
        else:
            return None, confidence
    
    def detect_with_geometry(self, contour):
        """Original geometric detection (fallback)"""
        epsilon = self.accuracy * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        if len(approx) == 3:
            return 'triangle', 0.8
        return None, 0
    
    def process_frame(self, frame):
        """Process a single frame"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Threshold
        _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            
            # Try ML detection first
            shape, confidence = self.detect_with_ml(contour)
            
            # Fallback to geometry if ML fails
            if shape is None:
                shape, confidence = self.detect_with_geometry(contour)
            
            if shape and confidence > 0.5:
                detections.append({
                    'contour': contour,
                    'shape': shape,
                    'confidence': confidence,
                    'area': area
                })
        
        return detections
    
    def draw_detections(self, frame, detections):
        """Draw detections on frame"""
        triangle_count = 0
        
        for det in detections:
            shape = det['shape']
            contour = det['contour']
            confidence = det['confidence']
            
            # Choose color based on shape
            if shape == 'triangle':
                color = self.triangle_color
                triangle_count += 1
            elif shape == 'square':
                color = self.square_color
            elif shape == 'circle':
                color = self.circle_color
            else:
                color = (128, 128, 128)
            
            # Draw contour
            cv2.drawContours(frame, [contour], -1, color, 2)
            
            # Draw label
            x, y, w, h = cv2.boundingRect(contour)
            label = f"{shape} ({confidence:.2f})"
            cv2.putText(frame, label, (x, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame, triangle_count
    
    def run(self):
        """Main loop"""
        # Open camera
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            print("❌ Could not open camera")
            return
        
        print("\n✅ Camera opened successfully")
        print("\n📝 Controls:")
        print("  • Press 'q' to quit")
        print("  • Press 'r' to reset count")
        print("  • Press 's' to save frame")
        print("-" * 60)
        
        self.running = True
        start_time = time.time()
        
        while self.running:
            # Read frame
            ret, frame = self.camera.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            self.frame_count += 1
            
            # Calculate FPS
            if self.frame_count % 10 == 0:
                elapsed = time.time() - start_time
                self.fps = self.frame_count / elapsed
                self.fps_history.append(self.fps)
            
            # Process frame
            detections = self.process_frame(frame)
            
            # Draw detections
            frame, triangle_count = self.draw_detections(frame, detections)
            
            # Update count
            if triangle_count > 0:
                self.count += triangle_count
            
            # Draw info
            cv2.putText(frame, f"Count: {self.count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Detections: {len(detections)}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('Enhanced Triangle Detector', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.count = 0
                print("🔄 Count reset")
            elif key == ord('s'):
                self.save_frame(frame, detections)
        
        # Cleanup
        self.camera.release()
        cv2.destroyAllWindows()
        
        print("\n" + "=" * 60)
        print("✅ Session Complete")
        print(f"📊 Final count: {self.count}")
        print(f"📸 Frames processed: {self.frame_count}")
        print("=" * 60)
    
    def save_frame(self, frame, detections):
        """Save current frame"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"capture_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        
        # Save detection info
        info_file = f"capture_{timestamp}.txt"
        with open(info_file, 'w') as f:
            f.write(f"Time: {timestamp}\n")
            f.write(f"Count: {self.count}\n")
            f.write(f"Detections: {len(detections)}\n")
            for i, det in enumerate(detections):
                f.write(f"\n{i+1}: {det['shape']} (conf={det['confidence']:.2f})\n")
        
        print(f"📸 Saved to {filename}")

if __name__ == "__main__":
    detector = EnhancedTriangleDetector()
    detector.run()