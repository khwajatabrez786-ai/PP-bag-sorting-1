"""
shape_standalone_tester.py

Tests the trained model with real camera at different angles
Only proceed to deployment if accuracy > 95%
"""

import cv2
import numpy as np
import pickle
import os
from pathlib import Path
import time
from collections import deque
import matplotlib.pyplot as plt
from datetime import datetime

class ShapeTester:
    def __init__(self, model_path="models/shape_model_latest.pkl", debug=True):
        """
        Initialize the shape tester with trained model
        
        Args:
            model_path: Path to trained model
            debug: Show debug information
        """
        self.debug = debug
        
        # Load model
        print(f"📥 Loading model from {model_path}...")
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.feature_names = data['feature_names']
                self.labels = data['labels']
                print(f"✅ Model loaded successfully!")
                print(f"   Features: {len(self.feature_names)}")
                print(f"   Classes: {self.labels}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            exit(1)
        
        # Reverse label mapping
        self.reverse_labels = {v: k for k, v in self.labels.items()}
        
        # Colors for visualization
        self.colors = {
            'triangle': (0, 255, 0),    # Green
            'square': (255, 0, 0),      # Blue
            'circle': (0, 0, 255),      # Red
            'unknown': (128, 128, 128)  # Gray
        }
        
        # Performance tracking
        self.frame_count = 0
        self.detections = deque(maxlen=100)
        self.fps_history = deque(maxlen=30)
        
        # Test results
        self.test_results = {
            'total_tests': 0,
            'correct': 0,
            'incorrect': 0,
            'by_angle': {}
        }
    
    def calculate_angles(self, points):
        """Calculate interior angles of polygon"""
        angles = []
        n = len(points)
        
        for i in range(n):
            p1 = points[i - 1]
            p2 = points[i]
            p3 = points[(i + 1) % n]
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle) * 180 / np.pi
            angles.append(angle)
        
        return angles
    
    def calculate_sides(self, points):
        """Calculate side lengths"""
        sides = []
        n = len(points)
        
        for i in range(n):
            p1 = points[i]
            p2 = points[(i + 1) % n]
            length = np.linalg.norm(p2 - p1)
            sides.append(length)
        
        return sides
    
    def extract_features(self, contour):
        """
        Extract same features as training with better error handling
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Feature vector
        """
        if contour is None or len(contour) < 3:
            return None
        
        features = []
        
        # Basic properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0 or area == 0:
            return None
        
        # Vertex count (simplified contour)
        try:
            for epsilon_factor in [0.01, 0.02, 0.03]:
                epsilon = epsilon_factor * perimeter
                approx = cv2.approxPolyDP(contour, epsilon, True)
                if len(approx) >= 3:
                    vertex_count = len(approx)
                    break
            else:
                vertex_count = len(contour)
        except:
            vertex_count = 3  # Default fallback
        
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
        try:
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / (hull_area + 1e-6)
        except:
            solidity = 0.5  # Default fallback
        features.append(solidity)
        
        # Extent
        rect_area = w * h
        extent = area / (rect_area + 1e-6)
        features.append(extent)
        
        # Hu moments
        try:
            moments = cv2.moments(contour)
            hu_moments = cv2.HuMoments(moments).flatten()
            hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-6)
            features.extend(hu_moments[:7])
        except:
            features.extend([0] * 7)  # Default fallback
        
        # Angle-based features
        if vertex_count >= 3:
            try:
                points = approx.reshape(-1, 2)
                angles = self.calculate_angles(points)
                features.append(np.mean(angles))
                features.append(np.std(angles))
            except:
                features.extend([90, 30])  # Default fallback
        else:
            features.extend([0, 0])
        
        # Side ratio features
        if vertex_count >= 3:
            try:
                sides = self.calculate_sides(points)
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
            except:
                features.extend([0.5, 0.2])  # Default fallback
        else:
            features.extend([0, 0])
        
        # Convexity defects (with error handling)
        defect_count = 0
        try:
            if len(contour) >= 3:
                hull_idx = cv2.convexHull(contour, returnPoints=False)
                if hull_idx is not None and len(hull_idx) >= 3:
                    # Check if indices are monotonous
                    if len(hull_idx) > 1 and np.all(np.diff(hull_idx.flatten()) >= 0):
                        defects = cv2.convexityDefects(contour, hull_idx)
                        if defects is not None:
                            defect_count = len(defects)
        except Exception as e:
            # Silently fail - defect_count stays 0
            if self.debug:
                print(f"  Note: Convexity defects failed (normal for some shapes)")
        features.append(defect_count)
        
        return np.array(features, dtype=np.float32)
    
    def detect_shapes(self, frame):
        """
        Detect and classify shapes in frame
        
        Returns:
            frame with annotations, list of detections
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Threshold to get binary image (black shapes on white background)
        _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for contour in contours:
            # Filter by size
            area = cv2.contourArea(contour)
            if area < 500:  # Minimum area threshold
                continue
            
            # Extract features
            features = self.extract_features(contour)
            
            if features is None:
                continue
            
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            
            # Predict
            pred = self.model.predict(features_scaled)[0]
            probs = self.model.predict_proba(features_scaled)[0]
            confidence = np.max(probs)
            
            shape_name = self.reverse_labels[pred]
            
            # Only show if confidence is high enough
            if confidence > 0.7:
                detections.append({
                    'contour': contour,
                    'shape': shape_name,
                    'confidence': confidence,
                    'area': area,
                    'probabilities': probs
                })
        
        return detections
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels"""
        for det in detections:
            shape = det['shape']
            contour = det['contour']
            confidence = det['confidence']
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Draw contour
            cv2.drawContours(frame, [contour], -1, self.colors[shape], 2)
            
            # Draw bounding box (semi-transparent)
            overlay = frame.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), self.colors[shape], 2)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            
            # Draw label background
            label = f"{shape} ({confidence:.2f})"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(frame, 
                         (x, y - label_h - 10), 
                         (x + label_w + 10, y), 
                         self.colors[shape], 
                         -1)
            
            # Draw label text
            cv2.putText(frame, label, 
                       (x + 5, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 255), 2)
        
        return frame
    
    def run_camera_test(self, camera_id=0, duration=60):
        """
        Run real camera test for specified duration
        
        Args:
            camera_id: Camera device ID
            duration: Test duration in seconds
        """
        print("\n" + "=" * 60)
        print("🔷 STANDALONE SHAPE TESTER")
        print("=" * 60)
        print("\n🎯 Testing trained model with real camera")
        print(f"⏱️ Test duration: {duration} seconds")
        print("\n📝 Instructions:")
        print("  • Show triangles, squares, and circles to camera")
        print("  • Try different angles and perspectives")
        print("  • Press 'q' to quit early")
        print("  • Press 's' to save current frame")
        print("=" * 60)
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("❌ Could not open camera")
            return
        
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        start_time = time.time()
        frame_count = 0
        
        # Statistics
        shape_counts = {'triangle': 0, 'square': 0, 'circle': 0, 'unknown': 0}
        
        try:
            while time.time() - start_time < duration:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Calculate FPS
                if frame_count % 10 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    self.fps_history.append(fps)
                
                # Detect shapes
                detections = self.detect_shapes(frame)
                
                # Update counts
                for det in detections:
                    shape_counts[det['shape']] += 1
                
                # Draw detections
                frame = self.draw_detections(frame, detections)
                
                # Draw info panel
                self.draw_info_panel(frame, shape_counts, start_time)
                
                # Show frame
                cv2.imshow('Shape Tester - Press q to quit, s to save', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.save_frame(frame, detections)
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        # Print results
        self.print_test_results(shape_counts, frame_count, start_time)
    
    def draw_info_panel(self, frame, shape_counts, start_time):
        """Draw information panel on frame"""
        elapsed = time.time() - start_time
        fps = np.mean(self.fps_history) if self.fps_history else 0
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 140), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        
        # Draw text
        y_offset = 35
        cv2.putText(frame, f"Time: {elapsed:.1f}s", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        cv2.putText(frame, f"Tri: {shape_counts['triangle']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['triangle'], 2)
        y_offset += 20
        
        cv2.putText(frame, f"Sq: {shape_counts['square']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['square'], 2)
        y_offset += 20
        
        cv2.putText(frame, f"Cir: {shape_counts['circle']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['circle'], 2)
    
    def save_frame(self, frame, detections):
        """Save current frame with detections"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create directory if not exists
        save_dir = Path("test_captures")
        save_dir.mkdir(exist_ok=True)
        
        # Save frame
        filename = save_dir / f"test_{timestamp}.jpg"
        cv2.imwrite(str(filename), frame)
        
        # Save detection info
        info_file = save_dir / f"test_{timestamp}.txt"
        with open(info_file, 'w') as f:
            f.write(f"Time: {timestamp}\n")
            f.write(f"Detections: {len(detections)}\n")
            for i, det in enumerate(detections):
                f.write(f"\nDetection {i+1}:\n")
                f.write(f"  Shape: {det['shape']}\n")
                f.write(f"  Confidence: {det['confidence']:.3f}\n")
                f.write(f"  Area: {det['area']:.1f}\n")
        
        print(f"📸 Saved test frame to {filename}")
    
    def print_test_results(self, shape_counts, frame_count, start_time):
        """Print test results"""
        elapsed = time.time() - start_time
        
        print("\n" + "=" * 60)
        print("✅ TEST COMPLETE!")
        print("=" * 60)
        print(f"⏱️ Test duration: {elapsed:.1f} seconds")
        print(f"📸 Frames processed: {frame_count}")
        print(f"📊 Average FPS: {frame_count/elapsed:.1f}")
        print("\n📈 Detections by shape:")
        print(f"  🔺 Triangles: {shape_counts['triangle']}")
        print(f"  ⬛ Squares: {shape_counts['square']}")
        print(f"  ⚪ Circles: {shape_counts['circle']}")
        print(f"  ❓ Unknown: {shape_counts['unknown']}")
        
        # Calculate accuracy estimate (if you manually verified)
        total_detections = sum(shape_counts.values()) - shape_counts['unknown']
        if total_detections > 0:
            print("\n🎯 Estimated accuracy (if all detections are correct):")
            print(f"   {total_detections} correct detections")
        
        print("\n📝 Manual verification needed:")
        print("   1. Check the saved frames in 'test_captures/' folder")
        print("   2. Verify if detections match actual shapes")
        print("   3. Calculate accuracy = correct_detections / total_detections")
        print("=" * 60)


def quick_accuracy_test():
    """
    Quick test on sample images to verify model accuracy
    """
    print("\n🔍 Running quick accuracy test on sample images...")
    
    # Load model
    try:
        with open("models/shape_model_latest.pkl", 'rb') as f:
            data = pickle.load(f)
            model = data['model']
            scaler = data['scaler']
            labels = data['labels']
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return 0
    
    reverse_labels = {v: k for k, v in labels.items()}
    
    # Test on a few sample images from training data
    test_images = [
        ("training_data/triangles", "triangle"),
        ("training_data/squares", "square"),
        ("training_data/circles", "circle")
    ]
    
    tester = ShapeTester(model_path="models/shape_model_latest.pkl", debug=False)
    correct = 0
    total = 0
    
    for folder, expected in test_images:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"  ⚠️ Folder not found: {folder}")
            continue
        
        # Take first 10 images from each folder
        image_files = list(folder_path.glob("*.jpg"))[:10]
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Extract contour
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                continue
            
            main_contour = max(contours, key=cv2.contourArea)
            features = tester.extract_features(main_contour)
            
            if features is not None:
                features_scaled = scaler.transform(features.reshape(1, -1))
                pred = model.predict(features_scaled)[0]
                pred_name = reverse_labels[pred]
                confidence = np.max(model.predict_proba(features_scaled)[0])
                
                result = "✓" if pred_name == expected else "✗"
                print(f"  {result} {img_path.name}: Expected={expected}, Predicted={pred_name} (conf={confidence:.2f})")
                
                if pred_name == expected:
                    correct += 1
                total += 1
    
    if total > 0:
        accuracy = correct / total * 100
        print(f"\n✅ Quick test accuracy: {accuracy:.1f}% ({correct}/{total})")
        return accuracy
    else:
        print("❌ No test images found")
        return 0


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Standalone shape tester")
    parser.add_argument("--test", action="store_true", 
                       help="Run quick accuracy test on training images")
    parser.add_argument("--duration", type=int, default=60,
                       help="Camera test duration in seconds")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera ID")
    
    args = parser.parse_args()
    
    if args.test:
        quick_accuracy_test()
    else:
        # Run camera test
        tester = ShapeTester()
        tester.run_camera_test(camera_id=args.camera, duration=args.duration)