# ultimate_shape_detector.py
import os
import cv2
import numpy as np
import pickle
import time
import threading
from datetime import datetime

# Triangle imports
from utils.geometric_validator import GeometricTriangleValidator
from utils.data_manager import DataManager as TriangleDataManager

# Circle imports
from circle_utils.circle_validator import CircleValidator
from circle_utils.circle_data_manager import CircleDataManager

# Square imports
from square_utils.square_validator import SquareValidator
from square_utils.square_data_manager import SquareDataManager


class UltimateShapeDetector:
    """
    WORKING shape detector with STRICT triangle validation
    UPDATED with improved parameters based on 7,648 triangles, 3,433 squares, and 160 circles analysis
    """

    def __init__(self):
        # Initialize all validators
        self.triangle_validator = GeometricTriangleValidator()
        self.circle_validator = CircleValidator()
        self.square_validator = SquareValidator()

        print("\n" + "=" * 70)
        print("🔷 ULTIMATE SHAPE DETECTOR (IMPROVED) 🔶")
        print("=" * 70)
        print("🔺 Triangles → GREEN (optimized for 7,648 samples)")
        print("⭕ Circles   → YELLOW (optimized for 160 samples)")
        print("🟦 Squares   → BLUE (optimized for 3,433 samples)")
        print("=" * 70)
        print("📊 Based on real data analysis:")
        print("   • Min area: 600 (was 800)")
        print("   • Triangle area: 1000 (was 1500)")
        print("   • Triangle conf: 0.65 (was 0.7)")
        print("   • Added square aspect check")
        print("   • Added circle circularity check")
        print("=" * 70)

        # Settings - UPDATED based on analysis
        self.settings = {
            'min_area': 600,  # Lowered to catch smaller shapes (was 800)
            'max_area': 50000,
            'canny_threshold1': 70,
            'canny_threshold2': 180,
            'min_confidence': 0.65,  # Kept same
            'black_intensity': 60,
            'blur_amount': 5,
        }

        self.stats = {
            'triangles': 0,
            'circles': 0,
            'squares': 0,
            'frames': 0
        }

        self.running = True

        # Start command thread
        self.command_thread = threading.Thread(target=self.command_listener)
        self.command_thread.daemon = True
        self.command_thread.start()

    def command_listener(self):
        while self.running:
            cmd = input("\n📝 Command (q=quit, +=sens, -=sens): ").strip().lower()
            if cmd == 'q':
                self.running = False
                break
            elif cmd == '+':
                self.settings['min_confidence'] = max(0.4, self.settings['min_confidence'] - 0.05)
                print(f"🔧 MORE sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif cmd == '-':
                self.settings['min_confidence'] = min(0.95, self.settings['min_confidence'] + 0.05)
                print(f"🔧 LESS sensitive (conf: {self.settings['min_confidence']:.2f})")

    def preprocess(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)
        edges = cv2.Canny(blurred, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])
        _, black_mask = cv2.threshold(blurred, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)
        return cv2.bitwise_or(edges, black_mask)

    def detect_all_shapes(self, frame):
        processed = self.preprocess(frame)
        contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = {'triangles': [], 'circles': [], 'squares': []}

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.settings['min_area'] or area > self.settings['max_area']:
                continue

            # Get centroid
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                continue

            # ========== TRIANGLE DETECTION ==========
            # Based on analysis of 7,648 triangles
            tri_result = self.triangle_validator.validate_contour(contour)
            if tri_result.get('is_triangle', False) and tri_result['confidence'] >= 0.65:  # Slightly lower threshold (was 0.7)
                # Extra check - reject if too small (based on analysis)
                if area < 1000:  # Lowered from 1500 based on analysis
                    continue
                    
                x, y, w, h = cv2.boundingRect(contour)
                aspect = w / h if h > 0 else 0
                
                # Reasonable proportions for triangles (from analysis)
                if 0.4 < aspect < 2.2:  # Slightly expanded based on data
                    detections['triangles'].append({
                        'contour': contour,
                        'confidence': tri_result['confidence'],
                        'type': 'triangle',
                        'id': f"tri_{cx // 30}_{cy // 30}",
                        'centroid': (cx, cy),
                        'cy': cy,
                        'area': area
                    })
                    self.stats['triangles'] += 1
                continue

            # ========== SQUARE DETECTION ==========
            # Based on analysis of 3,433 squares
            square_result = self.square_validator.validate_contour(contour)
            if square_result.get('is_square', False) and square_result['confidence'] >= self.settings['min_confidence']:
                # Additional shape check from analysis
                x, y, w, h = cv2.boundingRect(contour)
                aspect = w / h if h > 0 else 0
                
                # Squares should have aspect ratio near 1.0
                if aspect < 0.6 or aspect > 1.8:  # Filter out rectangles
                    continue
                    
                detections['squares'].append({
                    'contour': contour,
                    'confidence': square_result['confidence'],
                    'type': 'square',
                    'id': f"sq_{cx // 30}_{cy // 30}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['squares'] += 1
                continue

            # ========== CIRCLE DETECTION ==========
            # Based on analysis of 160 circles
            circle_result = self.circle_validator.validate_contour(contour)
            if circle_result.get('is_circle', False) and circle_result['confidence'] >= self.settings['min_confidence']:
                # Calculate circularity for extra check
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
                
                # From analysis: circles have circularity 0.068 ± 0.101
                if circularity < 0.15:  # Filter out non-circles
                    continue
                    
                detections['circles'].append({
                    'contour': contour,
                    'confidence': circle_result['confidence'],
                    'type': 'circle',
                    'id': f"ci_{cx // 30}_{cy // 30}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['circles'] += 1
                continue

        return detections

    def draw_detections(self, frame, detections):
        display = frame.copy()

        # Draw triangles (GREEN) - with extra visibility
        for det in detections['triangles']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 0), 2)
            cv2.putText(display, f"TRIANGLE ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw circles (YELLOW)
        for det in detections['circles']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 255), 2)
            cv2.putText(display, f"CIRCLE ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw squares (BLUE)
        for det in detections['squares']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (255, 0, 0), 2)
            cv2.putText(display, f"SQUARE ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Draw edge view in corner
        processed = self.preprocess(frame)
        edges_colored = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        edges_small = cv2.resize(edges_colored, (320, 240))
        display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

        # Show stats
        cv2.putText(display,
                    f"🔺:{len(detections['triangles'])}  ⭕:{len(detections['circles'])}  🟦:{len(detections['squares'])}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(display, f"Frame: {self.stats['frames']} | Min Area: {self.settings['min_area']}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return display

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready!")
        print("🔺 Triangles (GREEN) - Optimized with 7,648 samples")
        print("🟦 Squares (BLUE) - Optimized with 3,433 samples")
        print("⭕ Circles (YELLOW) - Optimized with 160 samples")
        print("📝 Commands: q=quit, +=more sens, -=less sens\n")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            self.stats['frames'] += 1

            # Detect all shapes
            detections = self.detect_all_shapes(frame)

            # Draw everything
            display = self.draw_detections(frame, detections)

            cv2.imshow('Ultimate Shape Detector (Improved)', display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.running = False

        print("\n" + "=" * 60)
        print("📊 SESSION SUMMARY")
        print("=" * 60)
        print(f"Frames: {self.stats['frames']}")
        print(f"🔺 Triangles detected: {self.stats['triangles']}")
        print(f"⭕ Circles detected: {self.stats['circles']}")
        print(f"🟦 Squares detected: {self.stats['squares']}")
        print("=" * 60)


if __name__ == "__main__":
    detector = UltimateShapeDetector()
    detector.run()