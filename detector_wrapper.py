"""
detector_wrapper.py
Wraps your UltimateShapeDetector - maintains 100% accuracy
"""

import cv2
import numpy as np
import ultimate_shape_detector
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

class ShapeDetectorWrapper:
    """Wraps your UltimateShapeDetector - maintains 100% accuracy"""
    
    def __init__(self):
        try:
            # Create detector instance
            self.detector = ultimate_shape_detector.UltimateShapeDetector()
            print("✅ UltimateShapeDetector loaded successfully")
        except Exception as e:
            print(f"❌ Error loading detector: {e}")
            self.detector = None
    
    def detect(self, frame):
        """
        Detect shapes in frame
        Returns: dict with counts
        """
        if self.detector is None:
            return {'triangles': 0, 'circles': 0, 'squares': 0}
        
        try:
            # Use your EXACT detection method
            result = self.detector.detect_all_shapes(frame)
            
            # Count shapes - just like in your test_detection_only.py
            triangle_count = len(result['triangles'])
            circle_count = len(result['circles'])
            square_count = len(result['squares'])
            
            # Print for debugging
            if triangle_count > 0 or circle_count > 0 or square_count > 0:
                print(f"Detected: Δ:{triangle_count} ○:{circle_count} □:{square_count}")
            
            return {
                'triangles': triangle_count,
                'circles': circle_count,
                'squares': square_count
            }
        except Exception as e:
            print(f"⚠️ Detection error: {e}")
            return {'triangles': 0, 'circles': 0, 'squares': 0}
    
    def draw_detections(self, frame):
        """Draw detected shapes on frame"""
        if self.detector is None:
            return frame
        
        try:
            result = self.detector.detect_all_shapes(frame)
            output = frame.copy()
            
            # Draw triangles (green)
            for triangle in result['triangles']:
                if isinstance(triangle, dict) and 'contour' in triangle:
                    cv2.drawContours(output, [triangle['contour']], -1, (0, 255, 0), 2)
                elif isinstance(triangle, np.ndarray):
                    cv2.drawContours(output, [triangle], -1, (0, 255, 0), 2)
            
            # Draw circles (yellow)
            for circle in result['circles']:
                if isinstance(circle, dict) and 'contour' in circle:
                    cv2.drawContours(output, [circle['contour']], -1, (0, 255, 255), 2)
                elif isinstance(circle, np.ndarray):
                    cv2.drawContours(output, [circle], -1, (0, 255, 255), 2)
            
            # Draw squares (blue)
            for square in result['squares']:
                if isinstance(square, dict) and 'contour' in square:
                    cv2.drawContours(output, [square['contour']], -1, (255, 0, 0), 2)
                elif isinstance(square, np.ndarray):
                    cv2.drawContours(output, [square], -1, (255, 0, 0), 2)
            
            return output
        except Exception as e:
            print(f"⚠️ Drawing error: {e}")
            return frame