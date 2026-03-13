"""
camera_manager_enhanced.py
Enhanced version with fixed shape tracking - USE THIS IF IT WORKS
Original camera_manager.py remains untouched as backup
"""

import cv2
import threading
import queue
import time
import numpy as np
from datetime import datetime
from detector_wrapper import ShapeDetectorWrapper

class EnhancedCameraThread:
    def __init__(self, camera_id, name, backend=cv2.CAP_DSHOW):
        self.camera_id = camera_id
        self.name = name
        self.backend = backend
        self.cap = None
        self.running = False
        self.detecting = False
        self.frame_queue = queue.Queue(maxsize=2)
        self.detector = ShapeDetectorWrapper()
        
        # Counters
        self.triangle_count = 0
        self.circle_count = 0
        self.square_count = 0
        self.total_count = 0
        self.weight = 0
        
        # Line tracking - FIXED
        self.line_position = 0.6  # 60% from top
        self.prev_centroids = {'triangles': [], 'circles': [], 'squares': []}
        self.counted_ids = set()
        self.frame_count = 0
        
        # Debug mode - shows counting info
        self.debug_mode = True
        
        # Vehicle info
        self.vehicle_number = ""
        self.date = datetime.now().strftime("%Y-%m-%d")
        
        # Camera status
        self.is_connected = False
        self.no_camera_frame = self._create_no_camera_frame()
        
        # Thread
        self.thread = None
    
    def _create_no_camera_frame(self):
        """Create a frame to show when no camera is detected"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, f"Camera {self.name}", (200, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "NO CAMERA DETECTED", (150, 250), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame
    
    def _get_shape_id(self, shape, shape_type):
        """Generate unique ID for shape based on position"""
        try:
            if isinstance(shape, dict):
                if 'centroid' in shape:
                    cx, cy = shape['centroid']
                elif 'cx' in shape and 'cy' in shape:
                    cx, cy = shape['cx'], shape['cy']
                else:
                    return None
            else:
                return None
            
            # Quantize position to group nearby shapes
            grid_x = int(cx / 30)
            grid_y = int(cy / 30)
            return f"{shape_type}_{grid_x}_{grid_y}"
        except:
            return None
    
    def _count_shapes(self, shapes, shape_type, frame_height):
        """Count shapes that cross the line"""
        if not shapes:
            return 0
        
        line_y = int(frame_height * self.line_position)
        count = 0
        current_centroids = []
        
        for shape in shapes:
            try:
                # Get centroid
                if isinstance(shape, dict):
                    if 'centroid' in shape:
                        cx, cy = shape['centroid']
                    elif 'cx' in shape and 'cy' in shape:
                        cx, cy = shape['cx'], shape['cy']
                    else:
                        continue
                else:
                    continue
                
                # Store current centroid
                current_centroids.append((cx, cy))
                
                # Get shape ID
                shape_id = self._get_shape_id(shape, shape_type)
                if not shape_id:
                    continue
                
                # Check if already counted
                if shape_id in self.counted_ids:
                    continue
                
                # Check if shape crossed the line
                if cy >= line_y:  # Shape is at or below the line
                    # Check previous frame to see if it was above
                    for prev_cx, prev_cy in self.prev_centroids[shape_type]:
                        if prev_cy < line_y:  # Was above line
                            # Check if it's the same shape (close enough)
                            distance = np.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
                            if distance < 60:  # Same shape if within 60 pixels
                                count += 1
                                self.counted_ids.add(shape_id)
                                if self.debug_mode:
                                    print(f"✅ {self.name}: {shape_type} counted! Total now: {self._get_current_count(shape_type) + 1}")
                                break
                
            except Exception as e:
                if self.debug_mode:
                    print(f"Error counting {shape_type}: {e}")
                continue
        
        # Store current centroids for next frame
        self.prev_centroids[shape_type] = current_centroids
        
        return count
    
    def _get_current_count(self, shape_type):
        """Get current count for a shape type"""
        if shape_type == 'triangles':
            return self.triangle_count
        elif shape_type == 'squares':
            return self.square_count
        elif shape_type == 'circles':
            return self.circle_count
        return 0
    
    def _run(self):
        """Main camera loop"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id, self.backend)
            
            if not self.cap.isOpened():
                print(f"⚠️ Camera {self.name} could not be opened")
                self.is_connected = False
                while self.running:
                    try:
                        self.frame_queue.put(self._create_no_camera_frame())
                    except:
                        pass
                    time.sleep(0.03)
                return
            
            self.is_connected = True
            print(f"✅ Camera {self.name} connected")
            
            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    self.frame_queue.put(self._create_no_camera_frame())
                    time.sleep(0.03)
                    continue
                
                h, w = frame.shape[:2]
                line_y = int(h * self.line_position)
                
                if self.detecting:
                    try:
                        # Get detailed results
                        details = self.detector.detector.detect_all_shapes(frame)
                        
                        # Show what's detected (every 30 frames to avoid spam)
                        if self.frame_count % 30 == 0 and self.debug_mode:
                            tri = len(details['triangles'])
                            sq = len(details['squares'])
                            circ = len(details['circles'])
                            if tri > 0 or sq > 0 or circ > 0:
                                print(f"📊 {self.name} sees: T:{tri} S:{sq} C:{circ}")
                        
                        # Count triangles
                        if details['triangles']:
                            tri_count = self._count_shapes(details['triangles'], 'triangles', h)
                            self.triangle_count += tri_count
                        
                        # Count circles
                        if details['circles']:
                            circ_count = self._count_shapes(details['circles'], 'circles', h)
                            self.circle_count += circ_count
                        
                        # Count squares
                        if details['squares']:
                            sq_count = self._count_shapes(details['squares'], 'squares', h)
                            self.square_count += sq_count
                        
                        # Update totals
                        self.total_count = self.triangle_count + self.circle_count + self.square_count
                        self.weight = self.total_count * 60
                        
                    except Exception as e:
                        if self.debug_mode:
                            print(f"Counting error: {e}")
                    
                    # Draw detections
                    frame = self.detector.draw_detections(frame)
                
                # Draw horizontal line
                cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 3)
                
                # Add info overlay
                self._add_info_overlay(frame)
                
                # Store frame
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                self.frame_queue.put(frame)
                
                self.frame_count += 1
                
                # Clean up counted_ids occasionally
                if self.frame_count % 300 == 0:
                    old_count = len(self.counted_ids)
                    self.counted_ids.clear()
                    if self.debug_mode and old_count > 0:
                        print(f"🧹 Cleaned {old_count} tracked IDs for {self.name}")
                
                time.sleep(0.01)
                
        except Exception as e:
            print(f"❌ Camera {self.name} error: {e}")
        finally:
            if self.cap:
                self.cap.release()
    
    def _add_info_overlay(self, frame):
        """Add camera info overlay"""
        h, w = frame.shape[:2]
        
        # Top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Camera info
        cv2.putText(frame, f"{self.name} V:{self.vehicle_number}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Bottom bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-40), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Status
        status = "ON" if self.detecting else "OFF"
        status_color = (0, 255, 0) if self.detecting else (0, 0, 255)
        cv2.putText(frame, f"S:{status}", (10, h-15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        
        # Counts
        count_text = f"T:{self.triangle_count} S:{self.square_count} C:{self.circle_count}"
        total_text = f"Total:{self.total_count}|{self.weight}kg"
        
        text_width = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        cv2.putText(frame, count_text, (w - text_width - 10, h-25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, total_text, (w - 120, h-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    def get_frame(self):
        """Get latest frame"""
        try:
            return self.frame_queue.get_nowait()
        except:
            return self._create_no_camera_frame()
    
    def start_detection(self):
        """Start counting shapes"""
        if self.is_connected:
            self.detecting = True
            self.prev_centroids = {'triangles': [], 'circles': [], 'squares': []}
            self.counted_ids.clear()
            print(f"▶️ Detection started on {self.name}")
            return True
        return False
    
    def stop_detection(self):
        """Stop counting shapes"""
        self.detecting = False
        print(f"⏹️ Detection stopped on {self.name}")
    
    def reset_counts(self):
        """Reset all counters"""
        self.triangle_count = 0
        self.circle_count = 0
        self.square_count = 0
        self.total_count = 0
        self.weight = 0
        self.prev_centroids = {'triangles': [], 'circles': [], 'squares': []}
        self.counted_ids.clear()
        print(f"🔄 Counts reset on {self.name}")
    
    def set_vehicle_number(self, number):
        """Set vehicle number"""
        self.vehicle_number = number
    
    def get_data(self):
        """Get current data for logging"""
        return {
            'camera': self.name,
            'date': self.date,
            'vehicle': self.vehicle_number,
            'triangles': self.triangle_count,
            'circles': self.circle_count,
            'squares': self.square_count,
            'total': self.total_count,
            'weight': self.weight,
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'connected': self.is_connected
        }
    
    def stop(self):
        """Stop camera thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        print(f"⏹️ Camera {self.name} stopped")


# Test function to run this camera independently
def test_single_camera():
    """Test a single camera with this enhanced version"""
    print("\n" + "=" * 60)
    print("📷 TESTING ENHANCED CAMERA")
    print("=" * 60)
    
    cam = EnhancedCameraThread(0, "Test Cam")
    cam.debug_mode = True
    cam.running = True
    cam.thread = threading.Thread(target=cam._run)
    cam.thread.daemon = True
    cam.thread.start()
    cam.start_detection()
    
    print("\n📝 Press 'q' to quit, 'r' to reset")
    
    while True:
        frame = cam.get_frame()
        if frame is not None:
            cv2.imshow('Enhanced Camera Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            cam.reset_counts()
    
    cam.running = False
    if cam.thread:
        cam.thread.join(timeout=1.0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_single_camera()