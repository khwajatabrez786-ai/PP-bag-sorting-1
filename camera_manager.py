"""
camera_manager.py
Manages multiple camera threads for 8-camera system with line crossing detection
"""

import cv2
import threading
import queue
import time
import numpy as np
from datetime import datetime
from detector_wrapper import ShapeDetectorWrapper

class CameraThread:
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
        
        # Line tracking - EXACTLY like webpage1
        self.line_position = 0.6  # 60% from top
        self.prev_shapes = {'triangles': [], 'circles': [], 'squares': []}
        self.counted_ids = set()
        self.frame_count = 0
        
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
        cv2.putText(frame, "Check connection", (200, 300), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
        return frame
    
    def start(self):
        """Start camera thread"""
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
        print(f"📷 Camera {self.name} thread started")
    
    def _get_shape_centroid(self, shape):
        """Extract centroid from shape data - EXACTLY like webpage1"""
        if isinstance(shape, dict):
            if 'centroid' in shape:
                return shape['centroid']
            elif 'cy' in shape and 'cx' in shape:
                return (shape['cx'], shape['cy'])
        return None
    
    def _get_shape_id(self, shape, shape_type):
        """Generate unique ID for shape - EXACTLY like webpage1"""
        centroid = self._get_shape_centroid(shape)
        if centroid:
            x, y = centroid
            # Create ID based on position and type
            return f"{shape_type}_{int(x/10)}_{int(y/10)}"
        return None
    
    def _count_shapes(self, shapes, shape_type, frame_height):
        """Count shapes that cross the line - EXACT logic from webpage1"""
        if not shapes:
            return 0
        
        line_y = int(frame_height * self.line_position)
        count = 0
        
        for shape in shapes:
            # Get shape ID
            shape_id = self._get_shape_id(shape, shape_type)
            if not shape_id:
                continue
            
            # Get centroid
            centroid = self._get_shape_centroid(shape)
            if not centroid:
                continue
            
            x, y = centroid
            
            # Check if shape crossed the line
            if y <= line_y:  # Shape is below or at the line
                if shape_id not in self.counted_ids:
                    # Check if it was above in previous frame
                    for prev_shape in self.prev_shapes[shape_type]:
                        prev_centroid = self._get_shape_centroid(prev_shape)
                        if prev_centroid:
                            prev_y = prev_centroid[1]
                            if prev_y > line_y:  # Was above, now below - it crossed!
                                count += 1
                                self.counted_ids.add(shape_id)
                                print(f"✅ {shape_type} counted on {self.name}!")
                                break
        
        return count
    
    def _run(self):
        """Main camera loop"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id, self.backend)
            
            if not self.cap.isOpened():
                print(f"⚠️ Camera {self.name} (ID: {self.camera_id}) could not be opened")
                self.is_connected = False
                while self.running:
                    try:
                        self.frame_queue.put(self._create_no_camera_frame())
                    except:
                        pass
                    time.sleep(0.03)
                return
            
            self.is_connected = True
            print(f"✅ Camera {self.name} connected successfully")
            
            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Warm up camera
            for _ in range(5):
                self.cap.read()
                time.sleep(0.1)
            
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    self.frame_queue.put(self._create_no_camera_frame())
                    time.sleep(0.03)
                    continue
                
                h, w = frame.shape[:2]
                line_y = int(h * self.line_position)
                
                if self.detecting:
                    # Get detailed results for counting
                    try:
                        details = self.detector.detector.detect_all_shapes(frame)
                        
                        # Count triangles
                        if 'triangles' in details and details['triangles']:
                            tri_count = self._count_shapes(details['triangles'], 'triangles', h)
                            self.triangle_count += tri_count
                        
                        # Count circles
                        if 'circles' in details and details['circles']:
                            circ_count = self._count_shapes(details['circles'], 'circles', h)
                            self.circle_count += circ_count
                        
                        # Count squares
                        if 'squares' in details and details['squares']:
                            sq_count = self._count_shapes(details['squares'], 'squares', h)
                            self.square_count += sq_count
                        
                        # Store current shapes for next frame comparison
                        self.prev_shapes = {
                            'triangles': details.get('triangles', []),
                            'circles': details.get('circles', []),
                            'squares': details.get('squares', [])
                        }
                        
                        # Update totals
                        total_new = tri_count + circ_count + sq_count
                        if total_new > 0:
                            self.total_count = self.triangle_count + self.circle_count + self.square_count
                            self.weight = self.total_count * 60
                            print(f"📊 +{total_new} new shapes on {self.name} | B1:{self.triangle_count} B2:{self.square_count} B3:{self.circle_count}")
                        
                    except Exception as e:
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
                
                # Clean up counted_ids occasionally to prevent memory bloat
                self.frame_count += 1
                if self.frame_count % 100 == 0:
                    self.counted_ids.clear()
                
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
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Camera name and vehicle number
        cv2.putText(frame, f"{self.name}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"V:{self.vehicle_number}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Bottom bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-45), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Status
        if self.detecting:
            status = "ON"
            status_color = (0, 255, 0)
        else:
            status = "OFF"
            status_color = (0, 0, 255)
        
        cv2.putText(frame, f"S:{status}", (10, h-25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        
        # Counts
        count_text = f"B1:{self.triangle_count} B2:{self.square_count} B3:{self.circle_count}"
        total_text = f"T:{self.total_count}|{self.weight}kg"
        
        # Position counts on the right side
        text_width = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        cv2.putText(frame, count_text, (w - text_width - 10, h-25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, total_text, (w - 100, h-10),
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
            self.prev_shapes = {'triangles': [], 'circles': [], 'squares': []}
            self.counted_ids.clear()
            print(f"🎯 Detection started on {self.name}")
            return True
        return False
    
    def stop_detection(self):
        """Stop counting shapes"""
        self.detecting = False
        print(f"⏹️ Detection stopped on {self.name}")
    
    def reset_counts(self):
        """Reset all counters but keep vehicle number"""
        self.triangle_count = 0
        self.circle_count = 0
        self.square_count = 0
        self.total_count = 0
        self.weight = 0
        self.prev_shapes = {'triangles': [], 'circles': [], 'squares': []}
        self.counted_ids.clear()
        # Vehicle number is NOT reset - it stays the same
        print(f"🔄 Counts reset on {self.name} (Vehicle #{self.vehicle_number} kept)")
    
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