"""
camera_manager_minimal_fix.py
MINIMAL changes - only fixes the counting issue
Everything else EXACTLY like your working version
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
        
        # Line tracking - EXACTLY like your original working version
        self.line_position = 0.6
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
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, f"Camera {self.name}", (200, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "NO CAMERA DETECTED", (150, 250), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame
    
    def _get_shape_centroid(self, shape):
        """Extract centroid from shape data - EXACTLY like your working version"""
        if isinstance(shape, dict):
            if 'centroid' in shape:
                return shape['centroid']
            elif 'cy' in shape and 'cx' in shape:
                return (shape['cx'], shape['cy'])
        return None
    
    def _get_shape_id(self, shape, shape_type):
        """Generate unique ID for shape - EXACTLY like your working version"""
        centroid = self._get_shape_centroid(shape)
        if centroid:
            x, y = centroid
            return f"{shape_type}_{int(x/10)}_{int(y/10)}"
        return None
    
    def _count_shapes(self, shapes, shape_type, frame_height):
        """Count shapes that cross the line - EXACT logic from your working version"""
        if not shapes:
            return 0
        
        line_y = int(frame_height * self.line_position)
        count = 0
        
        for shape in shapes:
            shape_id = self._get_shape_id(shape, shape_type)
            if not shape_id:
                continue
            
            centroid = self._get_shape_centroid(shape)
            if not centroid:
                continue
            
            x, y = centroid
            
            if y <= line_y:
                if shape_id not in self.counted_ids:
                    for prev_shape in self.prev_shapes[shape_type]:
                        prev_centroid = self._get_shape_centroid(prev_shape)
                        if prev_centroid:
                            prev_y = prev_centroid[1]
                            if prev_y > line_y:
                                count += 1
                                self.counted_ids.add(shape_id)
                                print(f"✅ {shape_type} counted on {self.name}!")
                                break
        
        return count
    
    def _run(self):
        """Main camera loop - EXACTLY like your working version"""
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
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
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
                    try:
                        details = self.detector.detector.detect_all_shapes(frame)
                        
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
                        
                        # Store current shapes for next frame
                        self.prev_shapes = {
                            'triangles': details['triangles'],
                            'circles': details['circles'],
                            'squares': details['squares']
                        }
                        
                    except Exception as e:
                        print(f"Counting error: {e}")
                    
                    frame = self.detector.draw_detections(frame)
                
                cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 3)
                self._add_info_overlay(frame)
                
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                self.frame_queue.put(frame)
                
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
        h, w = frame.shape[:2]
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, f"{self.name}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"V:{self.vehicle_number}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-45), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        if self.detecting:
            status = "ON"
            status_color = (0, 255, 0)
        else:
            status = "OFF"
            status_color = (0, 0, 255)
        
        cv2.putText(frame, f"S:{status}", (10, h-25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        
        count_text = f"B1:{self.triangle_count} B2:{self.square_count} B3:{self.circle_count}"
        total_text = f"T:{self.total_count}|{self.weight}kg"
        
        text_width = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        cv2.putText(frame, count_text, (w - text_width - 10, h-25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, total_text, (w - 100, h-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    def get_frame(self):
        try:
            return self.frame_queue.get_nowait()
        except:
            return self._create_no_camera_frame()
    
    def start_detection(self):
        if self.is_connected:
            self.detecting = True
            self.prev_shapes = {'triangles': [], 'circles': [], 'squares': []}
            self.counted_ids.clear()
            print(f"▶️ Detection started on {self.name}")
            return True
        return False
    
    def stop_detection(self):
        self.detecting = False
        print(f"⏹️ Detection stopped on {self.name}")
    
    def reset_counts(self):
        self.triangle_count = 0
        self.circle_count = 0
        self.square_count = 0
        self.total_count = 0
        self.weight = 0
        self.prev_shapes = {'triangles': [], 'circles': [], 'squares': []}
        self.counted_ids.clear()
        print(f"🔄 Counts reset on {self.name}")
    
    def set_vehicle_number(self, number):
        self.vehicle_number = number
    
    def get_data(self):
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
    
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
        time.sleep(1)
        return self
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        print(f"⏹️ Camera {self.name} stopped")


def test_camera():
    """Test the camera"""
    print("\n" + "=" * 60)
    print("📷 TESTING MINIMAL FIX")
    print("=" * 60)
    
    cam = CameraThread(0, "Test Cam")
    cam.start()
    cam.start_detection()
    
    print("\n📝 Press 'q' to quit, 'r' to reset")
    
    while True:
        frame = cam.get_frame()
        if frame is not None:
            cv2.imshow('Camera Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            cam.reset_counts()
    
    cam.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_camera()