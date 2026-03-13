"""
data_logger.py
Handles saving detection data to text files
"""

import os
from datetime import datetime

class DataLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        self.current_file = None
        self.current_session_data = []
        self._ensure_log_dir()
        
    def _ensure_log_dir(self):
        """Create log directory if it doesn't exist"""
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            print(f"📁 Created log directory: {self.log_dir}")
    
    def _get_session_filename(self):
        """Generate filename for current session"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.log_dir, f"session_{timestamp}.txt")
    
    def start_new_session(self):
        """Start a new logging session"""
        self.current_file = self._get_session_filename()
        self.current_session_data = []
        
        # Write header with UTF-8 encoding
        with open(self.current_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"PP BAG COUNTER TOLAGAON - SESSION LOG\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            # Use simple ASCII characters instead of Greek letters
            f.write(f"{'Camera':<10} {'Vehicle':<15} {'Tri':<8} {'Cir':<8} {'Squ':<8} {'Total':<8} {'Weight(kg)':<10} {'Time':<10}\n")
            f.write("-" * 80 + "\n")
        
        print(f"📝 New log session started: {self.current_file}")
        return self.current_file
    
    def log_data(self, camera_data):
        """Log data from a single camera"""
        if not self.current_file:
            self.start_new_session()
        
        self.current_session_data.append(camera_data)
        
        # Write to file with UTF-8 encoding
        with open(self.current_file, 'a', encoding='utf-8') as f:
            line = (f"{camera_data['camera']:<10} "
                   f"{camera_data['vehicle']:<15} "
                   f"{camera_data['triangles']:<8} "
                   f"{camera_data['circles']:<8} "
                   f"{camera_data['squares']:<8} "
                   f"{camera_data['total']:<8} "
                   f"{camera_data['weight']:<10} "
                   f"{camera_data['timestamp']:<10}\n")
            f.write(line)
    
    def save_session(self, finalize=False):
        """Save all session data and optionally finalize"""
        if not self.current_file:
            return
        
        with open(self.current_file, 'a', encoding='utf-8') as f:
            f.write("\n" + "=" * 80 + "\n")
            
            # Calculate totals
            if self.current_session_data:
                total_tri = sum(d['triangles'] for d in self.current_session_data)
                total_cir = sum(d['circles'] for d in self.current_session_data)
                total_squ = sum(d['squares'] for d in self.current_session_data)
                total_all = sum(d['total'] for d in self.current_session_data)
                total_weight = sum(d['weight'] for d in self.current_session_data)
                
                f.write(f"\nSESSION TOTALS:\n")
                f.write(f"Total Triangles: {total_tri}\n")
                f.write(f"Total Circles: {total_cir}\n")
                f.write(f"Total Squares: {total_squ}\n")
                f.write(f"Total Bags: {total_all}\n")
                f.write(f"Total Weight: {total_weight} kg\n")
            
            if finalize:
                f.write(f"\nSession ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")
        
        if finalize:
            print(f"💾 Session saved and finalized: {self.current_file}")
    
    def export_all_cameras(self, all_cameras_data):
        """Export data from all cameras at once"""
        filename = os.path.join(self.log_dir, f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"PP BAG COUNTER TOLAGAON - CAMERA SNAPSHOT\n")
            f.write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            for data in all_cameras_data:
                f.write(f"Camera: {data['camera']}\n")
                f.write(f"  Vehicle: {data['vehicle']}\n")
                f.write(f"  Connected: {'Yes' if data['connected'] else 'No'}\n")
                if data['connected']:
                    f.write(f"  Triangles: {data['triangles']}\n")
                    f.write(f"  Circles: {data['circles']}\n")
                    f.write(f"  Squares: {data['squares']}\n")
                    f.write(f"  Total Bags: {data['total']}\n")
                    f.write(f"  Total Weight: {data['weight']} kg\n")
                else:
                    f.write(f"  Status: NO CAMERA\n")
                f.write("-" * 40 + "\n")
        
        print(f"📸 Snapshot saved: {filename}")
        return filename