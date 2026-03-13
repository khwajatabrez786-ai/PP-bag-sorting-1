"""
main_app.py
Main application for 8-Camera PP Bag Counter Tolagaon
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
from datetime import datetime
import os
import subprocess

from camera_manager import CameraThread
from data_logger import DataLogger

class MultiCameraApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PP Bag Counter Tolagaon - 8 Camera System")
        self.root.geometry("1600x900")
        self.root.configure(bg='#2b2b2b')
        
        # Configure grid weights for resizing
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # Initialize data logger
        self.logger = DataLogger()
        
        # Initialize cameras
        self.cameras = []
        self.camera_frames = []
        self.camera_labels = []
        self.camera_vars = {}  # For vehicle numbers
        self.camera_controls = {}  # For control widgets
        self.camera_cells = {}  # Store cell frames for expansion
        self.camera_vehicle_buttons = {}  # Store vehicle set buttons
        
        # Fullscreen mode variables
        self.fullscreen_mode = False
        self.fullscreen_camera_id = None
        self.fullscreen_window = None
        self.fullscreen_label = None
        self.fullscreen_frame = None
        self.fullscreen_controls = {}  # Store fullscreen control buttons
        
        # Create UI
        self.create_top_control_panel()
        self.create_camera_grid()
        self.create_bottom_status_bar()
        
        # Start cameras (8 cameras: IDs 0-7)
        self.start_cameras()
        
        # Start update loop
        self.update_frames()
        
        # Start new log session
        self.logger.start_new_session()
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def create_top_control_panel(self):
        """Create the top control panel with global controls"""
        top_frame = tk.Frame(self.root, bg='#3c3c3c', height=60)
        top_frame.grid(row=0, column=0, sticky='ew', padx=5, pady=5)
        top_frame.grid_columnconfigure(5, weight=1)
        
        # Title
        title = tk.Label(top_frame, text="PP BAG COUNTER TOLAGAON", 
                        font=('Arial', 16, 'bold'), 
                        fg='#ffd700', bg='#3c3c3c')
        title.grid(row=0, column=0, padx=10, pady=5)
        
        # Date
        self.date_label = tk.Label(top_frame, 
                                   text=f"Date: {datetime.now().strftime('%Y-%m-%d')}",
                                   font=('Arial', 9), fg='white', bg='#3c3c3c')
        self.date_label.grid(row=0, column=1, padx=10)
        
        # Global Controls
        tk.Label(top_frame, text="Global Vehicle:", 
                font=('Arial', 8), fg='white', bg='#3c3c3c').grid(row=0, column=2, padx=5)
        self.global_vehicle_entry = tk.Entry(top_frame, width=10)
        self.global_vehicle_entry.grid(row=0, column=3, padx=5)
        
        tk.Button(top_frame, text="Set All", 
                 command=self.set_all_vehicles,
                 bg='#4a90e2', fg='white', font=('Arial', 8), width=6).grid(row=0, column=4, padx=5)
        
        # Global Control Buttons
        btn_frame = tk.Frame(top_frame, bg='#3c3c3c')
        btn_frame.grid(row=0, column=5, padx=10)
        
        tk.Button(btn_frame, text="▶ Start All", 
                 command=self.start_all_detection,
                 bg='#28a745', fg='white', width=8, font=('Arial', 8, 'bold')).pack(side=tk.LEFT, padx=2)
        
        tk.Button(btn_frame, text="⏹ Stop All", 
                 command=self.stop_all_detection,
                 bg='#dc3545', fg='white', width=8, font=('Arial', 8, 'bold')).pack(side=tk.LEFT, padx=2)
        
        tk.Button(btn_frame, text="🔄 Reset All", 
                 command=self.reset_all_counts,
                 bg='#ffc107', fg='black', width=8, font=('Arial', 8, 'bold')).pack(side=tk.LEFT, padx=2)
        
        tk.Button(btn_frame, text="💾 Save", 
                 command=self.save_snapshot,
                 bg='#17a2b8', fg='white', width=5, font=('Arial', 8)).pack(side=tk.LEFT, padx=2)
        
        # Add Exit Fullscreen button (hidden by default)
        self.exit_fullscreen_btn = tk.Button(btn_frame, text="✕ Exit", 
                                            command=self.exit_fullscreen,
                                            bg='#dc3545', fg='white', width=6, 
                                            font=('Arial', 8, 'bold'))
        self.exit_fullscreen_btn.pack(side=tk.LEFT, padx=2)
        self.exit_fullscreen_btn.pack_forget()  # Hide initially
    
    def create_camera_grid(self):
        """Create 2x4 grid for 8 cameras with rectangular cells"""
        grid_frame = tk.Frame(self.root, bg='#2b2b2b')
        grid_frame.grid(row=1, column=0, sticky='nsew', padx=5, pady=5)
        
        # Configure grid for 2 rows, 4 columns with rectangular proportions
        for i in range(2):
            grid_frame.grid_rowconfigure(i, weight=1, uniform='row')
        for i in range(4):
            grid_frame.grid_columnconfigure(i, weight=1, uniform='col')
        
        # Create 8 camera cells
        for i in range(8):
            row = i // 4
            col = i % 4
            self.create_camera_cell(grid_frame, i, row, col)
    
    def create_camera_cell(self, parent, cam_id, row, col):
        """Create individual camera cell with rectangular video area"""
        # Main frame for camera
        cell_frame = tk.Frame(parent, bg='#1e1e1e', relief=tk.RAISED, bd=2)
        cell_frame.grid(row=row, column=col, padx=3, pady=3, sticky='nsew')
        
        # Store cell frame for later use
        self.camera_cells[cam_id] = cell_frame
        
        # ========== TOP CONTROL BAR ==========
        control_bar = tk.Frame(cell_frame, bg='#2a2a2a', height=35)
        control_bar.pack(fill=tk.X, side=tk.TOP)
        control_bar.pack_propagate(False)
        
        # Camera name (left)
        cam_name = f"Cam {cam_id+1}"
        tk.Label(control_bar, text=cam_name, font=('Arial', 9, 'bold'),
                fg='#ffd700', bg='#2a2a2a').pack(side=tk.LEFT, padx=3)
        
        # Vehicle number entry
        tk.Label(control_bar, text="Veh:", fg='white', bg='#2a2a2a',
                font=('Arial', 7)).pack(side=tk.LEFT, padx=(5, 1))
        
        vehicle_var = tk.StringVar()
        vehicle_entry = tk.Entry(control_bar, textvariable=vehicle_var, width=6, font=('Arial', 7))
        vehicle_entry.pack(side=tk.LEFT, padx=1)
        
        # Store vehicle variable
        self.camera_vars[cam_id] = vehicle_var
        
        # Set button for this camera
        set_btn = tk.Button(control_bar, text="Set", 
                           command=lambda c=cam_id: self.set_camera_vehicle(c),
                           bg='#4a90e2', fg='white', font=('Arial', 7), width=3)
        set_btn.pack(side=tk.LEFT, padx=2)
        self.camera_vehicle_buttons[cam_id] = set_btn
        
        # Control buttons
        start_btn = tk.Button(control_bar, text="▶", 
                             command=lambda c=cam_id: self.start_camera_detection(c),
                             bg='#28a745', fg='white', font=('Arial', 7, 'bold'), width=2)
        start_btn.pack(side=tk.LEFT, padx=1)
        
        stop_btn = tk.Button(control_bar, text="⏹", 
                            command=lambda c=cam_id: self.stop_camera_detection(c),
                            bg='#dc3545', fg='white', font=('Arial', 7, 'bold'), width=2)
        stop_btn.pack(side=tk.LEFT, padx=1)
        
        reset_btn = tk.Button(control_bar, text="↺", 
                             command=lambda c=cam_id: self.reset_camera_count(c),
                             bg='#ffc107', fg='black', font=('Arial', 7, 'bold'), width=2)
        reset_btn.pack(side=tk.LEFT, padx=1)
        
        # Stats label (right side)
        stats_label = tk.Label(control_bar, text="B1:0 B2:0 B3:0", 
                               fg='white', bg='#2a2a2a', font=('Arial', 7, 'bold'))
        stats_label.pack(side=tk.RIGHT, padx=3)
        
        # Store controls for this camera
        self.camera_controls[cam_id] = {
            'start': start_btn,
            'stop': stop_btn,
            'reset': reset_btn,
            'stats': stats_label,
            'vehicle_var': vehicle_var,
            'set_btn': set_btn
        }
        
        # ========== RECTANGULAR VIDEO DISPLAY AREA ==========
        # Using 4:3 aspect ratio for rectangular view (wider than tall)
        video_frame = tk.Frame(cell_frame, bg='black', width=380, height=240)
        video_frame.pack(expand=True, fill=tk.BOTH, padx=3, pady=3)
        video_frame.pack_propagate(False)
        
        video_label = tk.Label(video_frame, bg='black')
        video_label.pack(fill=tk.BOTH, expand=True)
        
        # Bind double-click event for expansion
        video_label.bind("<Double-Button-1>", lambda e, c=cam_id: self.expand_camera(c))
        video_frame.bind("<Double-Button-1>", lambda e, c=cam_id: self.expand_camera(c))
        
        self.camera_labels.append(video_label)
    
    def create_bottom_status_bar(self):
        """Create bottom status bar"""
        status_frame = tk.Frame(self.root, bg='#3c3c3c', height=22)
        status_frame.grid(row=2, column=0, sticky='ew', padx=5, pady=2)
        status_frame.grid_columnconfigure(0, weight=1)
        
        self.status_label = tk.Label(status_frame, 
                                     text="System Ready | 8 Cameras | B1:Triangle B2:Square B3:Circle",
                                     fg='white', bg='#3c3c3c', anchor='w', font=('Arial', 7))
        self.status_label.pack(side=tk.LEFT, padx=5)
        
        self.time_label = tk.Label(status_frame,
                                   text=datetime.now().strftime('%H:%M:%S'),
                                   fg='white', bg='#3c3c3c', font=('Arial', 7))
        self.time_label.pack(side=tk.RIGHT, padx=5)
    
    def start_cameras(self):
        """Initialize and start all 8 camera threads"""
        camera_configs = [
            (0, "Cam1"),
            (1, "Cam2"),
            (2, "Cam3"),
            (3, "Cam4"),
            (4, "Cam5"),
            (5, "Cam6"),
            (6, "Cam7"),
            (7, "Cam8"),
        ]
        
        for cam_id, name in camera_configs:
            camera = CameraThread(cam_id, name, backend=cv2.CAP_DSHOW)
            camera.start()
            self.cameras.append(camera)
            time.sleep(0.1)
    
    def set_camera_vehicle(self, cam_id):
        """Set vehicle number for a specific camera"""
        if cam_id < len(self.cameras):
            vehicle = self.camera_vars[cam_id].get()
            self.cameras[cam_id].set_vehicle_number(vehicle)
            self.status_label.configure(text=f"🚗 Vehicle #{vehicle} set for Camera {cam_id+1}")
    
    def expand_camera(self, cam_id):
        """Expand camera to fullscreen with rectangular view"""
        if self.fullscreen_mode:
            return
        
        print(f"Expanding camera {cam_id+1} to fullscreen...")
        self.fullscreen_mode = True
        self.fullscreen_camera_id = cam_id
        
        # Hide the main grid
        for i in range(8):
            if i in self.camera_cells:
                try:
                    self.camera_cells[i].grid_remove()
                except:
                    pass
        
        # Hide regular top panel buttons except exit
        self.exit_fullscreen_btn.pack(side=tk.LEFT, padx=2)
        
        # Create fullscreen frame
        self.fullscreen_frame = tk.Frame(self.root, bg='black')
        self.fullscreen_frame.grid(row=1, column=0, sticky='nsew', padx=0, pady=0)
        
        # ========== FULLSCREEN CONTROL BAR ==========
        control_bar = tk.Frame(self.fullscreen_frame, bg='#2a2a2a', height=60)
        control_bar.pack(fill=tk.X, side=tk.TOP)
        control_bar.pack_propagate(False)
        
        # Camera name
        cam_name = f"Camera {cam_id+1}"
        tk.Label(control_bar, text=cam_name, font=('Arial', 14, 'bold'),
                fg='#ffd700', bg='#2a2a2a').pack(side=tk.LEFT, padx=15)
        
        # Vehicle number entry
        tk.Label(control_bar, text="Vehicle #:", fg='white', bg='#2a2a2a',
                font=('Arial', 10)).pack(side=tk.LEFT, padx=(15, 5))
        
        vehicle_var = tk.StringVar()
        vehicle_var.set(self.camera_vars[cam_id].get())
        vehicle_entry = tk.Entry(control_bar, textvariable=vehicle_var, width=12, font=('Arial', 10))
        vehicle_entry.pack(side=tk.LEFT, padx=5)
        
        # Set button
        set_btn = tk.Button(control_bar, text="Set Vehicle", 
                           command=lambda: self.set_fullscreen_vehicle(cam_id, vehicle_var),
                           bg='#4a90e2', fg='white', font=('Arial', 10), width=12)
        set_btn.pack(side=tk.LEFT, padx=5)
        
        # Control buttons
        tk.Button(control_bar, text="▶ Start", 
                 command=lambda: self.start_camera_detection(cam_id),
                 bg='#28a745', fg='white', font=('Arial', 10, 'bold'), width=8).pack(side=tk.LEFT, padx=3)
        
        tk.Button(control_bar, text="⏹ Stop", 
                 command=lambda: self.stop_camera_detection(cam_id),
                 bg='#dc3545', fg='white', font=('Arial', 10, 'bold'), width=8).pack(side=tk.LEFT, padx=3)
        
        tk.Button(control_bar, text="↺ Reset", 
                 command=lambda: self.reset_camera_count(cam_id),
                 bg='#ffc107', fg='black', font=('Arial', 10, 'bold'), width=8).pack(side=tk.LEFT, padx=3)
        
        # Stats display
        stats_frame = tk.Frame(control_bar, bg='#2a2a2a')
        stats_frame.pack(side=tk.RIGHT, padx=15)
        
        self.fullscreen_stats = tk.Label(stats_frame, text="B1:0 B2:0 B3:0 | Total:0 | 0kg", 
                                         fg='white', bg='#2a2a2a', font=('Arial', 12, 'bold'))
        self.fullscreen_stats.pack()
        
        # ========== RECTANGULAR FULLSCREEN VIDEO AREA ==========
        # Create a frame that will maintain aspect ratio
        video_container = tk.Frame(self.fullscreen_frame, bg='black')
        video_container.pack(fill=tk.BOTH, expand=True)
        
        # Create a frame that will hold the video centered
        self.fullscreen_video_frame = tk.Frame(video_container, bg='black')
        self.fullscreen_video_frame.pack(expand=True)
        
        self.fullscreen_label = tk.Label(self.fullscreen_video_frame, bg='black')
        self.fullscreen_label.pack()
        
        # Bind double-click to exit fullscreen
        self.fullscreen_label.bind("<Double-Button-1>", lambda e: self.exit_fullscreen())
        video_container.bind("<Double-Button-1>", lambda e: self.exit_fullscreen())
        self.fullscreen_video_frame.bind("<Double-Button-1>", lambda e: self.exit_fullscreen())
        
        # Update status
        self.status_label.config(text=f"🔍 Fullscreen - Camera {cam_id+1} (Rectangular View)")
        
        self.root.update_idletasks()
        self.root.update()
    
    def set_fullscreen_vehicle(self, cam_id, vehicle_var):
        """Set vehicle number from fullscreen"""
        vehicle = vehicle_var.get()
        self.camera_vars[cam_id].set(vehicle)
        self.cameras[cam_id].set_vehicle_number(vehicle)
        self.status_label.configure(text=f"🚗 Vehicle #{vehicle} set for Camera {cam_id+1}")
    
    def exit_fullscreen(self):
        """Exit fullscreen mode and restore grid"""
        if not self.fullscreen_mode:
            return
        
        print("Exiting fullscreen mode...")
        self.fullscreen_mode = False
        self.fullscreen_camera_id = None
        self.fullscreen_stats = None
        self.fullscreen_video_frame = None
        
        # Destroy fullscreen frame
        if hasattr(self, 'fullscreen_frame') and self.fullscreen_frame:
            try:
                self.fullscreen_frame.destroy()
            except:
                pass
            self.fullscreen_frame = None
            self.fullscreen_label = None
        
        # Show the grid again
        for i in range(8):
            if i in self.camera_cells:
                try:
                    self.camera_cells[i].grid()
                except:
                    pass
        
        # Hide exit fullscreen button
        try:
            self.exit_fullscreen_btn.pack_forget()
        except:
            pass
        
        # Update status
        try:
            self.status_label.config(text="System Ready | 8 Cameras | B1:Triangle B2:Square B3:Circle")
        except:
            pass
        
        self.root.update_idletasks()
        self.root.update()
    
    def update_frames(self):
        """Update all camera frames in the UI"""
        try:
            # Update main grid cameras
            if not self.fullscreen_mode:
                for i, camera in enumerate(self.cameras):
                    if i < len(self.camera_labels):
                        frame = camera.get_frame()
                        
                        if frame is not None:
                            try:
                                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                img = Image.fromarray(frame_rgb)
                                
                                # Resize to rectangular aspect ratio
                                img = img.resize((380, 240), Image.Resampling.LANCZOS)
                                imgtk = ImageTk.PhotoImage(image=img)
                                
                                self.camera_labels[i].imgtk = imgtk
                                self.camera_labels[i].configure(image=imgtk)
                            except Exception as e:
                                print(f"Display error camera {i}: {e}")
                            
                            try:
                                data = camera.get_data()
                                stats_text = f"B1:{data['triangles']} B2:{data['squares']} B3:{data['circles']}"
                                if not data['connected']:
                                    stats_text = "OFFLINE"
                                self.camera_controls[i]['stats'].configure(text=stats_text)
                            except Exception as e:
                                print(f"Stats error camera {i}: {e}")
            
            # Update fullscreen camera with rectangular view
            elif self.fullscreen_mode and self.fullscreen_label is not None:
                if self.fullscreen_camera_id is not None and self.fullscreen_camera_id < len(self.cameras):
                    camera = self.cameras[self.fullscreen_camera_id]
                    frame = camera.get_frame()
                    
                    if frame is not None:
                        try:
                            if self.fullscreen_frame and self.fullscreen_video_frame:
                                # Get container dimensions
                                container_width = self.fullscreen_frame.winfo_width()
                                container_height = self.fullscreen_frame.winfo_height() - 60  # Subtract control bar height
                                
                                if container_width > 1 and container_height > 1:
                                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                    img = Image.fromarray(frame_rgb)
                                    
                                    # Calculate dimensions to maintain aspect ratio
                                    img_ratio = img.width / img.height
                                    target_ratio = container_width / container_height
                                    
                                    if img_ratio > target_ratio:
                                        # Image is wider, fit to width
                                        new_width = container_width
                                        new_height = int(container_width / img_ratio)
                                    else:
                                        # Image is taller, fit to height
                                        new_height = container_height
                                        new_width = int(container_height * img_ratio)
                                    
                                    # Ensure we don't exceed container
                                    if new_width > container_width:
                                        new_width = container_width
                                        new_height = int(container_width / img_ratio)
                                    if new_height > container_height:
                                        new_height = container_height
                                        new_width = int(container_height * img_ratio)
                                    
                                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                                    imgtk = ImageTk.PhotoImage(image=img)
                                    
                                    self.fullscreen_label.imgtk = imgtk
                                    self.fullscreen_label.configure(image=imgtk)
                                    
                                    # Update fullscreen stats
                                    if hasattr(self, 'fullscreen_stats') and self.fullscreen_stats:
                                        data = camera.get_data()
                                        stats_text = f"B1:{data['triangles']} B2:{data['squares']} B3:{data['circles']} | Total:{data['total']} | {data['weight']}kg"
                                        self.fullscreen_stats.config(text=stats_text)
                        except Exception as e:
                            print(f"Fullscreen error: {e}")
            
            # Update time
            try:
                self.time_label.configure(text=datetime.now().strftime('%H:%M:%S'))
            except:
                pass
            
        except Exception as e:
            print(f"Update error: {e}")
        
        try:
            self.root.after(30, self.update_frames)
        except:
            pass
    
    def start_camera_detection(self, cam_id):
        """Start detection for a specific camera"""
        if cam_id < len(self.cameras):
            if self.cameras[cam_id].start_detection():
                self.status_label.configure(text=f"▶ Detection started on Camera {cam_id+1}")
            else:
                messagebox.showwarning("Camera Error", f"Camera {cam_id+1} is not connected!")
    
    def stop_camera_detection(self, cam_id):
        """Stop detection for a specific camera and save data"""
        if cam_id < len(self.cameras):
            # Get data before stopping
            data = self.cameras[cam_id].get_data()
            
            # Save to text file with vehicle and date info
            self.save_camera_data(cam_id, data)
            
            # Stop detection
            self.cameras[cam_id].stop_detection()
            
            # Log to main logger
            self.logger.log_data(data)
            
            self.status_label.configure(text=f"⏹ Detection stopped on Camera {cam_id+1} - Data saved")
    
    def reset_camera_count(self, cam_id):
        """Reset counter for a specific camera and save data before reset"""
        if cam_id < len(self.cameras):
            # Get data before reset
            data = self.cameras[cam_id].get_data()
            
            # Save to text file with vehicle and date info
            self.save_camera_data(cam_id, data)
            
            # Log to main logger
            self.logger.log_data(data)
            
            # Reset counts
            self.cameras[cam_id].reset_counts()
            
            self.status_label.configure(text=f"🔄 Counts reset on Camera {cam_id+1} - Data saved")
    
    def save_camera_data(self, cam_id, data):
        """Save camera data to a text file with vehicle and date info"""
        # Create data directory if it doesn't exist
        data_dir = "camera_data"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
        # Generate filename with camera, vehicle, date and time
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        vehicle = data['vehicle'] if data['vehicle'] else "NoVeh"
        filename = f"{data_dir}/Cam{cam_id+1}_{vehicle}_{timestamp}.txt"
        
        # Write data to file
        with open(filename, 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("PP BAG COUNTER TOLAGAON - CAMERA DATA\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Camera: {data['camera']}\n")
            f.write(f"Date: {data['date']}\n")
            f.write(f"Time: {data['timestamp']}\n")
            f.write(f"Vehicle Number: {data['vehicle']}\n")
            f.write("-" * 30 + "\n")
            f.write(f"B1 (Triangles): {data['triangles']}\n")
            f.write(f"B2 (Squares): {data['squares']}\n")
            f.write(f"B3 (Circles): {data['circles']}\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Bags: {data['total']}\n")
            f.write(f"Total Weight: {data['weight']} kg\n")
            f.write("=" * 50 + "\n")
            f.write(f"Data saved at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        print(f"✅ Data saved: {filename}")
        return filename
    
    def start_all_detection(self):
        """Start detection on all cameras"""
        for i, camera in enumerate(self.cameras):
            camera.start_detection()
        self.status_label.configure(text="▶ Detection started on ALL cameras")
    
    def stop_all_detection(self):
        """Stop detection on all cameras and save data"""
        all_data = []
        for i, camera in enumerate(self.cameras):
            # Get data before stopping
            data = camera.get_data()
            
            # Save individual camera data
            self.save_camera_data(i, data)
            
            # Stop detection
            camera.stop_detection()
            
            # Add to list for main logger
            all_data.append(data)
            self.logger.log_data(data)
        
        self.logger.save_session()
        self.status_label.configure(text="⏹ Detection stopped on ALL cameras - Data saved")
    
    def reset_all_counts(self):
        """Reset counters on all cameras and save data before reset"""
        for i, camera in enumerate(self.cameras):
            # Get data before reset
            data = camera.get_data()
            
            # Save individual camera data
            self.save_camera_data(i, data)
            
            # Log to main logger
            self.logger.log_data(data)
            
            # Reset counts
            camera.reset_counts()
        
        self.status_label.configure(text="🔄 All counters reset - Data saved")
    
    def set_all_vehicles(self):
        """Set vehicle number for all cameras"""
        vehicle = self.global_vehicle_entry.get()
        if vehicle:
            for i, camera in enumerate(self.cameras):
                camera.set_vehicle_number(vehicle)
                self.camera_vars[i].set(vehicle)
            self.status_label.configure(text=f"🚗 Vehicle #{vehicle} set for ALL cameras")
    
    def save_snapshot(self):
        """Save snapshot of all camera data"""
        all_data = [cam.get_data() for cam in self.cameras]
        filename = self.logger.export_all_cameras(all_data)
        
        # Also save individual camera files
        for i, data in enumerate(all_data):
            self.save_camera_data(i, data)
        
        self.status_label.configure(text=f"📸 Snapshot saved: {filename}")
    
    def view_logs(self):
        """Open logs folder"""
        log_path = os.path.abspath("logs")
        data_path = os.path.abspath("camera_data")
        
        # Open both folders if they exist
        if os.path.exists(log_path):
            subprocess.Popen(f'explorer "{log_path}"')
        
        if os.path.exists(data_path):
            subprocess.Popen(f'explorer "{data_path}"')
        
        self.status_label.configure(text=f"📁 Opening logs and data folders")
    
    def on_closing(self):
        """Handle application closing - save all data before exit"""
        print("\n🛑 Shutting down PP Bag Counter Tolagaon...")
        
        # Save data for all cameras before closing
        for i, camera in enumerate(self.cameras):
            try:
                data = camera.get_data()
                if data['total'] > 0:  # Only save if there are counts
                    self.save_camera_data(i, data)
                    self.logger.log_data(data)
            except:
                pass
        
        # Stop all cameras
        for camera in self.cameras:
            try:
                camera.stop()
            except:
                pass
        
        # Final save
        try:
            self.logger.save_session(finalize=True)
        except:
            pass
        
        try:
            self.root.destroy()
        except:
            pass
        
        import os
        os._exit(0)

def main():
    root = tk.Tk()
    app = MultiCameraApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()