import cv2
import psutil
import subprocess
import os

print("Checking if camera is in use by another app...")

# List common apps that might use camera
camera_apps = [
    "Camera.exe",
    "Microsoft.Photos.exe",
    "chrome.exe",
    "firefox.exe",
    "zoom.exe",
    "teams.exe",
    "skype.exe",
    "whatsapp.exe",
    "slack.exe"
]

print("\nRunning processes that might use camera:")
found = False
for proc in psutil.process_iter(['name', 'pid']):
    try:
        proc_name = proc.info['name'].lower()
        for app in camera_apps:
            if app.lower() in proc_name:
                print(f"  ❌ {proc.info['name']} (PID: {proc.info['pid']}) - MAY BE USING CAMERA")
                found = True
    except:
        pass

if not found:
    print("  ✅ No obvious camera-using apps found")

print("\nTry closing any camera apps (Camera, Zoom, Teams, Browsers) and run again")