"""
check_training_script.py

Find which training script your detector uses
"""

import os
import re
from pathlib import Path

print("=" * 60)
print("🔍 CHECKING TRAINING SCRIPTS")
print("=" * 60)

# List all training-related Python files
training_files = list(Path(".").glob("*train*.py"))
training_files.extend(Path(".").glob("*training*.py"))

print("\n📋 Available training scripts:")
for file in sorted(training_files):
    size = file.stat().st_size
    print(f"  • {file.name} ({size} bytes)")

# Check what's in train_triangles_simple.py
simple_file = Path("train_triangles_simple.py")
if simple_file.exists():
    print(f"\n🔍 Looking at {simple_file}...")
    with open(simple_file, 'r') as f:
        content = f.read()
        
        # Look for where it loads images
        patterns = [
            r'path.*?=.*?[\'\"](.*?)[\'\"]',
            r'os\.path\.join\([\'\"](.*?)[\'\"]',
            r'glob\([\'\"](.*?)[\'\"]'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, content)
            if matches:
                print(f"\nFound paths in script:")
                for m in matches[:5]:
                    print(f"  • {m}")
else:
    print(f"\n❌ {simple_file} not found")

# Check your working detector
detector_file = Path("ultimate_auto_triangle_detector.py")
if detector_file.exists():
    print(f"\n🔍 Looking at {detector_file}...")
    with open(detector_file, 'r') as f:
        content = f.read()
        
        # Look for dataset loading
        if 'load_dataset' in content:
            print("  • Uses load_dataset() function")
        if 'data/labeled' in content:
            print("  • References data/labeled folder")

print("\n" + "=" * 60)
print("\n📝 Let's create a simple training script that works with our data:")