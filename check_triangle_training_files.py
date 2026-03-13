"""
check_triangle_training_files.py

Check what triangle training files exist and peek at their content
"""

import os
from pathlib import Path

print("=" * 60)
print("🔍 CHECKING TRIANGLE TRAINING FILES")
print("=" * 60)

# Look for triangle-related Python files
triangle_files = []
for file in Path(".").glob("*triangle*.py"):
    triangle_files.append(file)
    print(f"\n📄 Found: {file.name}")

# Also check for any training files that might be used
training_files = []
for file in Path(".").glob("*train*.py"):
    if file.name not in [f.name for f in triangle_files]:
        training_files.append(file)

print(f"\n📋 Other training files:")
for file in sorted(training_files)[:10]:  # Show first 10
    print(f"  • {file.name}")

# Check the contents of key triangle training files
key_files = [
    "train_triangles_simple.py",
    "train_triangles_like_squares.py", 
    "train_triangles_final.py",
    "ml_triangle_detector.py",
    "enhanced_triangle_detector.py"
]

print("\n" + "=" * 60)
print("📝 CONTENTS OF KEY FILES:")
print("=" * 60)

for file_name in key_files:
    file_path = Path(file_name)
    if file_path.exists():
        print(f"\n--- {file_name} ---")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # Show first 20 lines or until we see the method
                for i, line in enumerate(lines[:30]):
                    if 'features' in line.lower() or 'extract' in line.lower() or 'train' in line.lower():
                        print(f"  {line.strip()}")
        except:
            print(f"  (Could not read file)")
    else:
        print(f"\n--- {file_name} not found ---")

print("\n" + "=" * 60)