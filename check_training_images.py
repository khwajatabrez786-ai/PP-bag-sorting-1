"""
check_training_images.py

Check what images we have for training
"""

import os
from pathlib import Path

print("=" * 60)
print("📸 CHECKING TRAINING IMAGES")
print("=" * 60)

# Check generated perspective shapes
gen_path = Path("generated_perspective_shapes")
if gen_path.exists():
    triangles = list(gen_path.glob("triangles/*.jpg"))
    squares = list(gen_path.glob("squares/*.jpg"))
    circles = list(gen_path.glob("circles/*.jpg"))
    
    print(f"\n📁 Generated Perspective Shapes:")
    print(f"  🔺 Triangles: {len(triangles)} images")
    print(f"  ⬛ Squares: {len(squares)} images")
    print(f"  ⚪ Circles: {len(circles)} images")

# Check training_data (verified shapes)
train_path = Path("training_data")
if train_path.exists():
    triangles_v = list(train_path.glob("triangles/*.jpg"))
    squares_v = list(train_path.glob("squares/*.jpg"))
    circles_v = list(train_path.glob("circles/*.jpg"))
    
    print(f"\n📁 Verified Training Data:")
    print(f"  🔺 Verified Triangles: {len(triangles_v)} images")
    print(f"  ⬛ Verified Squares: {len(squares_v)} images")
    print(f"  ⚪ Verified Circles: {len(circles_v)} images")

# Check where your working detector looks for images
working_path = Path("data/labeled/triangles")
if working_path.exists():
    working_images = list(working_path.glob("*.jpg"))
    print(f"\n📁 Working Detector's Training Folder:")
    print(f"  🔺 {len(working_images)} images in data/labeled/triangles/")

print("\n" + "=" * 60)