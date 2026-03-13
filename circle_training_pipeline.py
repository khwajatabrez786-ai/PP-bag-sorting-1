"""
circle_training_pipeline.py
Complete pipeline to generate 1000 circles and retrain
"""

import cv2
import numpy as np
import math
import random
import shutil
from pathlib import Path
from tqdm import tqdm
import subprocess
import sys

print("=" * 60)
print("⚪ CIRCLE TRAINING PIPELINE")
print("=" * 60)

# ============================================
# STEP 1: Generate 1000 new circles
# ============================================
print("\n📸 STEP 1: Generating 1000 new circles...")

# Create output directory
new_circles_dir = Path("training_data/circles_new_1000")
new_circles_dir.mkdir(parents=True, exist_ok=True)

# Image settings
image_size = (400, 400)
bg_color = 255
circle_color = 0

def create_circle_points(center, radius, num_points=100):
    """Create points around a circle"""
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append([x, y])
    return np.array(points, dtype=np.int32)

def apply_perspective(points, angle, persp_type):
    """Apply perspective distortion"""
    if angle == 0:
        return points
    
    factor = math.tan(math.radians(angle)) * 0.3
    center_x = np.mean(points[:, 0])
    center_y = np.mean(points[:, 1])
    warped = points.copy()
    
    if persp_type == 'tilt_horizontal':
        for i, (x, y) in enumerate(points):
            offset = (x - center_x) * factor
            warped[i, 1] = y + offset
    elif persp_type == 'tilt_vertical':
        for i, (x, y) in enumerate(points):
            offset = (y - center_y) * factor
            warped[i, 0] = x + offset
    elif persp_type == 'tilt_diagonal':
        for i, (x, y) in enumerate(points):
            offset_x = (y - center_y) * factor * 0.7
            offset_y = (x - center_x) * factor * 0.7
            warped[i, 0] = x + offset_x
            warped[i, 1] = y + offset_y
    elif persp_type == 'corner_view':
        for i, (x, y) in enumerate(points):
            dist = math.sqrt((x - center_x)**2 + (y - center_y)**2)
            scale = 1 + (dist / 200) * factor
            warped[i, 0] = center_x + (x - center_x) * scale
            warped[i, 1] = center_y + (y - center_y) * scale
    else:  # side_view
        for i, (x, y) in enumerate(points):
            offset = (x - center_x) * factor * 0.5
            warped[i, 0] = x + offset
            warped[i, 1] = y + offset
    
    return warped.astype(np.int32)

# Generate 1000 circles
perspective_types = ['tilt_horizontal', 'tilt_vertical', 'tilt_diagonal', 'corner_view', 'side_view']

for i in tqdm(range(1000), desc="Generating circles"):
    # Random parameters
    size = random.randint(30, 250)
    perspective_angle = random.randint(0, 40)
    persp_type = random.choice(perspective_types)
    
    # Create canvas
    canvas = np.ones((*image_size, 3), dtype=np.uint8) * bg_color
    center = (image_size[0]//2, image_size[1]//2)
    radius = size // 2
    
    if perspective_angle > 0:
        # Create distorted circle
        points = create_circle_points(center, radius)
        points = apply_perspective(points, perspective_angle, persp_type)
        
        # Draw the distorted circle
        for j in range(len(points)-1):
            cv2.line(canvas, tuple(points[j]), tuple(points[j+1]), circle_color, 2)
        cv2.line(canvas, tuple(points[-1]), tuple(points[0]), circle_color, 2)
    else:
        # Draw perfect circle
        cv2.circle(canvas, center, radius, circle_color, 2)
    
    # Save image
    filename = f"circle_{i:04d}_s{size}_p{perspective_angle}_{persp_type}.jpg"
    cv2.imwrite(str(new_circles_dir / filename), canvas)

print(f"✅ Generated 1000 circles in: {new_circles_dir}")

# ============================================
# STEP 2: Add to existing training folders
# ============================================
print("\n📋 STEP 2: Adding to training folders...")

# Destination folders
dest_triangles = Path("data/labeled/triangles")
dest_squares = Path("data/labeled/squares")
dest_circles = Path("data/labeled/circles")
dest_non_triangles = Path("data/labeled/non_triangles")
dest_non_squares = Path("data/labeled/non_squares")
dest_non_circles = Path("data/labeled/non_circles")

# Create all folders
for folder in [dest_triangles, dest_squares, dest_circles, 
               dest_non_triangles, dest_non_squares, dest_non_circles]:
    folder.mkdir(parents=True, exist_ok=True)

# Add circles to circles folder
circles_added = 0
for img_path in new_circles_dir.glob("*.jpg"):
    dest = dest_circles / img_path.name
    if not dest.exists():
        shutil.copy2(img_path, dest)
        circles_added += 1

print(f"  ✅ Added {circles_added} circles to: {dest_circles}")

# Add circles as non-triangles (for triangle detector)
non_tri_added = 0
for img_path in new_circles_dir.glob("*.jpg"):
    dest = dest_non_triangles / f"circle_{img_path.name}"
    if not dest.exists():
        shutil.copy2(img_path, dest)
        non_tri_added += 1

print(f"  ✅ Added {non_tri_added} circles as non-triangles")

# Add circles as non-squares (for square detector)
non_sq_added = 0
for img_path in new_circles_dir.glob("*.jpg"):
    dest = dest_non_squares / f"circle_{img_path.name}"
    if not dest.exists():
        shutil.copy2(img_path, dest)
        non_sq_added += 1

print(f"  ✅ Added {non_sq_added} circles as non-squares")

# ============================================
# STEP 3: Show final counts
# ============================================
print("\n📊 STEP 3: Final counts:")

tri_count = len(list(dest_triangles.glob("*.jpg")))
sq_count = len(list(dest_squares.glob("*.jpg")))
circ_count = len(list(dest_circles.glob("*.jpg")))
non_tri_count = len(list(dest_non_triangles.glob("*.jpg")))

print(f"  🔺 Triangles: {tri_count}")
print(f"  ⬛ Squares: {sq_count}")
print(f"  ⚪ Circles: {circ_count}")
print(f"  ❌ Non-triangles: {non_tri_count}")

# ============================================
# STEP 4: Offer to retrain
# ============================================
print("\n🎯 STEP 4: Retrain models?")

# Look for available training scripts
training_scripts = []
for script in Path(".").glob("*train*.py"):
    if 'circle' in script.name.lower():
        training_scripts.append(script)

if training_scripts:
    print("\nAvailable training scripts:")
    for i, script in enumerate(training_scripts):
        print(f"  {i+1}. {script.name}")

response = input("\nRun training now? (y/n): ")
if response.lower() == 'y':
    if training_scripts:
        # Use the first circle training script found
        script_to_run = training_scripts[0]
        print(f"\n🚀 Running: {script_to_run}")
        subprocess.run([sys.executable, str(script_to_run)])
    else:
        print("❌ No circle training script found")
        print("You may need to run: python train_circles.py")

print("\n" + "=" * 60)
print("✅ PIPELINE COMPLETE!")
print("=" * 60)