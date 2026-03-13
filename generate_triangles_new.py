# generate_triangles_new.py
import cv2
import numpy as np
import os
import random
from datetime import datetime

print("=" * 60)
print("🔺 SIMPLE TRIANGLE GENERATOR")
print("=" * 60)

# Create output folder
os.makedirs("triangle_training/raw", exist_ok=True)
os.makedirs("triangle_training/labeled", exist_ok=True)

def generate_triangle(size, angle):
    """Generate a simple triangle"""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    center = (100, 100)
    
    # Create triangle points
    points = np.array([
        [center[0], center[1] - size//2],
        [center[0] - size//2, center[1] + size//2],
        [center[0] + size//2, center[1] + size//2]
    ], np.int32)
    
    # Rotate
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    points = cv2.transform(np.array([points]), M)[0]
    
    # Draw triangle
    cv2.drawContours(img, [points], 0, (0, 0, 0), 2)
    return img, points

def generate_nontriangle(shape_type, size, angle):
    """Generate non-triangle shapes"""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    center = (100, 100)
    
    if shape_type == 'square':
        # Square
        half = size // 2
        pts = np.array([
            [center[0]-half, center[1]-half],
            [center[0]+half, center[1]-half],
            [center[0]+half, center[1]+half],
            [center[0]-half, center[1]+half]
        ], np.int32)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        pts = cv2.transform(np.array([pts]), M)[0]
        cv2.drawContours(img, [pts], 0, (0, 0, 0), 2)
    
    elif shape_type == 'circle':
        # Circle
        cv2.circle(img, center, size//2, (0, 0, 0), 2)
    
    elif shape_type == 'rectangle':
        # Rectangle
        w, h = size, size//2
        pts = np.array([
            [center[0]-w//2, center[1]-h//2],
            [center[0]+w//2, center[1]-h//2],
            [center[0]+w//2, center[1]+h//2],
            [center[0]-w//2, center[1]+h//2]
        ], np.int32)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        pts = cv2.transform(np.array([pts]), M)[0]
        cv2.drawContours(img, [pts], 0, (0, 0, 0), 2)
    
    return img

print("📸 Generating triangles...")

# Generate 100 triangles
triangles_count = 0
for i in range(100):
    size = random.choice([60, 70, 80, 90, 100, 110, 120])
    angle = random.choice([0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165])
    
    img, points = generate_triangle(size, angle)
    filename = f"triangle_training/raw/triangle_{i:03d}_s{size}_a{angle}.jpg"
    cv2.imwrite(filename, img)
    triangles_count += 1
    
    if (i+1) % 10 == 0:
        print(f"  ✓ Generated {i+1} triangles")

# Generate 100 non-triangles (for training)
print("\n📸 Generating non-triangles...")
nontriangles_count = 0
for i in range(100):
    shape = random.choice(['square', 'circle', 'rectangle'])
    size = random.choice([50, 60, 70, 80, 90, 100])
    angle = random.choice([0, 30, 45, 60, 90, 120, 135])
    
    img = generate_nontriangle(shape, size, angle)
    filename = f"triangle_training/raw/nontriangle_{i:03d}_{shape}_s{size}.jpg"
    cv2.imwrite(filename, img)
    nontriangles_count += 1
    
    if (i+1) % 10 == 0:
        print(f"  ✓ Generated {i+1} non-triangles")

print("\n" + "=" * 60)
print("✅ GENERATION COMPLETE!")
print(f"   Triangles: {triangles_count}")
print(f"   Non-triangles: {nontriangles_count}")
print(f"   Total: {triangles_count + nontriangles_count} images")
print("=" * 60)
print("\n📁 Images saved to: triangle_training/raw/")