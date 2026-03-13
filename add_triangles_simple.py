# add_triangles_simple.py
import os
import shutil
import cv2
import numpy as np

print("=" * 50)
print("🔺 ADDING TRIANGLES TO DATASET")
print("=" * 50)

# Create directories if they don't exist
os.makedirs("data/labeled/triangles", exist_ok=True)

# Source folder
source = "generated_triangles"
count = 0

# Copy all images
if os.path.exists(source):
    for file in os.listdir(source):
        if file.endswith('.png'):
            # Read the image
            img = cv2.imread(os.path.join(source, file))
            if img is not None:
                # Save as jpg in triangles folder
                dst = os.path.join("data/labeled/triangles", file.replace('.png', '.jpg'))
                cv2.imwrite(dst, img)
                count += 1
                print(f"  ✓ Added: {file} -> triangle")

print(f"\n✅ Added {count} triangle images to dataset")
print(f"📁 Location: data/labeled/triangles/")