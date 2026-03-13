# train_triangles_like_squares.py
import os
import cv2
import numpy as np
import shutil
from pathlib import Path

print("=" * 60)
print("🔺 TRIANGLE TRAINING - LIKE SQUARES METHOD")
print("=" * 60)

# Create necessary directories
os.makedirs("data/labeled/triangles", exist_ok=True)
os.makedirs("data/labeled/not_triangles", exist_ok=True)
os.makedirs("data/raw/uploaded", exist_ok=True)

# Source folder
source = "generated_triangles"
count = 0

# Copy all triangle images to raw/uploaded first (like squares do)
if os.path.exists(source):
    print(f"\n📤 Copying images to raw/uploaded...")
    for file in os.listdir(source):
        if file.endswith('.png'):
            src = os.path.join(source, file)
            dst = os.path.join("data/raw/uploaded", file.replace('.png', '.jpg'))
            img = cv2.imread(src)
            if img is not None:
                cv2.imwrite(dst, img)
                count += 1
                print(f"  ✓ Copied: {file}")

print(f"\n✅ Copied {count} images to data/raw/uploaded/")

# Now run the triangle detector with 'ug' command
print(f"\n🔄 Running triangle detector with 'ug' command...")
print(f"📝 This will auto-label and add all images to dataset")
print(f"⚠️ When prompted, type 'ug' and press Enter")
print("\n" + "=" * 60)

# This will start the detector - you'll need to type 'ug' manually
os.system("python ultimate_auto_triangle_detector.py")