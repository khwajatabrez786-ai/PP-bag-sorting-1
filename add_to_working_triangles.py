"""
add_to_working_triangles.py

ADD new verified triangles to existing training data (doesn't replace)
"""

import shutil
from pathlib import Path
import os

print("=" * 60)
print("🔺 ADDING NEW TRIANGLES TO WORKING DETECTOR")
print("=" * 60)

# Source: verified triangles from our geometric verification
source_dir = Path("training_data/triangles")
if not source_dir.exists():
    print(f"❌ Source directory not found: {source_dir}")
    exit()

# Destination: your working detector's training folder
dest_dir = Path("data/labeled/triangles")
dest_dir.mkdir(parents=True, exist_ok=True)

# Count existing images
existing_images = list(dest_dir.glob("*.jpg"))
print(f"\n📊 Current training data:")
print(f"  📁 {dest_dir}")
print(f"  🔺 Existing triangles: {len(existing_images)} images")

# Get all verified triangle images
new_images = list(source_dir.glob("*.jpg"))
print(f"\n📸 New verified perspective triangles: {len(new_images)} images")

# Check for duplicates (by filename)
existing_names = {img.name for img in existing_images}
new_unique = [img for img in new_images if img.name not in existing_names]

print(f"\n🔍 Duplicate check:")
print(f"  📝 Images with same name: {len(new_images) - len(new_unique)}")
print(f"  ✨ Unique new images to add: {len(new_unique)}")

# Copy new unique images
copied = 0
skipped = 0

print(f"\n📋 Copying new images...")
for img_path in new_images:
    dest_path = dest_dir / img_path.name
    
    if dest_path.exists():
        # If file exists, add a number to make it unique
        base_name = img_path.stem
        ext = img_path.suffix
        counter = 1
        
        while dest_path.exists():
            new_name = f"{base_name}_{counter:03d}{ext}"
            dest_path = dest_dir / new_name
            counter += 1
        
        shutil.copy2(img_path, dest_path)
        copied += 1
        print(f"  ➕ {img_path.name} → {dest_path.name}")
    else:
        shutil.copy2(img_path, dest_path)
        copied += 1
    
    if copied % 500 == 0:
        print(f"  Progress: {copied}/{len(new_images)}")

print(f"\n✅ Added {copied} new perspective triangle images")
print(f"📁 Total triangles now: {len(existing_images) + copied}")

# Optional: Add squares/circles as negative examples
print("\n" + "=" * 60)
print("📝 OPTIONAL: Add negative examples?")
print("This helps the detector learn what is NOT a triangle")

response = input("\nAdd squares and circles as negative examples? (y/n): ")

if response.lower() == 'y':
    # Create non-triangles folder
    non_tri_dir = Path("data/labeled/non_triangles")
    non_tri_dir.mkdir(exist_ok=True)
    
    # Count existing non-triangles
    existing_non = list(non_tri_dir.glob("*.jpg"))
    print(f"\n📊 Current non-triangles: {len(existing_non)} images")
    
    # Add squares
    square_dir = Path("training_data/squares")
    if square_dir.exists():
        squares = list(square_dir.glob("*.jpg"))
        sq_copied = 0
        print(f"\n📋 Adding squares...")
        for sq_path in squares[:2000]:  # First 2000 squares
            dest_path = non_tri_dir / f"square_{sq_path.name}"
            if not dest_path.exists():
                shutil.copy2(sq_path, dest_path)
                sq_copied += 1
        print(f"  ✅ Added {sq_copied} squares as negative examples")
    
    # Add circles
    circle_dir = Path("training_data/circles")
    if circle_dir.exists():
        circles = list(circle_dir.glob("*.jpg"))
        ci_copied = 0
        print(f"\n📋 Adding circles...")
        for ci_path in circles:  # All circles
            dest_path = non_tri_dir / f"circle_{ci_path.name}"
            if not dest_path.exists():
                shutil.copy2(ci_path, dest_path)
                ci_copied += 1
        print(f"  ✅ Added {ci_copied} circles as negative examples")
    
    # New total
    new_non = list(non_tri_dir.glob("*.jpg"))
    print(f"\n📁 Total non-triangles now: {len(new_non)} images")

print("\n" + "=" * 60)
print("✅ UPDATE COMPLETE!")
print(f"📁 Triangles folder: {dest_dir}")
print(f"   Total triangles: {len(list(dest_dir.glob('*.jpg')))}")

if Path("data/labeled/non_triangles").exists():
    non_count = len(list(Path("data/labeled/non_triangles").glob("*.jpg")))
    print(f"📁 Non-triangles folder: data/labeled/non_triangles")
    print(f"   Total non-triangles: {non_count}")

print("\n🎯 NEXT STEP:")
print("Run your working detector's training script:")
print("  python train_triangles_simple.py")
print("  OR")
print("  python train_triangles_like_squares.py")
print("\nThis will train with:")
print(f"  🔺 {len(list(dest_dir.glob('*.jpg')))} triangles")
if Path("data/labeled/non_triangles").exists():
    print(f"  ❌ {non_count} non-triangles")
print("=" * 60)