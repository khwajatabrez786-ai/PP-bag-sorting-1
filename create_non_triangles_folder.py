"""
create_non_triangles_folder.py

Create a non_triangles folder with squares and circles
"""

import shutil
from pathlib import Path

print("=" * 60)
print("📁 CREATING NON-TRIANGLES FOLDER")
print("=" * 60)

# Create non_triangles directory
non_tri_dir = Path("training_data/non_triangles")
non_tri_dir.mkdir(parents=True, exist_ok=True)

# Source directories
square_dir = Path("training_data/squares")
circle_dir = Path("training_data/circles")

print(f"\n📂 Source folders:")
print(f"  Squares: {square_dir.absolute()}")
print(f"  Circles: {circle_dir.absolute()}")
print(f"\n📁 Destination: {non_tri_dir.absolute()}")

# Copy squares
copied = 0
if square_dir.exists():
    squares = list(square_dir.glob("*.jpg"))[:2000]  # First 2000 squares
    print(f"\n📋 Copying {len(squares)} squares...")
    for sq_path in squares:
        dest_path = non_tri_dir / f"square_{sq_path.name}"
        shutil.copy2(sq_path, dest_path)
        copied += 1
    print(f"  ✅ Copied {copied} squares")

# Copy circles
if circle_dir.exists():
    circles = list(circle_dir.glob("*.jpg"))[:160]  # All circles
    print(f"\n📋 Copying {len(circles)} circles...")
    for ci_path in circles:
        dest_path = non_tri_dir / f"circle_{ci_path.name}"
        shutil.copy2(ci_path, dest_path)
        copied += len(circles)
    print(f"  ✅ Copied {len(circles)} circles")

# Final count
total = len(list(non_tri_dir.glob("*.jpg")))
print(f"\n📊 Total non-triangle images: {total}")
print("=" * 60)