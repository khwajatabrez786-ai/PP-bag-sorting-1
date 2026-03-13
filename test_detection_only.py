# test_detection_only.py
import cv2
import numpy as np
import ultimate_shape_detector
import glob
import os

print("🔍 Testing shape detection on sample images...")
print("=" * 50)

# Initialize detector
detector = ultimate_shape_detector.UltimateShapeDetector()
print("✅ Detector initialized")

# Try to find any existing images in your project
image_files = []
for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
    image_files.extend(glob.glob(f"**/{ext}", recursive=True))

if image_files:
    print(f"\n📸 Found {len(image_files)} images")
    # Test first 3 images
    for img_path in image_files[:3]:
        print(f"\nTesting: {img_path}")
        img = cv2.imread(img_path)
        if img is not None:
            print(f"  Image shape: {img.shape}")

            # Use the correct detection method
            try:
                result = detector.detect_all_shapes(img)
                print(f"  ✅ Detection result: {result}")

                # Count shapes
                triangle_count = len(result['triangles'])
                circle_count = len(result['circles'])
                square_count = len(result['squares'])

                print(f"  📊 Counts - Triangles: {triangle_count}, Circles: {circle_count}, Squares: {square_count}")

            except Exception as e:
                print(f"  ❌ Error: {e}")
else:
    print("\n📸 No images found. Creating test image...")

    # Create a test image with shapes
    test_img = np.zeros((500, 500, 3), dtype=np.uint8)

    # Draw shapes with different colors
    # Square (blue)
    cv2.rectangle(test_img, (50, 50), (150, 150), (255, 0, 0), 2)
    cv2.putText(test_img, "Square", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # Circle (yellow)
    cv2.circle(test_img, (300, 100), 50, (0, 255, 255), 2)
    cv2.putText(test_img, "Circle", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Triangle (green)
    pts = np.array([[200, 350], [100, 400], [300, 400]], np.int32)
    cv2.polylines(test_img, [pts], True, (0, 255, 0), 2)
    cv2.putText(test_img, "Triangle", (150, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Save the test image
    cv2.imwrite('test_shapes.jpg', test_img)
    print("✅ Created test_shapes.jpg")

    # Try detection
    try:
        result = detector.detect_all_shapes(test_img)
        print(f"\n🎯 Detection result: {result}")

        # Count shapes
        triangle_count = len(result['triangles'])
        circle_count = len(result['circles'])
        square_count = len(result['squares'])

        print(f"📊 Counts - Triangles: {triangle_count}, Circles: {circle_count}, Squares: {square_count}")

    except Exception as e:
        print(f"❌ Detection error: {e}")

print("\n" + "=" * 50)
print("\n✅ Test complete!")