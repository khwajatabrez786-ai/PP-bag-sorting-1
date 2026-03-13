# inspect_detector.py
import cv2
import numpy as np
import ultimate_shape_detector

print("🔍 Inspecting UltimateShapeDetector...")
print("=" * 50)

# Get the class
detector_class = ultimate_shape_detector.UltimateShapeDetector
print(f"✅ Found class: {detector_class}")

# Create instance
detector = detector_class()
print(f"✅ Created instance")

# List all methods
print("\n📋 Available methods:")
methods = [m for m in dir(detector) if not m.startswith('_')]
for method in sorted(methods):
    print(f"  - {method}")

# Check for detection methods
detect_methods = [m for m in methods if 'detect' in m.lower() or 'process' in m.lower() or 'analyze' in m.lower()]
print(f"\n🎯 Possible detection methods: {detect_methods}")

# Try to understand what the detector returns
print("\n📸 Testing with a simple image...")

# Create a test image
test_img = np.zeros((480, 640, 3), dtype=np.uint8)
# Draw some shapes
cv2.rectangle(test_img, (100, 100), (200, 200), (0, 255, 0), 2)  # Square
cv2.circle(test_img, (400, 150), 50, (255, 0, 0), 2)  # Circle
pts = np.array([[300, 350], [200, 400], [400, 400]], np.int32)
cv2.polylines(test_img, [pts], True, (0, 0, 255), 2)  # Triangle

# Try each possible detection method
for method_name in detect_methods:
    try:
        print(f"\nTrying {method_name}()...")
        method = getattr(detector, method_name)

        # Try calling with different arguments
        try:
            # Try with single argument (image)
            result = method(test_img)
            print(f"  ✅ Success! Result: {result}")
            print(f"  📊 Result type: {type(result)}")

            if isinstance(result, dict):
                print(f"  📋 Keys: {list(result.keys())}")
            elif isinstance(result, (int, float)):
                print(f"  🔢 Numeric result: {result}")
            elif isinstance(result, tuple):
                print(f"  📦 Tuple length: {len(result)}")

        except TypeError:
            try:
                # Try with no arguments
                result = method()
                print(f"  ✅ Success with no args! Result: {result}")
            except:
                print(f"  ❌ Failed with both calling styles")

    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "=" * 50)
print("\n📝 Now tell me:")
print("1. Which detection method worked?")
print("2. What format does the result have?")
print("3. Can you share what you see?")