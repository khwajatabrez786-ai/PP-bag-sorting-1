# test_simple.py
import cv2
import numpy as np
import importlib
import sys

print("🔍 Testing your shape detectors...")
print("=" * 50)

# List all Python files in current directory to see what we have
import os

print("\n📂 Python files in current directory:")
py_files = [f for f in os.listdir('.') if f.endswith('.py')]
for f in py_files:
    print(f"  - {f}")

print("\n" + "=" * 50)

# Try to import and test each detector
detectors_to_test = [
    'ultimate_shape_detector',
    'ultimate_auto_square_detector',
    'ultimate_auto_circle_detector',
    'ultimate_auto_triangle_detector',
    'ultimate_shape_detector_v2',
    'ultimate_shape_detector_with_counter'
]

working_detector = None

for detector_name in detectors_to_test:
    try:
        print(f"\n📡 Testing: {detector_name}")
        print("-" * 30)

        # Try to import the module
        module = importlib.import_module(detector_name)
        print(f"✅ Successfully imported {detector_name}")

        # Look for classes in the module
        classes_found = []
        for attr_name in dir(module):
            if attr_name[0].isupper():  # Class names start with capital
                classes_found.append(attr_name)

        if classes_found:
            print(f"📦 Classes found: {', '.join(classes_found)}")

            # Try to instantiate the first class
            first_class = classes_found[0]
            detector_class = getattr(module, first_class)
            detector = detector_class()
            print(f"✅ Created instance of {first_class}")
            working_detector = (detector_name, first_class, detector)

            # Try to find detection method
            methods = dir(detector)
            detect_methods = [m for m in methods if 'detect' in m.lower() or 'process' in m.lower()]
            if detect_methods:
                print(f"🔧 Detection methods: {', '.join(detect_methods[:5])}")

            break
        else:
            print(f"⚠️ No classes found in {detector_name}")

    except ImportError as e:
        print(f"❌ Could not import {detector_name}: {e}")
    except Exception as e:
        print(f"❌ Error with {detector_name}: {e}")

print("\n" + "=" * 50)

if working_detector:
    detector_name, class_name, detector = working_detector
    print(f"\n🎯 USING: {detector_name}.{class_name}")

    # Create a test image with shapes
    print("\n📸 Creating test image with shapes...")
    test_img = np.zeros((500, 500, 3), dtype=np.uint8)

    # Draw a square
    cv2.rectangle(test_img, (50, 50), (150, 150), (0, 255, 0), 2)
    cv2.putText(test_img, "Square", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Draw a circle
    cv2.circle(test_img, (300, 100), 50, (255, 0, 0), 2)
    cv2.putText(test_img, "Circle", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # Draw a triangle
    pts = np.array([[200, 350], [100, 400], [300, 400]], np.int32)
    cv2.polylines(test_img, [pts], True, (0, 0, 255), 2)
    cv2.putText(test_img, "Triangle", (150, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Save and show test image
    cv2.imwrite('test_shapes.jpg', test_img)
    print("✅ Test image saved as 'test_shapes.jpg'")

    # Try to detect shapes
    print("\n🔄 Attempting detection...")
    try:
        # Try different possible method names
        if hasattr(detector, 'detect'):
            result = detector.detect(test_img)
            method_used = 'detect'
        elif hasattr(detector, 'detect_shapes'):
            result = detector.detect_shapes(test_img)
            method_used = 'detect_shapes'
        elif hasattr(detector, 'process_frame'):
            result = detector.process_frame(test_img)
            method_used = 'process_frame'
        elif hasattr(detector, 'analyze'):
            result = detector.analyze(test_img)
            method_used = 'analyze'
        else:
            # Try to call the object directly
            result = detector(test_img)
            method_used = '__call__'

        print(f"✅ Detection successful using '{method_used}'")
        print(f"📊 Results: {result}")

        # Try to understand the result format
        if isinstance(result, dict):
            print("\n📋 Result keys:", list(result.keys()))
            if 'squares' in result or 'square' in result:
                print("✓ Contains square count")
            if 'circles' in result or 'circle' in result:
                print("✓ Contains circle count")
            if 'triangles' in result or 'triangle' in result:
                print("✓ Contains triangle count")

    except Exception as e:
        print(f"❌ Detection failed: {e}")
        import traceback

        traceback.print_exc()

    # Quick webcam test
    print("\n📹 Testing webcam (press 'q' to quit, or it will run for 3 seconds)...")
    cap = cv2.VideoCapture(0)

    if cap.isOpened():
        import time

        start_time = time.time()
        frame_count = 0

        while time.time() - start_time < 3:  # Test for 3 seconds
            ret, frame = cap.read()
            if ret:
                frame_count += 1
                try:
                    # Use the same method that worked
                    if method_used == 'detect':
                        result = detector.detect(frame)
                    elif method_used == 'detect_shapes':
                        result = detector.detect_shapes(frame)
                    elif method_used == 'process_frame':
                        result = detector.process_frame(frame)
                    elif method_used == 'analyze':
                        result = detector.analyze(frame)
                    else:
                        result = detector(frame)

                    if frame_count % 10 == 0:  # Print every 10th frame
                        print(f"Frame {frame_count}: {result}")

                except Exception as e:
                    pass  # Skip errors during quick test

        cap.release()
        print(f"✅ Webcam test complete - processed {frame_count} frames")
    else:
        print("❌ Could not open webcam")

    print("\n" + "=" * 50)
    print("✅ TEST COMPLETE!")
    print("\n📝 Please tell me:")
    print("1. Which detector was successfully loaded?")
    print("2. What were the detection results?")
    print("3. Did the webcam test work?")

else:
    print("\n❌ No working detector found!")
    print("\nPlease check:")
    print("1. Are you in the correct directory?")
    print("2. Do your detector files have any dependencies?")
    print("3. Share the list of Python files shown above")

print("\n" + "=" * 50)