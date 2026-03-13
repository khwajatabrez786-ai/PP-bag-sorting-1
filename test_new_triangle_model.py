"""
test_new_triangle_model.py

Quick test of the new triangle model
"""

import cv2
import numpy as np
import pickle
from pathlib import Path

print("=" * 60)
print("🔺 TESTING NEW TRIANGLE MODEL")
print("=" * 60)

# Load model
model_path = Path("models/triangle_model_new.pkl")
if not model_path.exists():
    print(f"❌ Model not found: {model_path}")
    exit()

with open(model_path, 'rb') as f:
    model = pickle.load(f)

print(f"✅ Model loaded: {model_path}")

# Test on a few sample images
test_dir = Path("training_data/triangles")
test_images = list(test_dir.glob("*.jpg"))[:10]  # First 10 triangles

print(f"\n📸 Testing on {len(test_images)} sample triangles:")
correct = 0

for img_path in test_images:
    # Read image
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    
    # Process
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        continue
    
    contour = max(contours, key=cv2.contourArea)
    
    # Extract features
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter == 0:
        continue
    
    epsilon = 0.02 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    vertices = len(approx)
    
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
    
    circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
    
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + 1e-6)
    
    features = np.array([[vertices, area, perimeter, aspect_ratio, circularity, solidity]])
    
    # Predict
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    
    result = "✓" if pred == 1 else "✗"
    if pred == 1:
        correct += 1
    
    print(f"  {result} {img_path.name}: Triangle prob={proba[1]:.2f}")

print(f"\n✅ Test accuracy: {correct/len(test_images)*100:.1f}%")

print("\n" + "=" * 60)
print("NEXT STEP:")
print("You can now use this model in your detector")
print("=" * 60)