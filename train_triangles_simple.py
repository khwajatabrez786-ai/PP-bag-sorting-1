# train_triangles_simple.py
import cv2
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import glob

print("=" * 60)
print("🔺 SIMPLE TRIANGLE TRAINER")
print("=" * 60)

# Features and labels
X = []
y = []

def extract_features(img):
    """Extract simple features from image"""
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Threshold
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Get largest contour
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    
    if area < 500:  # Too small
        return None
    
    # Approximate polygon
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    vertices = len(approx)
    
    # Get bounding rect
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
    
    # Return features
    return [area, vertices, aspect_ratio, w, h]

print("📂 Loading training images...")

# Load triangles
triangle_files = glob.glob("triangle_training/raw/triangle_*.jpg")
for file in triangle_files:
    img = cv2.imread(file)
    if img is not None:
        features = extract_features(img)
        if features:
            X.append(features)
            y.append(1)  # 1 = triangle
            print(f"  ✓ Loaded triangle: {os.path.basename(file)}")

# Load non-triangles
nontriangle_files = glob.glob("triangle_training/raw/nontriangle_*.jpg")
for file in nontriangle_files:
    img = cv2.imread(file)
    if img is not None:
        features = extract_features(img)
        if features:
            X.append(features)
            y.append(0)  # 0 = not triangle
            print(f"  ✓ Loaded non-triangle: {os.path.basename(file)}")

print(f"\n📊 Total samples: {len(X)}")
print(f"   Triangles: {sum(y)}")
print(f"   Non-triangles: {len(y) - sum(y)}")

if len(X) < 10:
    print("❌ Need more samples to train")
    exit()

# Train model
print("\n🎯 Training model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print(f"✅ Model accuracy: {accuracy * 100:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)
with open('models/triangle_model_simple.pkl', 'wb') as f:
    pickle.dump(model, f)

print("💾 Model saved to: models/triangle_model_simple.pkl")

# Test on a few samples
print("\n🔍 Testing on sample images:")
for i in range(min(5, len(X_test))):
    pred = model.predict([X_test[i]])[0]
    actual = y_test[i]
    result = "✅ CORRECT" if pred == actual else "❌ WRONG"
    print(f"  Sample {i+1}: Predicted {pred} (1=triangle), Actual {actual} - {result}")