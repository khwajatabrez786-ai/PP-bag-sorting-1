"""
train_triangles_with_new_data.py

Modified version that uses our training_data/triangles folder
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🔺 TRIANGLE TRAINER (USING NEW DATA)")
print("=" * 60)

# Use our verified triangles from training_data
triangle_dir = Path("training_data/triangles")
non_triangle_dir = Path("training_data/non_triangles")  # We have squares/circles here

print(f"\n📂 Looking for images in:")
print(f"  Triangles: {triangle_dir.absolute()}")
print(f"  Non-triangles: {non_triangle_dir.absolute()}")

# Get triangle images
triangle_images = list(triangle_dir.glob("*.jpg")) + list(triangle_dir.glob("*.png"))
print(f"\n📊 Found {len(triangle_images)} triangle images")

# Get non-triangle images (squares and circles)
non_triangle_images = []
if non_triangle_dir.exists():
    non_triangle_images = list(non_triangle_dir.glob("*.jpg")) + list(non_triangle_dir.glob("*.png"))
    print(f"📊 Found {len(non_triangle_images)} non-triangle images")
else:
    print("⚠️ No non-triangles folder found")

if len(triangle_images) == 0:
    print("❌ No triangle images found!")
    exit()

# Simple feature extraction
def extract_features(img_path):
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Get largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Features
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0:
            return None
        
        # Vertex count
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)
        
        # Aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        
        # Circularity
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        
        # Solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        
        return [vertices, area, perimeter, aspect_ratio, circularity, solidity]
    
    except Exception as e:
        print(f"Error with {img_path.name}: {e}")
        return None

# Extract features
print(f"\n📊 Extracting features...")
X = []
y = []

# Process triangles
print("  Processing triangles...")
for i, img_path in enumerate(triangle_images):
    features = extract_features(img_path)
    if features:
        X.append(features)
        y.append(1)  # 1 = triangle
    
    if (i + 1) % 1000 == 0:
        print(f"    Processed {i+1}/{len(triangle_images)}")

# Process non-triangles
if non_triangle_images:
    print("  Processing non-triangles...")
    for i, img_path in enumerate(non_triangle_images):
        features = extract_features(img_path)
        if features:
            X.append(features)
            y.append(0)  # 0 = non-triangle
        
        if (i + 1) % 500 == 0:
            print(f"    Processed {i+1}/{len(non_triangle_images)}")

X = np.array(X)
y = np.array(y)

print(f"\n📊 Final dataset:")
print(f"  Features shape: {X.shape}")
print(f"  Triangles: {np.sum(y == 1)}")
print(f"  Non-triangles: {np.sum(y == 0)}")

if len(X) < 100:
    print("❌ Not enough samples to train")
    exit()

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print(f"\n🎯 Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model accuracy: {accuracy:.2%}")

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-triangle', 'Triangle']))

# Feature importance
feature_names = ['vertices', 'area', 'perimeter', 'aspect_ratio', 'circularity', 'solidity']
importance = model.feature_importances_
print(f"\n📊 Feature importance:")
for name, imp in zip(feature_names, importance):
    print(f"  {name}: {imp:.4f}")

# Save model
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "triangle_model_new.pkl"
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

print(f"\n💾 Model saved to: {model_path}")
print("=" * 60)
print("\n✅ TRAINING COMPLETE!")
print("=" * 60)