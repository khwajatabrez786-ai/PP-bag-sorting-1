"""
train_circles_fixed.py
Train circle detector using ALL circles (original 160 + new 1000)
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
print("⚪ CIRCLE DETECTOR TRAINER (FIXED - USING ALL 1160 CIRCLES)")
print("=" * 60)

# Define paths - NOW USING data/labeled/circles where we added new images
circle_dir = Path("data/labeled/circles")
non_circle_dir = Path("data/labeled/non_circles")

# Create non-circles folder if it doesn't exist
non_circle_dir.mkdir(exist_ok=True)

print(f"\n📂 Looking for images...")
print(f"  Circles: {circle_dir.absolute()}")
print(f"  Non-circles: {non_circle_dir.absolute()}")

# Get ALL circle images (original 160 + new 1000)
circle_images = list(circle_dir.glob("*.jpg")) + list(circle_dir.glob("*.png"))
print(f"\n📊 Found {len(circle_images)} circle images")

# For non-circles, use triangles and squares
triangle_dir = Path("data/labeled/triangles")
square_dir = Path("data/labeled/squares")

non_circle_images = []
if triangle_dir.exists():
    triangles = list(triangle_dir.glob("*.jpg"))[:3000]  # First 3000 triangles
    non_circle_images.extend(triangles)
    print(f"  Added {len(triangles)} triangles as non-circles")

if square_dir.exists():
    squares = list(square_dir.glob("*.jpg"))[:3000]  # First 3000 squares
    non_circle_images.extend(squares)
    print(f"  Added {len(squares)} squares as non-circles")

print(f"\n📊 Total non-circles: {len(non_circle_images)}")

if len(circle_images) == 0:
    print("❌ No circle images found!")
    exit()

# Function to extract features
def extract_features(image_path):
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Get largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Basic features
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
        
        # Circularity (very important for circles!)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        
        # Solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        
        # Extent
        rect_area = w * h
        extent = area / (rect_area + 1e-6)
        
        return [vertices, area, perimeter, aspect_ratio, circularity, solidity, extent]
    
    except Exception as e:
        print(f"Error processing {image_path.name}: {e}")
        return None

# Extract features for circles
print(f"\n📊 Extracting features from {len(circle_images)} circles...")
X_circles = []
for i, img_path in enumerate(circle_images):
    features = extract_features(img_path)
    if features:
        X_circles.append(features)
    
    if (i + 1) % 200 == 0:
        print(f"  Processed {i+1}/{len(circle_images)}")

# Extract features for non-circles
print(f"\n📊 Extracting features from {len(non_circle_images)} non-circles...")
X_non = []
for i, img_path in enumerate(non_circle_images):
    features = extract_features(img_path)
    if features:
        X_non.append(features)
    
    if (i + 1) % 500 == 0:
        print(f"  Processed {i+1}/{len(non_circle_images)}")

# Create dataset
X = np.array(X_circles + X_non)
y = np.array([1] * len(X_circles) + [0] * len(X_non))  # 1 = circle, 0 = non-circle

print(f"\n📊 Final dataset:")
print(f"  Features shape: {X.shape}")
print(f"  Circles: {np.sum(y == 1)}")
print(f"  Non-circles: {np.sum(y == 0)}")

if len(X) < 100:
    print("❌ Not enough samples to train")
    exit()

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
print(f"\n🎯 Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model accuracy: {accuracy:.2%}")

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-circle', 'Circle']))

# Feature importance
feature_names = ['vertices', 'area', 'perimeter', 'aspect_ratio', 'circularity', 'solidity', 'extent']
importance = model.feature_importances_
print(f"\n📊 Feature importance:")
for name, imp in zip(feature_names, importance):
    print(f"  {name}: {imp:.4f}")

# Save model
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "circle_model_1160.pkl"
with open(model_path, 'wb') as f:
    pickle.dump({
        'model': model,
        'feature_names': feature_names,
        'accuracy': accuracy,
        'num_circles': len(X_circles),
        'num_non_circles': len(X_non)
    }, f)

print(f"\n💾 Model saved to: {model_path}")

# Also save as the main model if you want to replace it
replace = input("\nReplace main circle model? (y/n): ")
if replace.lower() == 'y':
    main_path = model_dir / "circle_model.pkl"
    with open(main_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'feature_names': feature_names,
            'accuracy': accuracy,
            'num_circles': len(X_circles),
            'num_non_circles': len(X_non)
        }, f)
    print(f"✅ Replaced main model: {main_path}")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)