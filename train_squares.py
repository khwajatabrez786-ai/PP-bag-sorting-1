"""
train_squares.py

Train a square detector using our verified square images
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
print("⬛ SQUARE DETECTOR TRAINER")
print("=" * 60)

# Define paths
square_dir = Path("training_data/squares")
non_square_dir = Path("training_data/non_squares")  # We'll create this

# Create non-squares folder if it doesn't exist
non_square_dir.mkdir(exist_ok=True)

print(f"\n📂 Looking for images...")
print(f"  Squares: {square_dir.absolute()}")
print(f"  Non-squares: {non_square_dir.absolute()}")

# Get square images
square_images = list(square_dir.glob("*.jpg")) + list(square_dir.glob("*.png"))
print(f"\n📊 Found {len(square_images)} square images")

# For non-squares, use triangles and circles
triangle_dir = Path("training_data/triangles")
circle_dir = Path("training_data/circles")

non_square_images = []
if triangle_dir.exists():
    triangles = list(triangle_dir.glob("*.jpg"))[:2000]  # First 2000 triangles
    non_square_images.extend(triangles)
    print(f"  Added {len(triangles)} triangles as non-squares")

if circle_dir.exists():
    circles = list(circle_dir.glob("*.jpg"))[:160]  # All circles
    non_square_images.extend(circles)
    print(f"  Added {len(circles)} circles as non-squares")

print(f"\n📊 Total non-squares: {len(non_square_images)}")

if len(square_images) == 0:
    print("❌ No square images found!")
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
        
        # Circularity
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

# Extract features for squares
print(f"\n📊 Extracting features from squares...")
X_squares = []
for i, img_path in enumerate(square_images):
    features = extract_features(img_path)
    if features:
        X_squares.append(features)
    
    if (i + 1) % 1000 == 0:
        print(f"  Processed {i+1}/{len(square_images)}")

# Extract features for non-squares
print(f"\n📊 Extracting features from non-squares...")
X_non = []
for i, img_path in enumerate(non_square_images):
    features = extract_features(img_path)
    if features:
        X_non.append(features)
    
    if (i + 1) % 500 == 0:
        print(f"  Processed {i+1}/{len(non_square_images)}")

# Create dataset
X = np.array(X_squares + X_non)
y = np.array([1] * len(X_squares) + [0] * len(X_non))  # 1 = square, 0 = non-square

print(f"\n📊 Final dataset:")
print(f"  Features shape: {X.shape}")
print(f"  Squares: {np.sum(y == 1)}")
print(f"  Non-squares: {np.sum(y == 0)}")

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
print(classification_report(y_test, y_pred, target_names=['Non-square', 'Square']))

# Feature importance
feature_names = ['vertices', 'area', 'perimeter', 'aspect_ratio', 'circularity', 'solidity', 'extent']
importance = model.feature_importances_
print(f"\n📊 Feature importance:")
for name, imp in zip(feature_names, importance):
    print(f"  {name}: {imp:.4f}")

# Save model
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "square_model.pkl"
with open(model_path, 'wb') as f:
    pickle.dump({
        'model': model,
        'feature_names': feature_names,
        'accuracy': accuracy
    }, f)

print(f"\n💾 Model saved to: {model_path}")
print("=" * 60)
