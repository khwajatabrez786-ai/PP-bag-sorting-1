# upload_triangles_batch.py
import os
import cv2
import numpy as np
import pickle
from utils.geometric_validator import GeometricTriangleValidator
from utils.data_manager import DataManager
from utils.auto_labeler import AutoLabeler

print("=" * 60)
print("🔺 BATCH UPLOAD - TRIANGLES")
print("=" * 60)

# Initialize components
validator = GeometricTriangleValidator()
data_manager = DataManager()
auto_labeler = AutoLabeler()

# Settings
min_confidence = 0.7

# Upload folder
upload_folder = "data/raw/uploaded"
if not os.path.exists(upload_folder):
    print("❌ No upload folder found")
    exit()

images = [f for f in os.listdir(upload_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]

if not images:
    print("❌ No images found in data/raw/uploaded/")
    exit()

print(f"📸 Found {len(images)} images to process")

triangles_added = 0
non_triangles_added = 0

for i, filename in enumerate(images):
    filepath = os.path.join(upload_folder, filename)
    print(f"\n  Processing {i+1}/{len(images)}: {filename}", end="")
    
    # Auto-label the image
    label, confidence, _ = auto_labeler.label_image(filepath, source='upload')
    
    img = cv2.imread(filepath)
    if img is None:
        print(f"  ❌ Could not read image")
        continue
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print(f"  ⚠️ No contours found")
        continue
        
    contour = max(contours, key=cv2.contourArea)
    
    if label == 'triangle' and confidence >= min_confidence:
        data_manager.add_triangle(filepath, contour)
        triangles_added += 1
        print(f"  ✅ TRIANGLE")
    else:
        data_manager.add_non_triangle(filepath, contour)
        non_triangles_added += 1
        print(f"  ⭕ NOT TRIANGLE")
    
    # Show progress every 10 images
    if (i + 1) % 10 == 0:
        print(f"\n  📊 Progress: {i+1}/{len(images)} - Dataset: {len(data_manager.X)} samples")

print("\n" + "=" * 60)
print("✅ BATCH UPLOAD COMPLETE:")
print(f"   Triangles added: {triangles_added}")
print(f"   Non-triangles added: {non_triangles_added}")
print(f"   Total dataset: {len(data_manager.X)} samples")
print("=" * 60)

# Ask if user wants to train now
train_now = input("\n🔄 Train model now? (y/n): ").strip().lower()
if train_now == 'y':
    print("\n" + "=" * 60)
    print("🔄 TRAINING MODEL...")
    print("=" * 60)
    
    X, y = data_manager.get_training_data()
    
    if len(X) >= 10:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model.fit(X_train, y_train)
        
        accuracy = model.score(X_test, y_test)
        print(f"✅ Model accuracy: {accuracy * 100:.2f}%")
        
        os.makedirs("models", exist_ok=True)
        with open('models/model_latest.pkl', 'wb') as f:
            pickle.dump(model, f)
        print("💾 Model saved!")
    else:
        print("❌ Need at least 10 samples to train")