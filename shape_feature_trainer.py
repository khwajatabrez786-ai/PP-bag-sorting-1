"""
shape_feature_trainer.py

Extracts perspective-invariant features and trains ML model
Uses verified shapes from geometric_auto_labeler.py
"""

import cv2
import numpy as np
import os
import json
import pickle
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ShapeFeatureTrainer:
    def __init__(self, 
                 triangle_dir="training_data/triangles",
                 square_dir="training_data/squares",
                 circle_dir="training_data/circles",
                 unknown_dir="generated_perspective_shapes",  # Will use unknown folder
                 model_dir="models",
                 debug=False):
        
        self.triangle_dir = Path(triangle_dir)
        self.square_dir = Path(square_dir)
        self.circle_dir = Path(circle_dir)
        self.unknown_base = Path(unknown_dir)
        self.model_dir = Path(model_dir)
        self.debug = debug
        
        # Create model directory
        self.model_dir.mkdir(exist_ok=True)
        
        # Feature names for reference
        self.feature_names = [
            'vertex_count',
            'area',
            'perimeter',
            'aspect_ratio',
            'circularity',
            'solidity',
            'extent',
            'hu_moment_1', 'hu_moment_2', 'hu_moment_3', 'hu_moment_4',
            'hu_moment_5', 'hu_moment_6', 'hu_moment_7',
            'angle_mean', 'angle_std',
            'side_ratio_mean', 'side_ratio_std',
            'convexity_defects'
        ]
        
        # Label mapping
        self.labels = {
            'triangle': 0,
            'square': 1,
            'circle': 2,
            'unknown': 3  # Negative class
        }
        
        self.reverse_labels = {v: k for k, v in self.labels.items()}
        
        # Storage
        self.features = []
        self.targets = []
        self.filenames = []
        
    def extract_contour_features(self, contour):
        """
        Extract comprehensive features from contour
        
        Args:
            contour: OpenCV contour
            
        Returns:
            Feature vector
        """
        if contour is None or len(contour) < 3:
            return None
        
        features = []
        
        # 1. Basic properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0 or area == 0:
            return None
        
        # 2. Vertex count (simplified contour)
        for epsilon_factor in [0.01, 0.02, 0.03]:
            epsilon = epsilon_factor * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) >= 3:
                vertex_count = len(approx)
                break
        else:
            vertex_count = len(contour)
        
        features.append(vertex_count)
        features.append(area)
        features.append(perimeter)
        
        # 3. Aspect ratio from bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        features.append(aspect_ratio)
        
        # 4. Circularity (4π × area / perimeter²)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        features.append(circularity)
        
        # 5. Solidity (area / convex hull area)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        features.append(solidity)
        
        # 6. Extent (area / bounding rectangle area)
        rect_area = w * h
        extent = area / (rect_area + 1e-6)
        features.append(extent)
        
        # 7. Hu moments (rotation and scale invariant)
        moments = cv2.moments(contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        # Log transform to handle small values
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-6)
        features.extend(hu_moments[:7])  # Use first 7 Hu moments
        
        # 8. Angle-based features
        if vertex_count >= 3:
            points = approx.reshape(-1, 2)
            angles = self.calculate_angles(points)
            features.append(np.mean(angles))
            features.append(np.std(angles))
        else:
            features.extend([0, 0])
        
        # 9. Side ratio features
        if vertex_count >= 3:
            sides = self.calculate_sides(points)
            if len(sides) >= 2:
                side_ratios = []
                for i in range(len(sides)):
                    for j in range(i+1, len(sides)):
                        ratio = sides[i] / (sides[j] + 1e-6)
                        side_ratios.append(min(ratio, 1/ratio))
                features.append(np.mean(side_ratios) if side_ratios else 0)
                features.append(np.std(side_ratios) if side_ratios else 0)
            else:
                features.extend([0, 0])
        else:
            features.extend([0, 0])
        
        # 10. Convexity defects (more defects = more complex shape)
        if len(contour) >= 3:
            hull_idx = cv2.convexHull(contour, returnPoints=False)
            if len(hull_idx) >= 3:
                defects = cv2.convexityDefects(contour, hull_idx)
                if defects is not None:
                    defect_count = len(defects)
                else:
                    defect_count = 0
            else:
                defect_count = 0
        else:
            defect_count = 0
        features.append(defect_count)
        
        return np.array(features, dtype=np.float32)
    
    def calculate_angles(self, points):
        """Calculate interior angles of polygon"""
        angles = []
        n = len(points)
        
        for i in range(n):
            p1 = points[i - 1]
            p2 = points[i]
            p3 = points[(i + 1) % n]
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle) * 180 / np.pi
            angles.append(angle)
        
        return angles
    
    def calculate_sides(self, points):
        """Calculate side lengths"""
        sides = []
        n = len(points)
        
        for i in range(n):
            p1 = points[i]
            p2 = points[(i + 1) % n]
            length = np.linalg.norm(p2 - p1)
            sides.append(length)
        
        return sides
    
    def load_verified_shapes(self):
        """Load all verified shapes from training directories"""
        print("\n📥 Loading verified shapes...")
        
        # Process triangles
        triangle_files = list(self.triangle_dir.glob("*.jpg"))
        print(f"  Found {len(triangle_files)} triangles")
        for img_path in tqdm(triangle_files, desc="Triangles"):
            self.process_image(img_path, 'triangle')
        
        # Process squares
        square_files = list(self.square_dir.glob("*.jpg"))
        print(f"  Found {len(square_files)} squares")
        for img_path in tqdm(square_files, desc="Squares"):
            self.process_image(img_path, 'square')
        
        # Process circles
        circle_files = list(self.circle_dir.glob("*.jpg"))
        print(f"  Found {len(circle_files)} circles")
        for img_path in tqdm(circle_files, desc="Circles"):
            self.process_image(img_path, 'circle')
    
    def load_unknown_shapes(self, max_samples=4000):
        """Load unknown shapes (distorted ones) as negative examples"""
        print(f"\n📥 Loading up to {max_samples} unknown shapes...")
        
        unknown_count = 0
        # Look in all generated folders for unverified shapes
        for shape_type in ['triangles', 'squares', 'circles']:
            folder = self.unknown_base / shape_type
            if not folder.exists():
                continue
            
            for img_path in folder.glob("*.jpg"):
                if unknown_count >= max_samples:
                    break
                
                # Check if this image was already verified
                verified_name = img_path.name
                if ((self.triangle_dir / verified_name).exists() or 
                    (self.square_dir / verified_name).exists() or 
                    (self.circle_dir / verified_name).exists()):
                    continue
                
                self.process_image(img_path, 'unknown')
                unknown_count += 1
            
            if unknown_count >= max_samples:
                break
        
        print(f"  Added {unknown_count} unknown shapes")
    
    def process_image(self, img_path, label_name):
        """Extract features from a single image"""
        try:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                return
            
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Threshold
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return
            
            # Get largest contour
            main_contour = max(contours, key=cv2.contourArea)
            
            # Extract features
            features = self.extract_contour_features(main_contour)
            
            if features is not None:
                self.features.append(features)
                self.targets.append(self.labels[label_name])
                self.filenames.append(str(img_path.name))
                
        except Exception as e:
            if self.debug:
                print(f"Error processing {img_path}: {e}")
    
    def train_model(self, test_size=0.2, random_state=42):
        """
        Train Random Forest classifier
        
        Args:
            test_size: Fraction for testing
            random_state: Random seed
        """
        if len(self.features) == 0:
            print("❌ No features extracted!")
            return None
        
        X = np.array(self.features)
        y = np.array(self.targets)
        
        print(f"\n📊 Dataset shape: {X.shape}")
        print(f"   Classes: {np.unique(y, return_counts=True)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest
        print("\n🌲 Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        
        rf_model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_score = rf_model.score(X_train_scaled, y_train)
        test_score = rf_model.score(X_test_scaled, y_test)
        
        print(f"\n✅ Training accuracy: {train_score:.3f}")
        print(f"✅ Test accuracy: {test_score:.3f}")
        
        # Detailed classification report
        y_pred = rf_model.predict(X_test_scaled)
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=[self.reverse_labels[i] for i in range(4)]))
        
        # Feature importance
        feature_importance = rf_model.feature_importances_
        print("\n📈 Top 10 Most Important Features:")
        indices = np.argsort(feature_importance)[-10:][::-1]
        for i, idx in enumerate(indices):
            print(f"  {i+1}. {self.feature_names[idx]}: {feature_importance[idx]:.4f}")
        
        return rf_model, scaler, X_test, y_test, y_pred
    
    def plot_confusion_matrix(self, y_test, y_pred):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=[self.reverse_labels[i] for i in range(4)],
                   yticklabels=[self.reverse_labels[i] for i in range(4)])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Save
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(self.model_dir / f'confusion_matrix_{timestamp}.png')
        plt.show()
    
    def save_model(self, model, scaler, metadata):
        """Save trained model and scaler"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model
        model_path = self.model_dir / f'shape_model_{timestamp}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'feature_names': self.feature_names,
                'labels': self.labels,
                'metadata': metadata
            }, f)
        
        print(f"\n💾 Model saved to: {model_path}")
        
        # Also save as latest
        latest_path = self.model_dir / 'shape_model_latest.pkl'
        with open(latest_path, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'feature_names': self.feature_names,
                'labels': self.labels,
                'metadata': metadata
            }, f)
        
        print(f"💾 Latest model saved to: {latest_path}")
        
        return model_path

def main():
    print("=" * 60)
    print("🔷 PERSPECTIVE-INVARIANT SHAPE TRAINER")
    print("=" * 60)
    
    # Initialize trainer
    trainer = ShapeFeatureTrainer(debug=False)
    
    # Load verified shapes
    trainer.load_verified_shapes()
    
    # Load unknown shapes (negative examples)
    trainer.load_unknown_shapes(max_samples=4000)
    
    if len(trainer.features) == 0:
        print("❌ No features extracted. Check your data directories.")
        return
    
    print(f"\n📊 Total samples: {len(trainer.features)}")
    
    # Train model
    model, scaler, X_test, y_test, y_pred = trainer.train_model()
    
    if model is None:
        return
    
    # Plot confusion matrix
    trainer.plot_confusion_matrix(y_test, y_pred)
    
    # Save model
    metadata = {
        'total_samples': len(trainer.features),
        'class_distribution': {k: v for k, v in zip(*np.unique(trainer.targets, return_counts=True))},
        'feature_names': trainer.feature_names,
        'timestamp': datetime.now().isoformat()
    }
    
    trainer.save_model(model, scaler, metadata)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print("\n📝 Next step: Run the standalone tester")
    print("   python shape_standalone_tester.py")
    print("=" * 60)

if __name__ == "__main__":
    main()