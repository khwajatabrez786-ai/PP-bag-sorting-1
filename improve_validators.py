"""
improve_validators.py

Analyze our new data to improve validator parameters
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
import json

print("=" * 60)
print("🔍 ANALYZING VALIDATOR PARAMETERS")
print("=" * 60)

def analyze_shapes(shape_dir, shape_name):
    """Analyze shape characteristics from verified images"""
    shape_path = Path(shape_dir)
    if not shape_path.exists():
        print(f"❌ {shape_name} directory not found")
        return None
    
    images = list(shape_path.glob("*.jpg"))[:500]  # Analyze 500 samples
    print(f"\n📊 Analyzing {len(images)} {shape_name} images...")
    
    results = {
        'areas': [],
        'aspect_ratios': [],
        'solidities': [],
        'circularities': [],
        'vertices': []
    }
    
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue
        
        contour = max(contours, key=cv2.contourArea)
        
        # Area
        area = cv2.contourArea(contour)
        results['areas'].append(area)
        
        # Aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect = max(w, h) / (min(w, h) + 1e-6)
        results['aspect_ratios'].append(aspect)
        
        # Solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        results['solidities'].append(solidity)
        
        # Circularity
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        results['circularities'].append(circularity)
        
        # Vertex count
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        results['vertices'].append(len(approx))
    
    return results

# Analyze all shapes
tri_results = analyze_shapes("training_data/triangles", "TRIANGLES")
sq_results = analyze_shapes("training_data/squares", "SQUARES")
circ_results = analyze_shapes("training_data/circles", "CIRCLES")

print("\n" + "=" * 60)
print("📊 ANALYSIS RESULTS")
print("=" * 60)

if tri_results:
    print("\n🔺 TRIANGLES:")
    print(f"  Area: {np.mean(tri_results['areas']):.0f} ± {np.std(tri_results['areas']):.0f}")
    print(f"  Aspect ratio: {np.mean(tri_results['aspect_ratios']):.2f} ± {np.std(tri_results['aspect_ratios']):.2f}")
    print(f"  Solidity: {np.mean(tri_results['solidities']):.3f} ± {np.std(tri_results['solidities']):.3f}")
    print(f"  Vertices: {np.mean(tri_results['vertices']):.1f} ± {np.std(tri_results['vertices']):.1f}")

if sq_results:
    print("\n⬛ SQUARES:")
    print(f"  Area: {np.mean(sq_results['areas']):.0f} ± {np.std(sq_results['areas']):.0f}")
    print(f"  Aspect ratio: {np.mean(sq_results['aspect_ratios']):.2f} ± {np.std(sq_results['aspect_ratios']):.2f}")
    print(f"  Solidity: {np.mean(sq_results['solidities']):.3f} ± {np.std(sq_results['solidities']):.3f}")
    print(f"  Circularity: {np.mean(sq_results['circularities']):.3f} ± {np.std(sq_results['circularities']):.3f}")

if circ_results:
    print("\n⚪ CIRCLES:")
    print(f"  Area: {np.mean(circ_results['areas']):.0f} ± {np.std(circ_results['areas']):.0f}")
    print(f"  Circularity: {np.mean(circ_results['circularities']):.3f} ± {np.std(circ_results['circularities']):.3f}")
    print(f"  Solidity: {np.mean(circ_results['solidities']):.3f} ± {np.std(circ_results['solidities']):.3f}")

print("\n" + "=" * 60)
print("🔧 RECOMMENDED PARAMETER UPDATES:")
print("=" * 60)

print("\nIn ultimate_shape_detector.py, update these values:")
print("""
# Current values:
self.settings['min_area'] = 800  # Consider changing to 600-1000
self.settings['canny_threshold1'] = 70
self.settings['canny_threshold2'] = 180
self.settings['min_confidence'] = 0.65

# For triangles (line 98):
if tri_result.get('is_triangle', False) and tri_result['confidence'] >= 0.7:
    if area < 1500:  # Consider changing to 1000-1200
        continue
    if 0.5 < aspect < 2.0:  # Good as is
""")

print("\n✅ ANALYSIS COMPLETE!")
print("=" * 60)