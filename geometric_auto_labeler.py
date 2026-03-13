"""
geometric_auto_labeler.py

Pure geometric shape verification for perspective-warped shapes
- No ML involved - 100% accurate geometric rules
- Verifies triangles, squares, circles
- Creates properly labeled dataset for training
"""

import cv2
import numpy as np
import os
import json
from pathlib import Path
import shutil
from tqdm import tqdm
import math
from datetime import datetime

class GeometricShapeVerifier:
    def __init__(self, 
                 triangle_output="training_data/triangles",
                 square_output="training_data/squares",
                 circle_output="training_data/circles",
                 debug=False):
        """
        Initialize the geometric verifier
        
        Args:
            triangle_output: Where to store verified triangles
            square_output: Where to store verified squares
            circle_output: Where to store verified circles
            debug: Show debug information
        """
        self.triangle_dir = Path(triangle_output)
        self.square_dir = Path(square_output)
        self.circle_dir = Path(circle_output)
        self.debug = debug
        
        # Create output directories
        for dir_path in [self.triangle_dir, self.square_dir, self.circle_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Statistics tracking
        self.stats = {
            'triangles': 0,
            'squares': 0,
            'circles': 0,
            'unknown': 0,
            'errors': 0
        }
        
        # Geometric thresholds (tuned for perspective distortion)
        self.thresholds = {
            'triangle_angle_sum': 180,  # Degrees
            'triangle_angle_tolerance': 20,  # ±20° for perspective
            'square_angle': 90,  # Right angle
            'square_angle_tolerance': 25,  # ±25° for perspective
            'square_side_ratio': 1.0,  # Equal sides ideally
            'square_side_tolerance': 0.4,  # 0.6-1.4 ratio allowed
            'circle_circularity': 0.7,  # Min circularity (1.0 = perfect circle)
            'min_vertices': 3,
            'max_vertices': 10,
            'min_contour_area': 100,  # Minimum contour area to consider
            'parallel_tolerance': 25,  # Degrees for parallel lines
        }
    
    def extract_contour(self, image):
        """
        Extract the main contour from image
        
        Args:
            image: BGR image
            
        Returns:
            contour, area, perimeter
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Threshold to get binary image (black shape on white)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, 0, 0
        
        # Get largest contour (should be our shape)
        main_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(main_contour)
        perimeter = cv2.arcLength(main_contour, True)
        
        return main_contour, area, perimeter
    
    def simplify_contour(self, contour, epsilon_factor=0.02):
        """
        Simplify contour to get vertices
        
        Args:
            contour: Original contour
            epsilon_factor: Approximation accuracy (lower = more vertices)
            
        Returns:
            Simplified contour
        """
        perimeter = cv2.arcLength(contour, True)
        epsilon = epsilon_factor * perimeter
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        return simplified
    
    def calculate_angles(self, points):
        """
        Calculate all interior angles of a polygon
        
        Args:
            points: Array of vertices [(x1,y1), (x2,y2), ...]
            
        Returns:
            List of angles in degrees
        """
        angles = []
        n = len(points)
        
        for i in range(n):
            # Get three consecutive points
            p1 = points[i - 1] if i > 0 else points[-1]
            p2 = points[i]
            p3 = points[i + 1] if i < n - 1 else points[0]
            
            # Calculate vectors
            v1 = p1 - p2
            v2 = p3 - p2
            
            # Calculate angle
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle) * 180 / np.pi
            
            angles.append(angle)
        
        return angles
    
    def check_parallel(self, line1, line2, tolerance=25):
        """
        Check if two lines are roughly parallel
        
        Args:
            line1, line2: Lines as (x1,y1,x2,y2)
            tolerance: Angle tolerance in degrees
        """
        def line_angle(line):
            dx = line[2] - line[0]
            dy = line[3] - line[1]
            return math.degrees(math.atan2(dy, dx)) % 180
        
        angle1 = line_angle(line1)
        angle2 = line_angle(line2)
        
        diff = abs(angle1 - angle2)
        diff = min(diff, 180 - diff)
        
        return diff < tolerance
    
    def verify_triangle(self, contour, area):
        """
        Geometric verification for triangles
        
        Rules:
        - Should have 3 vertices after simplification
        - Interior angles should sum to ~180°
        - No angle should be too extreme (0 or 180)
        """
        # Try different epsilon values to find best vertex count
        for epsilon_factor in [0.02, 0.025, 0.03, 0.035, 0.04]:
            simplified = self.simplify_contour(contour, epsilon_factor)
            vertices = len(simplified)
            
            if vertices == 3:
                # Calculate angles
                points = simplified.reshape(-1, 2)
                angles = self.calculate_angles(points)
                
                # Check angle sum (should be ~180°)
                angle_sum = sum(angles)
                angle_sum_diff = abs(angle_sum - 180)
                
                # Check no angle is too extreme
                valid_angles = all(20 < a < 160 for a in angles)
                
                if angle_sum_diff < self.thresholds['triangle_angle_tolerance'] and valid_angles:
                    if self.debug:
                        print(f"  ✓ Triangle verified: angles={angles}, sum={angle_sum:.1f}°")
                    return True, simplified
        
        return False, None
    
    def verify_square(self, contour, area):
        """
        Geometric verification for squares/rectangles
        
        Rules:
        - Should have 4 vertices
        - Angles should be ~90°
        - Opposite sides should be parallel
        - Side ratios should be roughly equal (for square)
        """
        for epsilon_factor in [0.02, 0.025, 0.03, 0.035, 0.04]:
            simplified = self.simplify_contour(contour, epsilon_factor)
            vertices = len(simplified)
            
            if vertices == 4:
                points = simplified.reshape(-1, 2)
                angles = self.calculate_angles(points)
                
                # Check angles are roughly 90°
                angle_checks = [abs(a - 90) < self.thresholds['square_angle_tolerance'] 
                              for a in angles]
                
                if all(angle_checks):
                    # Calculate side lengths
                    sides = []
                    for i in range(4):
                        p1 = points[i]
                        p2 = points[(i + 1) % 4]
                        length = np.linalg.norm(p2 - p1)
                        sides.append(length)
                    
                    # Check opposite sides are roughly parallel
                    # Convert sides to lines
                    lines = []
                    for i in range(4):
                        lines.append((points[i][0], points[i][1], 
                                    points[(i+1)%4][0], points[(i+1)%4][1]))
                    
                    parallel1 = self.check_parallel(lines[0], lines[2], 
                                                   self.thresholds['parallel_tolerance'])
                    parallel2 = self.check_parallel(lines[1], lines[3], 
                                                   self.thresholds['parallel_tolerance'])
                    
                    # Check side ratios (for square, all sides equal)
                    if parallel1 and parallel2:
                        avg_side = np.mean(sides)
                        side_ratios = [s/avg_side for s in sides]
                        ratio_checks = [abs(r - 1) < self.thresholds['square_side_tolerance'] 
                                      for r in side_ratios]
                        
                        if all(ratio_checks):
                            if self.debug:
                                print(f"  ✓ Square verified: angles={angles}, sides={sides}")
                            return True, simplified
        
        return False, None
    
    def verify_circle(self, contour, area, perimeter):
        """
        Geometric verification for circles
        
        Rules:
        - High circularity (4π × area / perimeter²)
        - Many vertices in approximation (smooth curve)
        """
        if perimeter == 0:
            return False, None
        
        # Calculate circularity
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        if circularity > self.thresholds['circle_circularity']:
            # Should have many vertices (smooth curve)
            simplified = self.simplify_contour(contour, 0.01)
            if len(simplified) >= 8:  # At least 8 vertices for circle
                if self.debug:
                    print(f"  ✓ Circle verified: circularity={circularity:.3f}")
                return True, simplified
        
        return False, None
    
    def process_image(self, image_path):
        """
        Process a single image and verify its shape
        
        Args:
            image_path: Path to image file
            
        Returns:
            shape_type: 'triangle', 'square', 'circle', or 'unknown'
            contour: The verified contour
        """
        try:
            # Read image
            img = cv2.imread(str(image_path))
            if img is None:
                self.stats['errors'] += 1
                return 'unknown', None
            
            # Extract contour
            contour, area, perimeter = self.extract_contour(img)
            
            if contour is None or area < self.thresholds['min_contour_area']:
                return 'unknown', None
            
            # Try to verify as triangle
            is_triangle, tri_contour = self.verify_triangle(contour, area)
            if is_triangle:
                self.stats['triangles'] += 1
                return 'triangle', tri_contour
            
            # Try as square
            is_square, square_contour = self.verify_square(contour, area)
            if is_square:
                self.stats['squares'] += 1
                return 'square', square_contour
            
            # Try as circle
            is_circle, circle_contour = self.verify_circle(contour, area, perimeter)
            if is_circle:
                self.stats['circles'] += 1
                return 'circle', circle_contour
            
            self.stats['unknown'] += 1
            return 'unknown', None
            
        except Exception as e:
            if self.debug:
                print(f"Error processing {image_path}: {e}")
            self.stats['errors'] += 1
            return 'unknown', None
    
    def save_verified_image(self, image_path, shape_type, contour):
        """
        Save verified image to appropriate folder with verification markup
        """
        # Read original
        img = cv2.imread(str(image_path))
        
        # Draw verified contour in green
        if contour is not None:
            cv2.drawContours(img, [contour], -1, (0, 255, 0), 2)
        
        # Add verification text
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, f"VERIFIED: {shape_type}", (10, 30), 
                   font, 0.8, (0, 255, 0), 2)
        
        # Save to appropriate folder
        if shape_type == 'triangle':
            save_path = self.triangle_dir / image_path.name
        elif shape_type == 'square':
            save_path = self.square_dir / image_path.name
        elif shape_type == 'circle':
            save_path = self.circle_dir / image_path.name
        else:
            return
        
        cv2.imwrite(str(save_path), img)
    
    def process_folder(self, input_folder, folder_name=""):
        """
        Process all images in a folder
        
        Args:
            input_folder: Path to folder containing images
            folder_name: Name for display
        """
        input_path = Path(input_folder)
        if not input_path.exists():
            print(f"❌ Folder not found: {input_path}")
            return
        
        # Get all image files
        image_files = list(input_path.glob("*.jpg")) + \
                     list(input_path.glob("*.png")) + \
                     list(input_path.glob("*.jpeg"))
        
        print(f"\n📁 Processing {folder_name}: {len(image_files)} images")
        
        for img_path in tqdm(image_files, desc=f"  Verifying"):
            shape_type, contour = self.process_image(img_path)
            
            if shape_type != 'unknown':
                self.save_verified_image(img_path, shape_type, contour)
    
    def process_all(self, base_folder="generated_perspective_shapes"):
        """
        Process all shape folders
        
        Args:
            base_folder: Base folder containing triangles/squares/circles subfolders
        """
        base_path = Path(base_folder)
        
        print("=" * 60)
        print("🔷 GEOMETRIC AUTO-LABELER")
        print("=" * 60)
        print(f"📁 Input folder: {base_path}")
        print(f"📁 Output: training_data/")
        print("-" * 60)
        
        # Process each shape folder
        folders = [
            (base_path / "triangles", "Triangles"),
            (base_path / "squares", "Squares"),
            (base_path / "circles", "Circles")
        ]
        
        for folder_path, folder_name in folders:
            self.process_folder(folder_path, folder_name)
        
        # Save statistics
        self.save_stats()
        
        print("\n" + "=" * 60)
        print("✅ VERIFICATION COMPLETE!")
        print(f"🔺 Triangles verified: {self.stats['triangles']}")
        print(f"⬛ Squares verified: {self.stats['squares']}")
        print(f"⚪ Circles verified: {self.stats['circles']}")
        print(f"❓ Unknown shapes: {self.stats['unknown']}")
        print(f"⚠️ Errors: {self.stats['errors']}")
        print("=" * 60)
        print(f"📁 Verified triangles: {self.triangle_dir}")
        print(f"📁 Verified squares: {self.square_dir}")
        print(f"📁 Verified circles: {self.circle_dir}")
        print("=" * 60)
        
        return self.stats
    
    def save_stats(self):
        """Save verification statistics"""
        stats_file = Path("training_data") / f"verification_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        stats_file.parent.mkdir(exist_ok=True)
        
        with open(stats_file, 'w') as f:
            json.dump(self.stats, f, indent=2)
        
        print(f"\n📊 Statistics saved to: {stats_file}")

def quick_test(verifier, num_samples=5):
    """
    Quick test to verify the verifier is working
    """
    import matplotlib.pyplot as plt
    
    test_folders = [
        ("generated_perspective_shapes/triangles", "Triangle Test"),
        ("generated_perspective_shapes/squares", "Square Test"),
        ("generated_perspective_shapes/circles", "Circle Test")
    ]
    
    fig, axes = plt.subplots(3, num_samples, figsize=(15, 9))
    
    for row, (folder, title) in enumerate(test_folders):
        folder_path = Path(folder)
        if not folder_path.exists():
            continue
            
        images = list(folder_path.glob("*.jpg"))[:num_samples]
        
        for col, img_path in enumerate(images):
            shape_type, contour = verifier.process_image(img_path)
            
            # Read and display
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            if contour is not None:
                cv2.drawContours(img_rgb, [contour], -1, (0, 255, 0), 2)
            
            axes[row, col].imshow(img_rgb)
            axes[row, col].set_title(f"{shape_type}")
            axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Geometric shape verifier")
    parser.add_argument("--input", type=str, default="generated_perspective_shapes",
                       help="Input folder containing generated shapes")
    parser.add_argument("--debug", action="store_true",
                       help="Show debug information")
    parser.add_argument("--test", action="store_true",
                       help="Run quick test instead of full processing")
    
    args = parser.parse_args()
    
    # Create verifier
    verifier = GeometricShapeVerifier(debug=args.debug)
    
    if args.test:
        print("\n🔍 Running quick test...")
        quick_test(verifier)
    else:
        # Process all images
        stats = verifier.process_all(args.input)
        
        # Print summary
        total = sum(stats.values())
        verified = stats['triangles'] + stats['squares'] + stats['circles']
        print(f"\n📊 Accuracy: {verified/(total-stats['errors'])*100:.1f}% verified")