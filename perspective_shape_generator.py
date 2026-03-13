"""
perspective_shape_generator.py

Generates black outline shapes (triangle, square, circle) with:
- Multiple sizes (50-200px)
- Multiple rotations (0-360°, step 15°)
- Multiple perspective angles (0°, 15°, 30°, 45°, 60°, 75°)
- Side views, corner views, tilted views
"""

import cv2
import numpy as np
import os
import math
from pathlib import Path
import random
from tqdm import tqdm
import json
from datetime import datetime

class PerspectiveShapeGenerator:
    def __init__(self, output_dir="generated_perspective_shapes"):
        """
        Initialize the generator
        
        Args:
            output_dir: Base directory for generated images
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for each shape type
        self.triangle_dir = self.output_dir / "triangles"
        self.square_dir = self.output_dir / "squares"
        self.circle_dir = self.output_dir / "circles"
        
        for dir_path in [self.triangle_dir, self.square_dir, self.circle_dir]:
            dir_path.mkdir(exist_ok=True)
        
        # Configuration
        self.image_size = (400, 400)  # Canvas size
        self.bg_color = 255  # White background
        self.shape_color = 0  # Black outline
        
        # Parameters for variation
        self.sizes = [50, 75, 100, 125, 150, 175, 200]
        self.rotations = list(range(0, 360, 15))  # 0, 15, 30, ..., 345
        self.perspective_angles = [0, 15, 30, 45, 60, 75]
        
        # Perspective distortion types
        self.perspective_types = [
            'tilt_horizontal',    # Tilt left/right
            'tilt_vertical',      # Tilt up/down
            'tilt_diagonal',      # Tilt diagonal
            'corner_view',        # View from corner
            'side_view',          # View from side
            'random'              # Random perspective
        ]
        
        # Metadata storage
        self.metadata = []
    
    def create_blank_canvas(self):
        """Create a blank white canvas"""
        return np.ones((*self.image_size, 3), dtype=np.uint8) * self.bg_color
    
    def create_triangle(self, size, rotation=0):
        """
        Create an equilateral triangle outline
        
        Args:
            size: Side length in pixels
            rotation: Rotation angle in degrees
            
        Returns:
            List of points [(x1,y1), (x2,y2), (x3,y3)]
        """
        # Calculate height of equilateral triangle
        height = size * math.sqrt(3) / 2
        
        # Triangle vertices (centered at origin)
        points = np.array([
            [0, -height/3],                    # Top
            [-size/2, height*2/3 - height/3],  # Bottom left
            [size/2, height*2/3 - height/3]    # Bottom right
        ])
        
        # Apply rotation
        if rotation != 0:
            rad = math.radians(rotation)
            rot_matrix = np.array([
                [math.cos(rad), -math.sin(rad)],
                [math.sin(rad), math.cos(rad)]
            ])
            points = np.dot(points, rot_matrix.T)
        
        # Translate to canvas center
        center = np.array([self.image_size[0]/2, self.image_size[1]/2])
        points = points + center
        
        return points.astype(np.int32)
    
    def create_square(self, size, rotation=0):
        """
        Create a square outline
        
        Args:
            size: Side length in pixels
            rotation: Rotation angle in degrees
            
        Returns:
            List of points [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
        """
        half = size / 2
        
        # Square vertices (centered at origin)
        points = np.array([
            [-half, -half],
            [half, -half],
            [half, half],
            [-half, half]
        ])
        
        # Apply rotation
        if rotation != 0:
            rad = math.radians(rotation)
            rot_matrix = np.array([
                [math.cos(rad), -math.sin(rad)],
                [math.sin(rad), math.cos(rad)]
            ])
            points = np.dot(points, rot_matrix.T)
        
        # Translate to canvas center
        center = np.array([self.image_size[0]/2, self.image_size[1]/2])
        points = points + center
        
        return points.astype(np.int32)
    
    def create_circle(self, size):
        """
        Create a circle outline
        
        Args:
            size: Diameter in pixels
            
        Returns:
            Center (x,y) and radius
        """
        center = (self.image_size[0]//2, self.image_size[1]//2)
        radius = size // 2
        return center, radius
    
    def apply_perspective(self, points, angle, persp_type='tilt_horizontal'):
        """
        Apply perspective distortion to points
        
        Args:
            points: Original points array
            angle: Perspective angle in degrees
            persp_type: Type of perspective distortion
            
        Returns:
            Warped points
        """
        if angle == 0:
            return points
        
        # Convert angle to perspective factor (0-1)
        factor = math.tan(math.radians(angle)) * 0.5
        
        # Get bounding box
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)
        width = max_x - min_x
        height = max_y - min_y
        
        # Center of shape
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        
        warped_points = points.copy()
        
        if persp_type == 'tilt_horizontal':
            # Tilt left/right - points farther from center shift more
            for i, (x, y) in enumerate(points):
                offset = (x - center_x) / (width/2) * factor * height
                warped_points[i, 1] = y + offset
                
        elif persp_type == 'tilt_vertical':
            # Tilt up/down - points farther from center shift more
            for i, (x, y) in enumerate(points):
                offset = (y - center_y) / (height/2) * factor * width
                warped_points[i, 0] = x + offset
                
        elif persp_type == 'tilt_diagonal':
            # Diagonal tilt
            for i, (x, y) in enumerate(points):
                offset_x = (y - center_y) / (height/2) * factor * width * 0.7
                offset_y = (x - center_x) / (width/2) * factor * height * 0.7
                warped_points[i, 0] = x + offset_x
                warped_points[i, 1] = y + offset_y
                
        elif persp_type == 'corner_view':
            # Simulate viewing from corner
            for i, (x, y) in enumerate(points):
                dist_to_center = math.sqrt((x - center_x)**2 + (y - center_y)**2)
                max_dist = math.sqrt((width/2)**2 + (height/2)**2)
                scale = 1 + (dist_to_center / max_dist) * factor
                warped_points[i] = center_x + (x - center_x) * scale, \
                                   center_y + (y - center_y) * scale
                
        elif persp_type == 'side_view':
            # Simulate viewing from side
            for i, (x, y) in enumerate(points):
                offset = (x - center_x) / (width/2) * factor * width * 0.3
                warped_points[i, 0] = x + offset * 0.5
                warped_points[i, 1] = y + offset
                
        elif persp_type == 'random':
            # Random perspective combination
            random_factor = random.uniform(0.3, 1.0)
            for i, (x, y) in enumerate(points):
                offset_x = (y - center_y) / (height/2) * factor * width * random_factor
                offset_y = (x - center_x) / (width/2) * factor * height * random_factor
                warped_points[i, 0] = x + offset_x
                warped_points[i, 1] = y + offset_y
        
        return warped_points.astype(np.int32)
    
    def draw_triangle(self, points):
        """Draw triangle outline on canvas"""
        canvas = self.create_blank_canvas()
        cv2.polylines(canvas, [points], True, self.shape_color, 2)
        return canvas
    
    def draw_square(self, points):
        """Draw square outline on canvas"""
        canvas = self.create_blank_canvas()
        cv2.polylines(canvas, [points], True, self.shape_color, 2)
        return canvas
    
    def draw_circle(self, center, radius):
        """Draw circle outline on canvas"""
        canvas = self.create_blank_canvas()
        cv2.circle(canvas, center, radius, self.shape_color, 2)
        return canvas
    
    def generate_all(self):
        """Generate all shape variations"""
        print("=" * 60)
        print("🔷 PERSPECTIVE SHAPE GENERATOR")
        print("=" * 60)
        print(f"📁 Output directory: {self.output_dir}")
        print(f"📏 Sizes: {self.sizes}")
        print(f"🔄 Rotations: {len(self.rotations)} angles")
        print(f"📐 Perspective angles: {self.perspective_angles}°")
        print(f"🎭 Perspective types: {len(self.perspective_types)}")
        print("-" * 60)
        
        total_images = 0
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Generate triangles
        print("\n🔺 Generating triangles...")
        for size in tqdm(self.sizes, desc="Sizes"):
            for rotation in self.rotations:
                for persp_angle in self.perspective_angles:
                    for persp_type in self.perspective_types:
                        # Create base triangle
                        points = self.create_triangle(size, rotation)
                        
                        # Apply perspective
                        if persp_angle > 0:
                            points = self.apply_perspective(points, persp_angle, persp_type)
                        
                        # Draw and save
                        img = self.draw_triangle(points)
                        filename = f"triangle_s{size}_r{rotation}_p{persp_angle}_{persp_type}.jpg"
                        filepath = self.triangle_dir / filename
                        cv2.imwrite(str(filepath), img)
                        
                        # Store metadata
                        self.metadata.append({
                            'filename': filename,
                            'shape': 'triangle',
                            'size': size,
                            'rotation': rotation,
                            'perspective_angle': persp_angle,
                            'perspective_type': persp_type,
                            'filepath': str(filepath)
                        })
                        total_images += 1
        
        # Generate squares
        print("\n⬛ Generating squares...")
        for size in tqdm(self.sizes, desc="Sizes"):
            for rotation in self.rotations:
                for persp_angle in self.perspective_angles:
                    for persp_type in self.perspective_types:
                        # Create base square
                        points = self.create_square(size, rotation)
                        
                        # Apply perspective
                        if persp_angle > 0:
                            points = self.apply_perspective(points, persp_angle, persp_type)
                        
                        # Draw and save
                        img = self.draw_square(points)
                        filename = f"square_s{size}_r{rotation}_p{persp_angle}_{persp_type}.jpg"
                        filepath = self.square_dir / filename
                        cv2.imwrite(str(filepath), img)
                        
                        # Store metadata
                        self.metadata.append({
                            'filename': filename,
                            'shape': 'square',
                            'size': size,
                            'rotation': rotation,
                            'perspective_angle': persp_angle,
                            'perspective_type': persp_type,
                            'filepath': str(filepath)
                        })
                        total_images += 1
        
        # Generate circles
        print("\n⚪ Generating circles...")
        for size in tqdm(self.sizes, desc="Sizes"):
            # Circles don't have rotation, but still have perspective
            for persp_angle in self.perspective_angles:
                for persp_type in self.perspective_types:
                    # Create base circle
                    center, radius = self.create_circle(size)
                    
                    # For circles, we need to create points for perspective
                    if persp_angle > 0:
                        # Create points around circle
                        points = []
                        for i in range(360):
                            rad = math.radians(i)
                            x = center[0] + radius * math.cos(rad)
                            y = center[1] + radius * math.sin(rad)
                            points.append([x, y])
                        points = np.array(points)
                        
                        # Apply perspective to points
                        points = self.apply_perspective(points, persp_angle, persp_type)
                        
                        # Draw using points
                        img = self.create_blank_canvas()
                        for i in range(len(points)-1):
                            cv2.line(img, tuple(points[i].astype(int)), 
                                    tuple(points[i+1].astype(int)), self.shape_color, 2)
                        cv2.line(img, tuple(points[-1].astype(int)), 
                                tuple(points[0].astype(int)), self.shape_color, 2)
                    else:
                        img = self.draw_circle(center, radius)
                    
                    filename = f"circle_s{size}_p{persp_angle}_{persp_type}.jpg"
                    filepath = self.circle_dir / filename
                    cv2.imwrite(str(filepath), img)
                    
                    # Store metadata
                    self.metadata.append({
                        'filename': filename,
                        'shape': 'circle',
                        'size': size,
                        'rotation': 0,
                        'perspective_angle': persp_angle,
                        'perspective_type': persp_type,
                        'filepath': str(filepath)
                    })
                    total_images += 1
        
        # Save metadata
        metadata_file = self.output_dir / f"metadata_{timestamp}.json"
        with open(metadata_file, 'w') as f:
            json.dump({
                'generated_at': timestamp,
                'total_images': total_images,
                'configuration': {
                    'sizes': self.sizes,
                    'rotations': self.rotations,
                    'perspective_angles': self.perspective_angles,
                    'perspective_types': self.perspective_types
                },
                'images': self.metadata
            }, f, indent=2)
        
        print("\n" + "=" * 60)
        print(f"✅ GENERATION COMPLETE!")
        print(f"📸 Total images generated: {total_images}")
        print(f"📊 Metadata saved to: {metadata_file}")
        print(f"📁 Triangle images: {self.triangle_dir}")
        print(f"📁 Square images: {self.square_dir}")
        print(f"📁 Circle images: {self.circle_dir}")
        print("=" * 60)
        
        return total_images

def preview_sample(generator, num_samples=3):
    """
    Generate and display sample images to verify
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    
    for i in range(num_samples):
        # Random parameters
        size = random.choice(generator.sizes)
        rotation = random.choice(generator.rotations)
        persp_angle = random.choice(generator.perspective_angles)
        persp_type = random.choice(generator.perspective_types)
        
        # Generate triangle
        points = generator.create_triangle(size, rotation)
        if persp_angle > 0:
            points = generator.apply_perspective(points, persp_angle, persp_type)
        img_tri = generator.draw_triangle(points)
        
        # Generate square
        points = generator.create_square(size, rotation)
        if persp_angle > 0:
            points = generator.apply_perspective(points, persp_angle, persp_type)
        img_sq = generator.draw_square(points)
        
        # Generate circle
        center, radius = generator.create_circle(size)
        if persp_angle > 0:
            # Create circle points
            points = []
            for j in range(360):
                rad = math.radians(j)
                x = center[0] + radius * math.cos(rad)
                y = center[1] + radius * math.sin(rad)
                points.append([x, y])
            points = np.array(points)
            points = generator.apply_perspective(points, persp_angle, persp_type)
            img_circ = generator.create_blank_canvas()
            for k in range(len(points)-1):
                cv2.line(img_circ, tuple(points[k].astype(int)), 
                        tuple(points[k+1].astype(int)), generator.shape_color, 2)
            cv2.line(img_circ, tuple(points[-1].astype(int)), 
                    tuple(points[0].astype(int)), generator.shape_color, 2)
        else:
            img_circ = generator.draw_circle(center, radius)
        
        # Display
        axes[i, 0].imshow(cv2.cvtColor(img_tri, cv2.COLOR_BGR2RGB))
        axes[i, 0].set_title(f"Triangle: {size}px, {rotation}°, {persp_angle}° {persp_type}")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title(f"Square: {size}px, {rotation}°, {persp_angle}° {persp_type}")
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(cv2.cvtColor(img_circ, cv2.COLOR_BGR2RGB))
        axes[i, 2].set_title(f"Circle: {size}px, {persp_angle}° {persp_type}")
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate perspective-warped shapes")
    parser.add_argument("--output", type=str, default="generated_perspective_shapes",
                       help="Output directory")
    parser.add_argument("--preview", action="store_true",
                       help="Show preview before full generation")
    parser.add_argument("--samples", type=int, default=3,
                       help="Number of preview samples")
    
    args = parser.parse_args()
    
    # Create generator
    generator = PerspectiveShapeGenerator(output_dir=args.output)
    
    # Show preview if requested
    if args.preview:
        print("\n🔍 Generating preview...")
        preview_sample(generator, num_samples=args.samples)
        response = input("\nProceed with full generation? (y/n): ")
        if response.lower() != 'y':
            print("❌ Generation cancelled")
            exit()
    
    # Generate all images
    generator.generate_all()