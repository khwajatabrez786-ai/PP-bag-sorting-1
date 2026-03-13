"""
shape_launcher.py

Launch any of your working shape detectors
"""

import os
import sys
import subprocess

def print_menu():
    print("\n" + "=" * 60)
    print("🔷 SHAPE DETECTOR LAUNCHER")
    print("=" * 60)
    print("\nAvailable Detectors:")
    print(" 1️⃣  Triangle Detector (Original)")
    print("    → ultimate_auto_triangle_detector.py")
    print()
    print(" 2️⃣  Circle Detector")
    print("    → ultimate_auto_circle_detector.py")
    print()
    print(" 3️⃣  Square Detector")
    print("    → ultimate_auto_square_detector.py")
    print()
    print(" 4️⃣  Ultimate Shape Detector")
    print("    → ultimate_shape_detector.py")
    print()
    print(" 5️⃣  Ultimate Shape Detector V2")
    print("    → ultimate_shape_detector_v2.py")
    print()
    print(" 6️⃣  Shape Detector with Counter")
    print("    → ultimate_shape_detector_with_counter.py")
    print()
    print(" 7️⃣  Black Outline Detector")
    print("    → black_outline_detector.py")
    print()
    print(" 8️⃣  Simple Black Detector")
    print("    → simple_black_detector.py")
    print()
    print(" 9️⃣  Enhanced Triangle Detector (New ML Model)")
    print("    → enhanced_triangle_detector.py")
    print()
    print(" 0️⃣  Quit")
    print("=" * 60)

def run_detector(script_name):
    """Run a detector script"""
    print(f"\n🚀 Launching {script_name}...")
    print("=" * 60)
    
    try:
        # Run the script
        subprocess.run([sys.executable, script_name])
    except Exception as e:
        print(f"❌ Error running {script_name}: {e}")
        input("\nPress Enter to continue...")

def main():
    while True:
        print_menu()
        
        choice = input("Enter your choice (0-9): ").strip()
        
        detectors = {
            '1': 'ultimate_auto_triangle_detector.py',
            '2': 'ultimate_auto_circle_detector.py',
            '3': 'ultimate_auto_square_detector.py',
            '4': 'ultimate_shape_detector.py',
            '5': 'ultimate_shape_detector_v2.py',
            '6': 'ultimate_shape_detector_with_counter.py',
            '7': 'black_outline_detector.py',
            '8': 'simple_black_detector.py',
            '9': 'enhanced_triangle_detector.py'
        }
        
        if choice == '0':
            print("\n👋 Goodbye!")
            break
        elif choice in detectors:
            script = detectors[choice]
            if os.path.exists(script):
                run_detector(script)
            else:
                print(f"\n❌ {script} not found in current directory")
                input("Press Enter to continue...")
        else:
            print("\n❌ Invalid choice. Please try again.")
            input("Press Enter to continue...")

if __name__ == "__main__":
    main()