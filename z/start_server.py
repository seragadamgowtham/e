#!/usr/bin/env python3
"""
GVPT Bus Tracker and Attendance System - Startup Script
This script starts the Flask application with proper initialization.
"""

import sys
import os
import subprocess
import time

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'flask',
        'flask-socketio',
        'opencv-contrib-python',
        'numpy',
        'requests',
        'pillow'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Installing missing packages...")
        
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
            print("✅ All packages installed successfully!")
        except subprocess.CalledProcessError:
            print("❌ Failed to install packages. Please install manually:")
            print(f"   pip install {' '.join(missing_packages)}")
            return False
    
    return True

def check_camera():
    """Check if camera is available"""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.release()
            print("✅ Camera is available")
            return True
        else:
            print("⚠️  Camera not available - some features may not work")
            return False
    except Exception as e:
        print(f"⚠️  Camera check failed: {e}")
        return False

def main():
    """Main startup function"""
    print("🚀 Starting GVPT Bus Tracker and Attendance System")
    print("=" * 60)
    
    # Check dependencies
    print("🔍 Checking dependencies...")
    if not check_dependencies():
        print("❌ Dependency check failed. Exiting.")
        return 1
    
    # Check camera
    print("📷 Checking camera...")
    check_camera()
    
    # Change to the correct directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    print("🌐 Starting Flask server...")
    print("📍 Server will be available at: http://127.0.0.1:5000")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 60)
    
    try:
        # Import and run the Flask app
        from flask_app import initialize_app, socketio, app
        
        # Initialize the application
        initialize_app()
        
        # Start the server
        socketio.run(app, debug=False, host='127.0.0.1', port=5000)
        
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
        return 0
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return 1

if __name__ == '__main__':
    sys.exit(main())
