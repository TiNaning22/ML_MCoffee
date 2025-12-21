"""
Test script untuk face recognition
Usage: python test_face_recognition.py
"""

import cv2
import base64
import requests
import asyncio
import json
from pathlib import Path

# Config
ML_SERVICE_URL = "http://localhost:5000"
USER_ID = 1

def capture_from_webcam():
    """Capture foto dari webcam"""
    print("📸 Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return None
    
    print("✅ Webcam ready. Press SPACE to capture, Q to quit")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Can't receive frame")
            break
        
        # Show preview
        cv2.imshow('Face Recognition - Press SPACE to capture', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Space bar
            print("✅ Image captured!")
            cap.release()
            cv2.destroyAllWindows()
            return frame
        elif key == ord('q'):  # Q key
            print("❌ Cancelled")
            cap.release()
            cv2.destroyAllWindows()
            return None
    
    cap.release()
    cv2.destroyAllWindows()
    return None

def image_to_base64(image):
    """Convert OpenCV image to base64"""
    # Encode to JPEG
    _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    
    # Convert to base64
    base64_string = base64.b64encode(buffer).decode('utf-8')
    
    # Add data URI prefix
    data_uri = f"data:image/jpeg;base64,{base64_string}"
    
    print(f"📊 Base64 size: {len(data_uri)} characters")
    
    return data_uri

def test_register():
    """Test register face"""
    print("\n" + "="*60)
    print("TEST 1: REGISTER FACE")
    print("="*60)
    
    # Capture image
    image = capture_from_webcam()
    if image is None:
        return
    
    # Convert to base64
    base64_image = image_to_base64(image)
    
    # Send to API
    print(f"📤 Sending to {ML_SERVICE_URL}/api/v1/face/register")
    
    try:
        response = requests.post(
            f"{ML_SERVICE_URL}/api/v1/face/register",
            json={
                "user_id": USER_ID,
                "image": base64_image
            },
            timeout=30
        )
        
        result = response.json()
        
        print(f"\n📥 Response ({response.status_code}):")
        print(json.dumps(result, indent=2))
        
        if result.get('success'):
            print("\n✅ Registration successful!")
        else:
            print(f"\n❌ Registration failed: {result.get('message')}")
            
    except requests.exceptions.RequestException as e:
        print(f"\n❌ Request error: {e}")

def test_authenticate():
    """Test authenticate face"""
    print("\n" + "="*60)
    print("TEST 2: AUTHENTICATE FACE")
    print("="*60)
    
    # Capture image
    image = capture_from_webcam()
    if image is None:
        return
    
    # Convert to base64
    base64_image = image_to_base64(image)
    
    # Send to API
    print(f"📤 Sending to {ML_SERVICE_URL}/api/v1/face/authenticate")
    
    try:
        response = requests.post(
            f"{ML_SERVICE_URL}/api/v1/face/authenticate",
            json={
                "image": base64_image,
                "tolerance": 0.6
            },
            timeout=30
        )
        
        result = response.json()
        
        print(f"\n📥 Response ({response.status_code}):")
        print(json.dumps(result, indent=2))
        
        if result.get('authenticated'):
            print(f"\n✅ Authentication successful!")
            print(f"   User: {result['user']['name']} ({result['user']['email']})")
            print(f"   Confidence: {result['confidence']:.2%}")
        else:
            print(f"\n❌ Authentication failed: {result.get('message')}")
            
    except requests.exceptions.RequestException as e:
        print(f"\n❌ Request error: {e}")

def test_from_file(image_path: str):
    """Test dari file gambar"""
    print("\n" + "="*60)
    print(f"TEST: FROM FILE - {image_path}")
    print("="*60)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Cannot load image: {image_path}")
        return
    
    print(f"✅ Image loaded: {image.shape}")
    
    # Convert to base64
    base64_image = image_to_base64(image)
    
    # Send to API (register)
    print(f"📤 Sending to {ML_SERVICE_URL}/api/v1/face/register")
    
    try:
        response = requests.post(
            f"{ML_SERVICE_URL}/api/v1/face/register",
            json={
                "user_id": USER_ID,
                "image": base64_image
            },
            timeout=30
        )
        
        result = response.json()
        print(json.dumps(result, indent=2))
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Request error: {e}")

def main():
    print("🎭 FACE RECOGNITION TEST SCRIPT")
    print("="*60)
    print(f"ML Service URL: {ML_SERVICE_URL}")
    print(f"Test User ID: {USER_ID}")
    print("="*60)
    
    while True:
        print("\nChoose test:")
        print("1. Register face (webcam)")
        print("2. Authenticate face (webcam)")
        print("3. Test from image file")
        print("4. Exit")
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == '1':
            test_register()
        elif choice == '2':
            test_authenticate()
        elif choice == '3':
            path = input("Enter image path: ").strip()
            if Path(path).exists():
                test_from_file(path)
            else:
                print(f"❌ File not found: {path}")
        elif choice == '4':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    main()