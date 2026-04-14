"""
Test script to verify model files load correctly
"""

import cv2
import os

def test_model_loading():
    print("Testing VisionGuardian model loading...")

    # Check if files exist
    files_to_check = [
        'coco.names',
        'frozen_inference_graph.pb',
        'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
    ]

    for file in files_to_check:
        if os.path.exists(file):
            print(f"[OK] {file} exists")
        else:
            print(f"[ERROR] {file} missing")
            return False

    # Load class names
    try:
        with open('coco.names', 'rt') as f:
            classNames = f.read().rstrip('\n').split('\n')
        print(f"[OK] Loaded {len(classNames)} object classes")
    except Exception as e:
        print(f"[ERROR] Error loading coco.names: {e}")
        return False

    # Load model
    try:
        net = cv2.dnn_DetectionModel('frozen_inference_graph.pb', 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt')
        net.setInputSize(320, 320)
        net.setInputScale(1.0 / 127.5)
        net.setInputMean((127.5, 127.5, 127.5))
        net.setInputSwapRB(True)
        print("[OK] SSD model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Error loading SSD model: {e}")
        return False

    # Test model inference with dummy image
    try:
        # Create a dummy image
        dummy_img = cv2.imread('test_image.jpg') if os.path.exists('test_image.jpg') else None
        if dummy_img is None:
            # Create blank image for testing
            dummy_img = cv2.imread('simple_camera_test.py', cv2.IMREAD_GRAYSCALE)  # Just get any file as bytes
            if dummy_img is None:
                dummy_img = cv2.imread('wara.py', cv2.IMREAD_GRAYSCALE)
            if dummy_img is None:
                print("[INFO] No test image available, skipping inference test")
                return True

        # Resize for model input
        dummy_img = cv2.resize(dummy_img, (320, 320))

        # Run inference
        classIds, confs, boxes = net.detect(dummy_img, confThreshold=0.5)
        print("[OK] Model inference successful")
        if len(classIds) > 0:
            print(f"[OK] Detected {len(classIds)} objects in test")
    except Exception as e:
        print(f"[ERROR] Error during inference: {e}")
        return False

    print("\n[SUCCESS] All model tests passed! VisionGuardian is ready to run.")
    return True

if __name__ == "__main__":
    success = test_model_loading()
    if not success:
        print("\n[FAILED] Some tests failed. Please check the model files.")
        exit(1)
