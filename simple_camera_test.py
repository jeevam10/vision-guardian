import cv2
import time

def test_camera(camera_index=0):
    """Simple function to test camera detection and FPS"""
    print(f"Attempting to open camera {camera_index}...")
    
    # Try to open camera
    cap = cv2.VideoCapture(camera_index)
    
    # Set backend if needed (for Windows)
    # cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {camera_index}")
        return False
    
    print(f"Camera {camera_index} opened successfully!")
    
    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Give camera time to initialize
    time.sleep(0.5)
    
    # Read a test frame
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Could not read frame from camera")
        cap.release()
        return False
    
    print("Frame read successfully!")
    print(f"Frame size: {frame.shape}")
    
    # FPS calculation variables
    fps_start_time = time.time()
    fps_frame_count = 0
    fps_display = 0
    
    print("\nCamera is working! Press 'q' to quit")
    print("Press 'c' to try next camera index\n")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("ERROR: Failed to read frame")
            break
        
        # Calculate FPS
        fps_frame_count += 1
        elapsed_time = time.time() - fps_start_time
        
        if elapsed_time >= 1.0:  # Update FPS every second
            fps_display = fps_frame_count / elapsed_time
            fps_frame_count = 0
            fps_start_time = time.time()
        
        # Display FPS on frame
        cv2.putText(frame, f"FPS: {int(fps_display)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display camera index
        cv2.putText(frame, f"Camera: {camera_index}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Camera Test', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            print(f"\nTrying next camera...")
            cap.release()
            cv2.destroyAllWindows()
            return test_camera(camera_index + 1)
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    return True


def find_working_camera():
    """Try to find a working camera by testing indices 0-4"""
    print("=" * 50)
    print("SIMPLE CAMERA DETECTION TEST")
    print("=" * 50)
    print("\nTesting available cameras...\n")
    
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"✓ Camera {i} is available and working")
                cap.release()
                return i
            else:
                print(f"✗ Camera {i} opens but cannot read frames")
            cap.release()
        else:
            print(f"✗ Camera {i} is not available")
    
    print("\nNo working cameras found!")
    return None


if __name__ == "__main__":
    # First, find a working camera
    working_camera = find_working_camera()
    
    if working_camera is not None:
        print(f"\nUsing camera {working_camera}")
        print("-" * 50)
        test_camera(working_camera)
    else:
        print("\nTroubleshooting tips:")
        print("1. Make sure your camera is connected")
        print("2. Close other programs using the camera")
        print("3. Try running as administrator")
        print("4. Check camera permissions in Windows settings")







