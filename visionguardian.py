import cv2
import time

class VisionGuardian:
    def __init__(self, camera_index=0):
        """Initialize VisionGuardian with camera"""
        self.camera_index = camera_index
        self.cap = None
        self.fps = 0
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        
    def initialize_camera(self):
        """Initialize and test camera"""
        print(f"Initializing camera {self.camera_index}...")
        
        # Try DirectShow backend first (better for Windows)
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        
        # If DirectShow fails, try default backend
        if not self.cap.isOpened():
            print(f"DirectShow failed, trying default backend...")
            self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            print(f"ERROR: Camera {self.camera_index} not found!")
            return False
        
        # Set camera properties BEFORE reading frames
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Give camera time to initialize
        time.sleep(0.5)
        
        # Test if we can read frames - try multiple times
        for attempt in range(5):
            ret, frame = self.cap.read()
            if ret and frame is not None:
                print("Camera initialized successfully!")
                return True
            time.sleep(0.1)
        
        print("ERROR: Cannot read frames from camera")
        self.cap.release()
        return False
    
    def calculate_fps(self):
        """Calculate FPS"""
        self.fps_frame_count += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed >= 1.0:
            self.fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
        elif elapsed > 0:
            # Show estimated FPS even before 1 second
            self.fps = self.fps_frame_count / elapsed
    
    def run(self):
        """Main loop"""
        # Try multiple camera indices to find working camera
        max_cameras = 5
        camera_found = False
        
        for i in range(max_cameras):
            self.camera_index = i
            if self.initialize_camera():
                camera_found = True
                break
        
        if not camera_found:
            print("No cameras found. Exiting.")
            return
        
        print("\nVisionGuardian is running!")
        print("Press 'q' to quit\n")
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                print("ERROR: Failed to read frame")
                break
            
            # Calculate FPS
            self.calculate_fps()
            
            # Display FPS on frame
            cv2.putText(frame, f"FPS: {int(self.fps)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display status
            cv2.putText(frame, "VisionGuardian Active", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('VisionGuardian', frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.cleanup()
    
    def cleanup(self):
        """Release resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("\nVisionGuardian stopped.")


if __name__ == "__main__":
    # Simple usage
    guardian = VisionGuardian(camera_index=0)
    guardian.run()

