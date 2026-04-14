"""
VisionGuardian - Simple Version (No Speech Recognition)
Works without any external dependencies for speech recognition
Uses keyboard input instead of voice commands

Controls:
- Press 's' to speak (describe what you see)
- Press 'c' to count objects
- Press 't' for time
- Press 'h' for help
- Press 'q' to quit
"""

import cv2
import datetime as dt
import time
from collections import Counter

# ========== INITIALIZATION ========== #

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Load Haar cascades (built-in with OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# System variables
detected_objects = []
running = True

# ========== OBJECT DETECTION ========== #

def detect_objects(frame):
    """Detect faces and eyes using Haar cascades"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    objects = []

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, "Person", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        objects.append('person')

        # Detect eyes within faces
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(20, 20))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)
            objects.append('eyes')

    return objects, frame

# ========== MAIN LOOP ========== #

def main():
    """Main VisionGuardian loop"""
    global running, detected_objects

    print("=" * 60)
    print("VisionGuardian - Simple Version (Keyboard Controls)")
    print("=" * 60)
    print("Controls:")
    print("- Press 's' to describe what you see")
    print("- Press 'c' to count objects")
    print("- Press 't' for current time")
    print("- Press 'h' for help")
    print("- Press 'q' to quit")
    print("=" * 60)

    frame_count = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            print("Camera error! Check camera connection.")
            break

        # Detect objects
        objects, processed_frame = detect_objects(frame)
        detected_objects = objects

        # Add UI information
        height, width = processed_frame.shape[:2]

        # Status bar
        cv2.rectangle(processed_frame, (0, 0), (width, 60), (0, 0, 0), -1)

        status_text = "VisionGuardian Active"
        cv2.putText(processed_frame, status_text, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        controls_text = "Press 's'=speak, 'c'=count, 't'=time, 'h'=help, 'q'=quit"
        cv2.putText(processed_frame, controls_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Object count display
        if detected_objects:
            counts = Counter(detected_objects)
            count_text = f"Objects: {dict(counts)}"
            cv2.putText(processed_frame, count_text, (10, height-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("VisionGuardian - Simple Version", processed_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            running = False
            print("Exiting VisionGuardian...")
            break

        elif key == ord('s'):
            # Describe what you see
            if detected_objects:
                counts = Counter(detected_objects)
                descriptions = []
                for obj, count in counts.items():
                    if count == 1:
                        descriptions.append(f"a {obj}")
                    else:
                        descriptions.append(f"{count} {obj}s")
                message = f"I can see {', '.join(descriptions)}"
            else:
                message = "I don't see any objects right now"
            print(f"VisionGuardian: {message}")

        elif key == ord('c'):
            # Count objects
            total = len(detected_objects)
            if total == 0:
                message = "I don't see any objects"
            elif total == 1:
                message = "I see 1 object"
            else:
                message = f"I see {total} objects"
            print(f"VisionGuardian: {message}")

        elif key == ord('t'):
            # Tell time
            current_time = dt.datetime.now().strftime("%I:%M %p")
            message = f"The time is {current_time}"
            print(f"VisionGuardian: {message}")

        elif key == ord('h'):
            # Help
            print("\n" + "="*50)
            print("VisionGuardian Controls:")
            print("- 's': Describe what you see")
            print("- 'c': Count objects")
            print("- 't': Tell current time")
            print("- 'h': Show this help")
            print("- 'q': Quit program")
            print("="*50 + "\n")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("VisionGuardian shut down successfully.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        running = False
    except Exception as e:
        print(f"Error: {e}")
        running = False
