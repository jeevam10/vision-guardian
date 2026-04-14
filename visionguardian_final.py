"""
VisionGuardian - Fixed Working Version
Smart Object Detection System for Visually Impaired

FIXES:
1. Corrected import: speech_recognition (not SpeechRecognition)
2. Added proper error handling
3. Fixed threading issues
4. Improved performance
5. Added installation check
"""

import cv2
import pyttsx3
import threading
import datetime as dt
import time
from collections import Counter

# Check for speech_recognition
try:
    import speech_recognition as sr

    SPEECH_AVAILABLE = True
except ImportError:
    print("WARNING: speech_recognition not installed!")
    print("Install with: pip install SpeechRecognition")
    SPEECH_AVAILABLE = False

# ========== CONFIGURATION ========== #

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DETECTION_INTERVAL = 0.5  # seconds between detections
TTS_RATE = 160


# ========== INITIALIZATION ========== #

def initialize_camera():
    """Initialize camera with error handling"""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}")
        print("Troubleshooting:")
        print("1. Check if camera is connected")
        print("2. Try different camera index (0, 1, 2)")
        print("3. Close other apps using the camera")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print(f"✓ Camera {CAMERA_INDEX} opened successfully")
    return cap


def initialize_cascades():
    """Load Haar cascade classifiers"""
    try:
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        upperbody_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_upperbody.xml'
        )

        # Verify cascades loaded
        if face_cascade.empty() or eye_cascade.empty() or upperbody_cascade.empty():
            print("ERROR: Failed to load one or more cascade classifiers")
            return None, None, None

        print("✓ Haar cascades loaded successfully")
        return face_cascade, eye_cascade, upperbody_cascade

    except Exception as e:
        print(f"ERROR loading cascades: {e}")
        return None, None, None


def initialize_tts():
    """Initialize text-to-speech engine"""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', TTS_RATE)
        voices = engine.getProperty('voices')
        if voices:
            engine.setProperty('voice', voices[0].id)
        print("✓ Text-to-speech initialized")
        return engine
    except Exception as e:
        print(f"ERROR initializing TTS: {e}")
        return None


def initialize_speech_recognition():
    """Initialize speech recognition with PyAudio check"""
    if not SPEECH_AVAILABLE:
        return None

    try:
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 4000
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.8
        
        # Test if PyAudio is available by trying to access microphone
        try:
            with sr.Microphone() as test_mic:
                pass  # If this works, PyAudio is installed
            print("✓ Speech recognition initialized (PyAudio available)")
            return recognizer
        except OSError as e:
            if "PyAudio" in str(e) or "PortAudio" in str(e):
                print("⚠ PyAudio not properly installed - voice commands disabled")
                print("  Install PyAudio: pip install PyAudio")
                print("  Or use keyboard input instead (press 'h' for help)")
                return None
            else:
                raise
    except Exception as e:
        print(f"ERROR initializing speech recognition: {e}")
        return None


# ========== GLOBAL VARIABLES ========== #

cap = None
face_cascade = None
eye_cascade = None
upperbody_cascade = None
engine = None
recognizer = None

detected_objects = []
lock = threading.Lock()
running = True


# ========== SPEECH FUNCTIONS ========== #

def speak(text, interrupt=False):
    """Enhanced speak function with optional interruption"""
    global engine

    if engine is None:
        print(f"[SPEECH]: {text}")
        return

    try:
        if interrupt:
            engine.stop()
        print(f"[SPEAKING]: {text}")
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Speech error: {e}")


# ========== OBJECT DETECTION ========== #

def detect_objects(frame):
    """Detect faces, eyes, and upper bodies using Haar cascades"""
    global face_cascade, eye_cascade, upperbody_cascade

    if face_cascade is None or eye_cascade is None or upperbody_cascade is None:
        return [], frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    objects = []

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, "Person", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        objects.append('person')

        # Detect eyes within faces
        roi_gray = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(20, 20))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh),
                          (0, 255, 0), 2)
            objects.append('eyes')

    # Detect upper bodies
    upperbodies = upperbody_cascade.detectMultiScale(gray, 1.3, 5, minSize=(40, 40))
    for (x, y, w, h) in upperbodies:
        # Only add if not overlapping with face detection
        overlap = False
        for face in faces:
            if abs(x - face[0]) < 50 and abs(y - face[1]) < 50:
                overlap = True
                break
        if not overlap:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, "Person", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            objects.append('person')

    return objects, frame


# ========== VOICE COMMAND PROCESSING ========== #

def process_command(command):
    """Process voice commands and return appropriate response"""
    command = command.lower()

    if "what do you see" in command or "what's there" in command or "describe" in command:
        with lock:
            if detected_objects:
                counts = Counter(detected_objects)
                descriptions = []
                for obj, count in counts.items():
                    if count == 1:
                        descriptions.append(f"a {obj}")
                    else:
                        descriptions.append(f"{count} {obj}s")
                return f"I can see {', '.join(descriptions)}"
            else:
                return "I don't see any objects right now"

    elif "how many" in command:
        with lock:
            if detected_objects:
                counts = Counter(detected_objects)
                total = len(detected_objects)
                if total == 1:
                    return "I see one object"
                else:
                    return f"I see {total} objects"
            else:
                return "I don't see any objects"

    elif "time" in command or "what time" in command:
        current_time = dt.datetime.now().strftime("%I:%M %p")
        return f"The time is {current_time}"

    elif "hello" in command or "hi" in command:
        return "Hello! I'm Vision Guardian, ready to help you navigate."

    elif "exit" in command or "stop" in command or "quit" in command:
        return "GOODBYE"

    elif "help" in command:
        return "Say 'what do you see' to hear about objects, 'how many' to count objects, 'time' for current time, or 'exit' to quit."

    else:
        return "I didn't understand. Say 'help' for available commands."


# ========== SPEECH THREAD ========== #

def voice_loop():
    """Main voice interaction thread"""
    global running, recognizer

    if recognizer is None or not SPEECH_AVAILABLE:
        print("Voice commands disabled - using keyboard input instead")
        print("Press 'h' in video window for help")
        return

    speak("Vision Guardian is ready. Say 'what do you see' or 'help' for commands.")
    time.sleep(1)

    while running:
        try:
            with sr.Microphone() as source:
                print("Listening for commands...")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                command = recognizer.recognize_google(audio)
                print(f"Heard: {command}")

                response = process_command(command)

                if response == "GOODBYE":
                    speak("Goodbye! Shutting down Vision Guardian.")
                    running = False
                    break
                else:
                    speak(response)

        except OSError as e:
            if "PyAudio" in str(e) or "PortAudio" in str(e):
                print("PyAudio error - voice commands disabled")
                print("Use keyboard input instead (press 'h' for help)")
                break
            else:
                print(f"Microphone error: {e}")
                time.sleep(2)
                continue
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            print("Didn't catch that, try again...")
            continue
        except KeyboardInterrupt:
            break
        except Exception as e:
            # Don't spam errors - only print occasionally
            if "PyAudio" not in str(e):
                print(f"Speech recognition error: {e}")
            time.sleep(2)
            continue


# ========== MAIN LOOP ========== #

def main():
    """Main VisionGuardian loop"""
    global running, cap, face_cascade, eye_cascade, upperbody_cascade, engine, recognizer

    print("=" * 60)
    print("VisionGuardian - Smart Object Detection System")
    print("Based on research by Mayur Lahamage et al.")
    print("=" * 60)

    # Initialize all components
    print("\nInitializing components...")

    cap = initialize_camera()
    if cap is None:
        return False

    face_cascade, eye_cascade, upperbody_cascade = initialize_cascades()
    if face_cascade is None:
        cap.release()
        return False

    engine = initialize_tts()
    recognizer = initialize_speech_recognition()

    print("\n" + "=" * 60)
    print("Controls:")
    if SPEECH_AVAILABLE and recognizer is not None:
        print("VOICE COMMANDS:")
        print("- Say 'what do you see?' to hear detected objects")
        print("- Say 'how many?' to count objects")
        print("- Say 'time' for current time")
        print("- Say 'help' for commands")
        print("- Say 'exit' to quit")
    print("\nKEYBOARD COMMANDS (always available):")
    print("- Press 'w' - What do you see?")
    print("- Press 'c' - Count objects")
    print("- Press 't' - Tell time")
    print("- Press 'h' - Help")
    print("- Press 'q' - Quit")
    print("=" * 60 + "\n")

    # Start voice thread if available
    if SPEECH_AVAILABLE and recognizer is not None:
        voice_thread = threading.Thread(target=voice_loop, daemon=True)
        voice_thread.start()
        print("✓ Voice commands enabled")
    else:
        print("⚠ Voice commands disabled (install speech_recognition)")

    print("\nStarting video feed...\n")

    frame_count = 0
    last_detection_time = 0
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            print("Camera error! Check camera connection.")
            break

        frame_count += 1
        fps_frame_count += 1

        # Calculate FPS
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            current_fps = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time = time.time()

        # Detect objects every interval
        current_time = time.time()
        if current_time - last_detection_time > DETECTION_INTERVAL:
            objects, processed_frame = detect_objects(frame)
            with lock:
                detected_objects = objects
            last_detection_time = current_time
        else:
            processed_frame = frame

        # Add UI information
        height, width = processed_frame.shape[:2]

        # Status bar
        cv2.rectangle(processed_frame, (0, 0), (width, 40), (0, 0, 0), -1)
        if SPEECH_AVAILABLE and recognizer is not None:
            status_text = "VisionGuardian Active - Voice: Say 'help' | Keyboard: Press 'h'"
        else:
            status_text = "VisionGuardian Active - Keyboard: Press 'h' for help"
        cv2.putText(processed_frame, status_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # FPS display
        fps_text = f"FPS: {current_fps:.1f} | Frame: {frame_count}"
        cv2.putText(processed_frame, fps_text, (width - 200, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Object count display
        with lock:
            if detected_objects:
                counts = Counter(detected_objects)
                count_text = f"Objects: {dict(counts)}"
                cv2.putText(processed_frame, count_text, (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("VisionGuardian - Press 'h' for help, 'q' to quit", processed_frame)

        # Check for keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            running = False
            break
        elif key == ord('w'):  # What do you see?
            response = process_command("what do you see")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('c'):  # Count
            response = process_command("how many")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('t'):  # Time
            response = process_command("time")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('h'):  # Help
            response = process_command("help")
            if response != "GOODBYE":
                speak(response)

        # Print status every 100 frames
        if frame_count % 100 == 0:
            print(f"Status: Frame {frame_count} | FPS: {current_fps:.1f} | "
                  f"Objects: {len(detected_objects)}")

    # Cleanup
    print("\nShutting down...")
    running = False
    cap.release()
    cv2.destroyAllWindows()
    print("VisionGuardian shut down successfully.")
    return True


if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        running = False
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        exit(0)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback

        traceback.print_exc()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        exit(1)
