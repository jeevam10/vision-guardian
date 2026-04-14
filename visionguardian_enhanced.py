"""
VisionGuardian Enhanced - Advanced Object Detection System
Smart Object Detection System for Visually Impaired

ENHANCEMENTS:
1. YOLO v8 for state-of-the-art object detection (80+ object classes)
2. MediaPipe for accurate face/pose detection
3. Enhanced speech recognition with noise reduction
4. Better command processing and natural language understanding
5. Real-time distance estimation
6. Improved audio feedback

Based on research paper: VisionGuardian: The Smart Object Detection For The Visually Impaired
"""

import cv2
import pyttsx3
import threading
import datetime as dt
import time
import numpy as np
from collections import Counter
import math

# Check for advanced libraries
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("WARNING: YOLO not available. Install with: pip install ultralytics")

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("WARNING: MediaPipe not available. Install with: pip install mediapipe")

try:
    import speech_recognition as sr
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False
    print("WARNING: speech_recognition not available")

# ========== CONFIGURATION ========== #

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DETECTION_INTERVAL = 0.3  # Faster detection
TTS_RATE = 160
CONFIDENCE_THRESHOLD = 0.5  # YOLO confidence threshold

# Physical constants for distance estimation
FOCAL_LENGTH = 700
KNOWN_OBJECT_WIDTHS = {
    'person': 0.45, 'bottle': 0.08, 'chair': 0.40, 'cell phone': 0.15,
    'laptop': 0.30, 'book': 0.20, 'cup': 0.10, 'keyboard': 0.40,
    'remote': 0.15, 'car': 1.8, 'bus': 2.5, 'truck': 2.0,
    'bicycle': 0.5, 'motorcycle': 0.8, 'umbrella': 0.3
}

# ========== INITIALIZATION ========== #

def initialize_camera():
    """Initialize camera with error handling"""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("✓ Camera initialized")
    return cap

def initialize_yolo():
    """Initialize YOLO model for object detection"""
    if not YOLO_AVAILABLE:
        return None
    
    try:
        # YOLO will auto-download the model on first run
        model = YOLO('yolov8n.pt')  # nano version (fastest, good accuracy)
        print("✓ YOLO v8 model loaded (nano)")
        return model
    except Exception as e:
        print(f"ERROR loading YOLO: {e}")
        return None

def initialize_mediapipe():
    """Initialize MediaPipe for face detection"""
    if not MEDIAPIPE_AVAILABLE:
        return None
    
    try:
        mp_face = mp.solutions.face_detection
        face_detection = mp_face.FaceDetection(
            model_selection=1,  # 0=short range, 1=full range
            min_detection_confidence=0.5
        )
        print("✓ MediaPipe face detection initialized")
        return face_detection
    except Exception as e:
        print(f"ERROR loading MediaPipe: {e}")
        return None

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
    """Initialize speech recognition with enhanced settings"""
    if not SPEECH_AVAILABLE:
        return None

    try:
        recognizer = sr.Recognizer()
        
        # Enhanced settings for better accuracy
        recognizer.energy_threshold = 3000  # Lower threshold for better sensitivity
        recognizer.dynamic_energy_threshold = True
        recognizer.dynamic_energy_adjustment_damping = 0.15
        recognizer.pause_threshold = 0.8
        recognizer.operation_timeout = None
        recognizer.phrase_threshold = 0.3
        recognizer.non_speaking_duration = 0.5
        
        # Test microphone access
        try:
            with sr.Microphone() as test_mic:
                print("✓ Speech recognition initialized (PyAudio available)")
                return recognizer
        except OSError:
            print("⚠ PyAudio not available - voice commands disabled")
            return None
    except Exception as e:
        print(f"ERROR initializing speech recognition: {e}")
        return None

# ========== GLOBAL VARIABLES ========== #

cap = None
yolo_model = None
face_detection = None
engine = None
recognizer = None

detected_objects = []
object_distances = {}
object_positions = {}
lock = threading.Lock()
running = True

# ========== SPEECH FUNCTIONS ========== #

def speak(text, interrupt=False):
    """Enhanced speak function"""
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

def calculate_distance(known_width, focal_length, pixel_width):
    """Calculate distance to object using similar triangles"""
    if pixel_width == 0:
        return 0
    return (known_width * focal_length) / pixel_width

def detect_objects_yolo(frame):
    """Detect objects using YOLO v8"""
    global yolo_model
    
    if yolo_model is None:
        return [], {}, {}, frame

    objects = []
    distances = {}
    positions = {}
    
    try:
        # Run YOLO inference
        results = yolo_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        
        # Process results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get class name
                class_id = int(box.cls[0])
                class_name = yolo_model.names[class_id]
                confidence = float(box.conf[0])
                
                # Get bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                width = x2 - x1
                height = y2 - y1
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Calculate distance if we know the object width
                distance = 0
                if class_name in KNOWN_OBJECT_WIDTHS:
                    known_width = KNOWN_OBJECT_WIDTHS[class_name]
                    distance = calculate_distance(known_width, FOCAL_LENGTH, width)
                    distances[class_name] = distance
                
                # Store position (center)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                positions[class_name] = ((center_x, center_y), (width, height))
                
                # Add label
                label = f"{class_name} {confidence:.2f}"
                if distance > 0:
                    label += f" {distance:.1f}m"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                objects.append(class_name)
        
        return objects, distances, positions, frame
    except Exception as e:
        print(f"YOLO detection error: {e}")
        return [], {}, {}, frame

def detect_faces_mediapipe(frame):
    """Detect faces using MediaPipe"""
    global face_detection
    
    if face_detection is None:
        return [], frame

    objects = []
    
    try:
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        if results.detections:
            h, w = frame.shape[:2]
            for detection in results.detections:
                # Get bounding box
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 2)
                cv2.putText(frame, "Face", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
                objects.append('person')
        
        return objects, frame
    except Exception as e:
        print(f"MediaPipe detection error: {e}")
        return [], frame

def detect_objects_combined(frame):
    """Combine YOLO and MediaPipe detections"""
    # Use YOLO for general objects
    yolo_objects, yolo_distances, yolo_positions, frame = detect_objects_yolo(frame)
    
    # Use MediaPipe for better face detection
    face_objects, frame = detect_faces_mediapipe(frame)
    
    # Combine results
    all_objects = yolo_objects + face_objects
    all_distances = yolo_distances.copy()
    all_positions = yolo_positions.copy()
    
    return all_objects, all_distances, all_positions, frame

# ========== VOICE COMMAND PROCESSING ========== #

def process_command(command):
    """Enhanced command processing with better natural language understanding"""
    command = command.lower().strip()
    
    # Object detection queries
    if any(phrase in command for phrase in ["what do you see", "what's there", "describe", "what can you see", "tell me what you see"]):
        with lock:
            if detected_objects:
                counts = Counter(detected_objects)
                descriptions = []
                for obj, count in counts.items():
                    if count == 1:
                        descriptions.append(f"a {obj}")
                    else:
                        descriptions.append(f"{count} {obj}s")
                
                # Add distance info if available
                distance_info = []
                for obj in set(detected_objects):
                    if obj in object_distances:
                        dist = object_distances[obj]
                        steps = max(1, int(dist / 0.3))  # Convert meters to steps
                        distance_info.append(f"{obj} is about {steps} steps away")
                
                response = f"I can see {', '.join(descriptions)}"
                if distance_info:
                    response += f". {', '.join(distance_info)}"
                return response
            else:
                return "I don't see any objects right now"

    # Counting queries
    elif any(phrase in command for phrase in ["how many", "count", "number of"]):
        with lock:
            if detected_objects:
                counts = Counter(detected_objects)
                total = len(detected_objects)
                
                # Check if asking about specific object
                for obj in counts.keys():
                    if obj in command:
                        count = counts[obj]
                        if count == 1:
                            return f"I see one {obj}"
                        else:
                            return f"I see {count} {obj}s"
                
                # General count
                if total == 1:
                    return "I see one object"
                else:
                    unique_count = len(set(detected_objects))
                    return f"I see {total} objects total, including {unique_count} different types"
            else:
                return "I don't see any objects"

    # Distance queries
    elif any(phrase in command for phrase in ["how far", "distance", "how close"]):
        with lock:
            if object_distances:
                # Check if asking about specific object
                for obj in object_distances.keys():
                    if obj in command:
                        dist = object_distances[obj]
                        steps = max(1, int(dist / 0.3))
                        return f"The {obj} is about {dist:.1f} meters away, or approximately {steps} steps"
                
                # List all distances
                distance_list = []
                for obj, dist in object_distances.items():
                    steps = max(1, int(dist / 0.3))
                    distance_list.append(f"{obj} at {steps} steps")
                return f"Distances: {', '.join(distance_list)}"
            else:
                return "I can't determine distances to the objects I see"

    # Time queries
    elif any(phrase in command for phrase in ["time", "what time", "current time"]):
        current_time = dt.datetime.now().strftime("%I:%M %p")
        return f"The time is {current_time}"

    # Greetings
    elif any(phrase in command for phrase in ["hello", "hi", "hey", "greetings"]):
        return "Hello! I'm Vision Guardian, ready to help you navigate your environment."

    # Exit
    elif any(phrase in command for phrase in ["exit", "stop", "quit", "shut down", "goodbye"]):
        return "GOODBYE"

    # Help
    elif "help" in command:
        return ("Available commands: 'what do you see' for object description, "
                "'how many' to count objects, 'how far' for distances, "
                "'time' for current time, 'exit' to quit")

    else:
        return "I didn't understand that command. Say 'help' for available commands."

# ========== SPEECH THREAD ========== #

def voice_loop():
    """Enhanced voice interaction with better noise handling"""
    global running, recognizer

    if recognizer is None or not SPEECH_AVAILABLE:
        print("Voice commands disabled - using keyboard input")
        return

    speak("Vision Guardian enhanced is ready. I can detect many objects and understand natural speech.")
    time.sleep(1)

    while running:
        try:
            with sr.Microphone() as source:
                # Adjust for ambient noise (better calibration)
                print("Calibrating microphone for ambient noise...")
                recognizer.adjust_for_ambient_noise(source, duration=1.0)
                print("Listening for commands...")
                
                # Listen with better settings
                audio = recognizer.listen(
                    source,
                    timeout=5,
                    phrase_time_limit=7  # Longer phrases
                )
                
                # Try multiple recognition engines for better accuracy
                try:
                    command = recognizer.recognize_google(audio, language='en-US')
                except sr.UnknownValueError:
                    # Try with different language settings
                    try:
                        command = recognizer.recognize_google(audio, language='en-IN')
                    except:
                        print("Could not understand audio")
                        continue
                
                print(f"Heard: {command}")

                response = process_command(command)

                if response == "GOODBYE":
                    speak("Goodbye! Shutting down Vision Guardian.")
                    running = False
                    break
                else:
                    speak(response)

        except OSError as e:
            if "PyAudio" in str(e):
                print("PyAudio error - voice commands disabled")
                break
            else:
                print(f"Microphone error: {e}")
                time.sleep(2)
                continue
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            print("Didn't catch that, try speaking more clearly...")
            continue
        except KeyboardInterrupt:
            break
        except Exception as e:
            if "PyAudio" not in str(e):
                print(f"Speech recognition error: {e}")
            time.sleep(2)
            continue

# ========== MAIN LOOP ========== #

def main():
    """Main VisionGuardian enhanced loop"""
    global running, cap, yolo_model, face_detection, engine, recognizer
    global detected_objects, object_distances, object_positions

    print("=" * 70)
    print("VisionGuardian Enhanced - Advanced Object Detection System")
    print("Based on research by Mayur Lahamage, Jeevam Chivate, Lokesh Khedekar")
    print("=" * 70)

    # Initialize components
    print("\nInitializing enhanced components...")
    
    cap = initialize_camera()
    if cap is None:
        return False

    yolo_model = initialize_yolo()
    face_detection = initialize_mediapipe()
    engine = initialize_tts()
    recognizer = initialize_speech_recognition()

    print("\n" + "=" * 70)
    print("ENHANCED FEATURES:")
    if yolo_model:
        print("✓ YOLO v8: Detecting 80+ object classes")
    if face_detection:
        print("✓ MediaPipe: Advanced face detection")
    if engine:
        print("✓ Text-to-Speech: Audio feedback enabled")
    if recognizer:
        print("✓ Speech Recognition: Enhanced voice commands")
    print("\nCONTROLS:")
    if recognizer:
        print("VOICE: Say 'what do you see', 'how many', 'how far', 'time', 'help', 'exit'")
    print("KEYBOARD: Press 'w' (what), 'c' (count), 'd' (distance), 't' (time), 'h' (help), 'q' (quit)")
    print("=" * 70 + "\n")

    # Start voice thread
    if SPEECH_AVAILABLE and recognizer is not None:
        voice_thread = threading.Thread(target=voice_loop, daemon=True)
        voice_thread.start()
        print("✓ Voice commands enabled")
    else:
        print("⚠ Voice commands disabled - use keyboard input")

    print("\nStarting enhanced video feed...\n")

    frame_count = 0
    last_detection_time = 0
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            print("Camera error!")
            break

        frame_count += 1
        fps_frame_count += 1

        # Calculate FPS
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            current_fps = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time = time.time()

        # Detect objects
        current_time = time.time()
        if current_time - last_detection_time > DETECTION_INTERVAL:
            objects, distances, positions, processed_frame = detect_objects_combined(frame)
            with lock:
                detected_objects = objects
                object_distances = distances
                object_positions = positions
            last_detection_time = current_time
        else:
            processed_frame = frame

        # Add UI
        height, width = processed_frame.shape[:2]
        cv2.rectangle(processed_frame, (0, 0), (width, 50), (0, 0, 0), -1)
        
        status_text = "VisionGuardian Enhanced - Press 'h' for help"
        cv2.putText(processed_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        fps_text = f"FPS: {current_fps:.1f}"
        cv2.putText(processed_frame, fps_text, (width - 100, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Object info
        with lock:
            if detected_objects:
                counts = Counter(detected_objects)
                unique_objects = len(set(detected_objects))
                info_text = f"Objects: {unique_objects} types, {len(detected_objects)} total"
                cv2.putText(processed_frame, info_text, (10, height - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("VisionGuardian Enhanced - Press 'q' to quit", processed_frame)

        # Keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            running = False
            break
        elif key == ord('w'):
            response = process_command("what do you see")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('c'):
            response = process_command("how many")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('d'):
            response = process_command("how far")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('t'):
            response = process_command("time")
            if response != "GOODBYE":
                speak(response)
        elif key == ord('h'):
            response = process_command("help")
            if response != "GOODBYE":
                speak(response)

        # Status updates
        if frame_count % 100 == 0:
            with lock:
                print(f"Status: Frame {frame_count} | FPS: {current_fps:.1f} | "
                      f"Objects: {len(set(detected_objects))} types")

    # Cleanup
    print("\nShutting down...")
    running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    print("VisionGuardian Enhanced shut down successfully.")
    return True

if __name__ == "__main__":
    try:
        success = main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        running = False
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        running = False

