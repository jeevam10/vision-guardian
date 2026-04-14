"""
VisionGuardian - Smart Object Detection System for Visually Impaired
Based on research paper: VisionGuardian: The Smart Object Detection For The Visually Impaired

This system uses:
- SSD MobileNet for object detection
- Speech recognition for voice commands
- Text-to-speech for audio feedback
- Distance calculation for spatial awareness
- Two modes: Conversation and Guidance
"""

import math
import cv2
import pyttsx3
import threading
import speech_recognition as sr
import datetime as dt
import os
import numpy as np
from collections import Counter
import time

# ========== INITIALIZATION ========== #

thres = 0.45  # Detection threshold for better accuracy
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height

# Speech recognition setup
r = sr.Recognizer()
r.energy_threshold = 4000
r.dynamic_energy_threshold = True
r.pause_threshold = 0.8

# Load COCO class names
classNames = []
try:
    with open('coco.names', 'rt') as f:
        classNames = f.read().rstrip('\n').split('\n')
    print(f"Loaded {len(classNames)} object classes")
except FileNotFoundError:
    print("Error: coco.names file not found. Please ensure the model files are in the correct directory.")
    exit(1)

# Load SSD model - try OpenCV's built-in model first, then downloaded files
model_loaded = False

# Try OpenCV's built-in SSD MobileNet v2 model (simpler and more reliable)
try:
    # Check if OpenCV has the built-in models
    import cv2.data
    model_path = cv2.samples.findFile('ssd_mobilenet_v2_coco_2018_03_29.pb')
    config_path = cv2.samples.findFile('ssd_mobilenet_v2_coco_2018_03_29.pbtxt')

    if os.path.exists(model_path) and os.path.exists(config_path):
        net = cv2.dnn_DetectionModel(config_path, model_path)
        net.setInputSize(300, 300)
        net.setInputScale(1.0/127.5)
        net.setInputMean((127.5, 127.5, 127.5))
        net.setInputSwapRB(True)
        print("Using OpenCV built-in SSD MobileNet v2 model")
        model_loaded = True
except:
    pass

# If built-in model fails, try our downloaded files
if not model_loaded:
    try:
        net = cv2.dnn_DetectionModel('frozen_inference_graph.pb', 'ssd_mobilenet_v2_coco_2018_03_29.pbtxt')
        net.setInputSize(300, 300)
        net.setInputScale(1.0/127.5)
        net.setInputMean((127.5, 127.5, 127.5))
        net.setInputSwapRB(True)
        print("Using downloaded SSD MobileNet v2 model")
        model_loaded = True
    except Exception as e:
        print(f"Error loading downloaded model: {e}")

if not model_loaded:
    print("Could not load any SSD model. Please ensure OpenCV is properly installed.")
    print("You can also download model files manually from TensorFlow model zoo.")
    exit(1)

print("SSD model loaded successfully")

# Text-to-speech setup
engine = pyttsx3.init()
engine.setProperty('rate', 160)  # Slightly faster for better responsiveness
voices = engine.getProperty('voices')
if voices:
    engine.setProperty('voice', voices[0].id)  # Use first available voice

# System variables
detected_objects = []  # list of labels each frame
object_distance = {}  # latest meter-distance per label
object_positions = {}  # position in frame (x,y) and size
lock = threading.Lock()
running = True

# Command keywords
countable = ["how many", "many", "how much", "count", "counts", "counting",
             "number of", "number", "numbers", "there", "distinct", "what"]
distance_kw = ["distance", "between", "distance between", "far", "how far"]
specifiable = ["person", "people", "man", "woman", "child", "bottle", "car",
               "cell phone", "chair", "tv", "monitor", "laptop", "table",
               "mouse", "remote", "keyboard", "book", "cup"]
navigation_kw = ["guide me", "how to reach", "how to get", "pick up", "get the",
                 "take the", "bring me", "where is", "find the", "locate"]

# Command flags
f_count = False
f_dist = False
f_nav = False
f_spec = [False, ""]
is_question = False
do_greet = False

# Physical constants
FOCAL_LENGTH = 700
KNOWN_FACE_WIDTH = 0.15  # meters
KNOWN_OBJECT_WIDTHS = {
    "person": 0.45,
    "bottle": 0.08,
    "chair": 0.40,
    "cell phone": 0.15,
    "laptop": 0.30,
    "book": 0.20,
    "cup": 0.10,
    "keyboard": 0.40,
    "remote": 0.15,
    "car": 1.8,
    "bus": 2.5
}

STEP_LENGTH = 0.3  # meters per step
FRAME_CENTER = (320, 240)  # Center of the frame

# Guidance mode thresholds
DANGER_DISTANCE = 2.0  # meters
OBSTACLE_DISTANCE = 1.5  # meters
CROSSING_SAFE_DISTANCE = 5.0  # meters
GUIDANCE_UPDATE_INTERVAL = 2.0  # seconds

# System mode (0: conversation mode, 1: guidance mode)
system_mode = 0
mode_lock = threading.Lock()

def speak(text, wait=False, priority=False):
    """Enhanced speech function with priority interrupt"""
    try:
        if priority:
            engine.stop()  # Interrupt current speech
        engine.say(text)
        if wait:
            engine.runAndWait()
        else:
            engine.startLoop(False)
            engine.iterate()
            engine.endLoop()
    except Exception as e:
        print(f"Speech error: {e}")

# ========== MODE SELECTION ========== #

def select_mode():
    """Mode selection at startup"""
    global system_mode
    speak("Welcome to Vision Guardian. Please choose your mode.")
    speak("Say 'conversation mode' for interactive commands, or 'guidance mode' for continuous assistance.")

    mic = sr.Microphone()
    mode_selected = False
    while not mode_selected and running:
        try:
            with mic as source:
                print("Listening for mode selection...")
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(source, timeout=5, phrase_time_limit=5)
                cmd = r.recognize_google(audio).lower()
                print("Mode selection heard:", cmd)

                if "conversation" in cmd or "interactive" in cmd or "command" in cmd:
                    with mode_lock:
                        system_mode = 0
                    speak("Conversation mode activated. You can now give me commands.")
                    mode_selected = True
                elif "guidance" in cmd or "continuous" in cmd or "assistance" in cmd:
                    with mode_lock:
                        system_mode = 1
                    speak("Guidance mode activated. I will now help you navigate your environment.")
                    mode_selected = True
                else:
                    speak("I didn't understand. Please say 'conversation mode' or 'guidance mode'.")
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            speak("Sorry, I didn't catch that. Please say 'conversation mode' or 'guidance mode'.")
            continue
        except Exception as e:
            print("Error:", e)
            continue

# ========== GUIDANCE MODE FUNCTIONS ========== #

def guidance_loop():
    """Continuous guidance mode"""
    last_guidance_time = 0
    last_detected_objects = []
    last_obstacle_warning_time = 0
    last_traffic_warning_time = 0
    last_path_clear_time = 0

    while running:
        with mode_lock:
            if system_mode == 0:  # Skip if not in guidance mode
                time.sleep(1)
                continue

        current_time = time.time()

        with lock:
            current_objs = detected_objects.copy()
            current_dists = object_distance.copy()
            current_pos = object_positions.copy()

        # Skip if no objects detected
        if not current_objs:
            if current_time - last_path_clear_time > 10:  # Announce path clear every 10s
                speak("Path is clear. You may proceed.", priority=True)
                last_path_clear_time = current_time
            time.sleep(0.5)
            continue

        # Check for immediate dangers (moving vehicles)
        vehicles = [obj for obj in current_objs if obj in ["car", "bus", "truck"]]
        for vehicle in vehicles:
            if vehicle in current_dists and current_dists[vehicle] < DANGER_DISTANCE:
                if current_time - last_traffic_warning_time > 3:  # Throttle warnings
                    speak(f"Warning! {vehicle} approaching at {current_dists[vehicle]:.1f} meters. Please stop!", priority=True)
                    last_traffic_warning_time = current_time

        # Check for obstacles
        obstacles = [obj for obj in current_objs if obj in ["chair", "table", "person"]]
        for obstacle in obstacles:
            if obstacle in current_dists and current_dists[obstacle] < OBSTACLE_DISTANCE:
                if current_time - last_obstacle_warning_time > 3:  # Throttle warnings
                    pos = current_pos.get(obstacle, (FRAME_CENTER, (0, 0)))[0]
                    direction = "straight ahead"
                    if pos[0] < FRAME_CENTER[0] - 100:
                        direction = "to your left"
                    elif pos[0] > FRAME_CENTER[0] + 100:
                        direction = "to your right"
                    speak(f"Obstacle detected: {obstacle} {direction} at {current_dists[obstacle]:.1f} meters.", priority=True)
                    last_obstacle_warning_time = current_time

        # Provide general guidance updates periodically
        if current_time - last_guidance_time > GUIDANCE_UPDATE_INTERVAL:
            # Detect if user might be trying to cross a road
            if "car" in current_objs or "bus" in current_objs:
                closest_vehicle_dist = min(
                    [current_dists[obj] for obj in current_objs if obj in ["car", "bus"] and obj in current_dists],
                    default=100)
                if closest_vehicle_dist < CROSSING_SAFE_DISTANCE:
                    speak("Vehicles detected nearby. Not safe to cross.", priority=True)
                else:
                    speak("No nearby vehicles detected. Safe to cross if clear.", priority=True)

            # Detect open path
            if not obstacles and not vehicles:
                speak("Path is clear. You may proceed straight.", priority=True)

            last_guidance_time = current_time
        time.sleep(0.5)

# ========== COMMAND PARSING ========== #

def parse_command(cmd: str):
    """Parse voice commands"""
    global f_count, f_dist, f_nav, f_spec, is_question, do_greet

    # reset flags
    f_count = f_dist = f_nav = is_question = do_greet = False
    f_spec = [False, ""]

    cmd = cmd.lower()

    w = cmd.split()

    # Check for mode change requests
    if "conversation mode" in cmd or "interactive mode" in cmd:
        with mode_lock:
            system_mode = 0
        speak("Switched to conversation mode. You can now give me commands.")
        return

    elif "guidance mode" in cmd or "continuous mode" in cmd:
        with mode_lock:
            system_mode = 1
        speak("Switched to guidance mode. I will now help you navigate your environment.")
        return

    # greeting?
    if any(g in cmd for g in ("hello", "hi", "hey", "greetings")):
        do_greet = True
        return

    # question?
    if w and w[0] in ("is", "are", "do", "does", "can", "could", "would", "will", "what's", "what"):
        is_question = True

    # flags
    if any(kw in cmd for kw in countable):
        f_count = True

    if any(kw in cmd for kw in distance_kw):
        f_dist = True

    if any(kw in cmd for kw in navigation_kw):
        f_nav = True

    # Handle object specification
    object_mapping = {
        "people": "person",
        "persons": "person",
        "men": "person",
        "women": "person",
        "children": "person",
        "bottles": "bottle",
        "cars": "car",
        "phones": "cell phone",
        "mobile": "cell phone",
        "chairs": "chair",
        "tvs": "tv",
        "monitors": "monitor",
        "laptops": "laptop",
        "tables": "table",
        "mice": "mouse",
        "remotes": "remote",
        "keyboards": "keyboard",
        "books": "book",
        "cups": "cup",
        "glass": "cup"
    }

    for obj in specifiable + list(object_mapping.keys()):
        if obj in cmd:
            f_spec = [True, object_mapping.get(obj, obj)]
            break

# ========== NAVIGATION FUNCTIONS ========== #

def get_direction_instructions(obj_position, obj_size, distance):
    """Generate navigation instructions"""
    x, y = obj_position
    width, height = obj_size

    # Calculate horizontal direction
    if x < FRAME_CENTER[0] - 100:
        h_dir = "to your left"
        h_steps = int((FRAME_CENTER[0] - x) / 50)
    elif x > FRAME_CENTER[0] + 100:
        h_dir = "to your right"
        h_steps = int((x - FRAME_CENTER[0]) / 50)
    else:
        h_dir = "straight ahead"
        h_steps = 0

    # Calculate vertical direction
    steps = max(1, int(distance / STEP_LENGTH))

    # Determine size category
    obj_area = width * height
    if obj_area > 40000:
        size_note = "This is a large object, you may need both hands"
    elif obj_area > 10000:
        size_note = "This is a medium-sized object"
    else:
        size_note = "This is a small object, be careful when grasping"

    instructions = []
    if h_steps > 0:
        instructions.append(f"Turn about {h_steps * 5} degrees {h_dir.split()[-1]}")
    instructions.append(f"Walk {steps} steps forward")
    instructions.append("The object is at or above eye level")
    instructions.append(size_note)

    # Add approach guidance
    if distance > 1.0:
        close_steps = int((distance - 1.0) / STEP_LENGTH)
        if close_steps > 0:
            instructions.insert(-2, f"After {close_steps} steps, slow down and extend your hands")

    return instructions

def guide_to_object(obj_name):
    """Provide step-by-step guidance"""
    with lock:
        if obj_name not in object_positions:
            speak(f"I don't see any {obj_name} right now.")
            return

        position, size = object_positions[obj_name]
        distance = object_distance.get(obj_name, 0)

    instructions = get_direction_instructions(position, size, distance)
    speak(f"I found the {obj_name} about {int(distance / STEP_LENGTH)} steps away. Here's how to reach it:")

    for i, instruction in enumerate(instructions, 1):
        speak(f"Step {i}: {instruction}")
        time.sleep(1.5)  # Pause between instructions

    speak(f"You should now be near the {obj_name}. Carefully extend your hands to locate it.")

# ========== SPEECH THREAD ========== #

def voice_loop():
    """Main voice interaction thread"""
    global running

    # First select the mode
    select_mode()

    mic = sr.Microphone()
    with mic as source:
        r.adjust_for_ambient_noise(source, duration=0.5)

    while running:
        with mode_lock:
            current_mode = system_mode

        # Skip command processing in guidance mode
        if current_mode == 1:
            time.sleep(1)
            continue

        try:
            with mic as source:
                print("Listening...")
                audio = r.listen(source, timeout=5, phrase_time_limit=7)
                cmd = r.recognize_google(audio).lower()
                print("Heard:", cmd)

        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            speak("Sorry, I didn't catch that. Could you repeat?")
            continue
        except Exception as e:
            print("Error:", e)
            continue

        parse_command(cmd)

        # Process commands
        if do_greet:
            now = dt.datetime.now()
            part = "morning" if now.hour < 12 else "afternoon" if now.hour < 18 else "evening"
            speak(f"Good {part}, it's {now.strftime('%I:%M %p')}. How can I help you?")
            continue

        if f_nav and f_spec[0]:
            obj = f_spec[1]
            guide_to_object(obj)
            continue

        if is_question and f_spec[0]:
            obj = f_spec[1]
            with lock:
                present = obj in detected_objects
                dist = object_distance.get(obj, None)

            if present:
                if dist is not None:
                    steps = max(1, math.floor(dist / STEP_LENGTH))
                    speak(f"Yes, there {'is' if obj == 'person' else 'are'} {f'a {obj}' if obj == 'person' else f'some {obj}s'} about {steps} steps away.")
                    time.sleep(1)
                    speak("Would you like me to guide you to it?", wait=False)
                else:
                    speak(f"Yes, I see {f'a {obj}' if obj == 'person' else f'some {obj}s'} but I can't determine the distance.")
            else:
                speak(f"No, I don't see any {obj}s right now.")
            continue

        if f_count:
            with lock:
                objs = list(detected_objects)

            if f_spec[0]:
                obj = f_spec[1]
                cnt = objs.count(obj)
                if cnt == 0:
                    speak(f"I don't see any {obj}s.")
                elif cnt == 1:
                    speak(f"I see one {obj}.")
                    if obj in object_distance:
                        time.sleep(1)
                        speak("Would you like me to guide you to it?", wait=False)
                else:
                    speak(f"I see {cnt} {obj}s.")
                    if obj in object_distance:
                        time.sleep(1)
                        speak("I can guide you to the closest one if you'd like.", wait=False)
            else:
                total = len(objs)
                if total == 0:
                    speak("I don't see any objects right now.")
                else:
                    ctr = Counter(objs)
                    parts = []
                    for lbl, n in ctr.items():
                        if n == 1:
                            parts.append(f"a {lbl}")
                        else:
                            parts.append(f"{n} {lbl}s")
                    speak("I can see " + ", ".join(parts) + ".")
                    if len(set(objs)) > 0:
                        time.sleep(1)
                        speak("Would you like me to guide you to any of these?", wait=False)
            continue

        if f_dist:
            with lock:
                dm = dict(object_distance)

            if not dm:
                speak("I don't see any objects to measure distance.")
            else:
                if f_spec[0]:
                    obj = f_spec[1]
                    if obj in dm:
                        steps = max(1, math.floor(dm[obj] / STEP_LENGTH))
                        speak(f"The {obj} is about {steps} steps away.")
                        time.sleep(1)
                        speak("Would you like directions to reach it?", wait=False)
                    else:
                        speak(f"I can see {obj}s but can't determine their distance.")
                else:
                    parts = []
                    for obj, dist in dm.items():
                        steps = max(1, math.floor(dist / STEP_LENGTH))
                        parts.append(f"{obj} at {steps} steps")
                    speak("Distances: " + ", ".join(parts))
            continue

        if any(k in cmd for k in ("see", "detect", "what can you see", "what's there")):
            with lock:
                uniq = sorted(set(detected_objects))

            if not uniq:
                speak("I don't see any objects right now.")
            else:
                ctr = Counter(uniq)
                items = []
                for obj, count in ctr.items():
                    if count == 1:
                        items.append(f"a {obj}")
                    else:
                        items.append(f"{count} {obj}s")
                speak("Right now I can see " + ", ".join(items) + ".")
                if uniq:
                    time.sleep(1)
                    speak("Would you like me to guide you to any of these?", wait=False)
            continue

        if "time" in cmd:
            speak("The time is " + dt.datetime.now().strftime("%I:%M %p"))
            continue

        if any(k in cmd for k in ("exit", "quit", "stop", "shut down")):
            speak("Goodbye! Shutting down Vision Guardian.")
            running = False
            break

        # Fallback
        speak("Sorry, I didn't understand that command. Can you try again?")

# Start threads
threading.Thread(target=voice_loop, daemon=True).start()
threading.Thread(target=guidance_loop, daemon=True).start()

# ========== MAIN DETECTION LOOP ========== #

def calculate_distance(known_width, focal_length, per_width):
    """Calculate distance using similar triangles"""
    if per_width == 0:
        return 0
    return (known_width * focal_length) / per_width

print("VisionGuardian starting up...")
print("Press 'q' in the video window to quit")

while running:
    ret, img = cap.read()
    if not ret:
        print("Camera error - check camera connection")
        break

    # Perform object detection
    classIds, confs, boxes = net.detect(img, confThreshold=thres)

    current_objs = []
    current_dists = {}
    current_positions = {}

    if len(classIds) > 0:
        for cid, conf, box in zip(classIds.flatten(), confs.flatten(), boxes):
            lbl = classNames[cid - 1].lower()

            # Skip unwanted detections
            if lbl not in [x.lower() for x in specifiable + ["car", "bus", "truck"]]:
                continue

            # Get appropriate known width for distance calculation
            known_width = KNOWN_OBJECT_WIDTHS.get(lbl, KNOWN_FACE_WIDTH)
            dist = calculate_distance(known_width, FOCAL_LENGTH, box[2])

            # Store object data
            center_x = box[0] + box[2] // 2
            center_y = box[1] + box[3] // 2
            size = (box[2], box[3])

            current_objs.append(lbl)
            current_dists[lbl] = dist
            current_positions[lbl] = ((center_x, center_y), size)

            # Visualization
            cv2.rectangle(img, box, (0, 255, 0), 2)
            cv2.putText(img, f"{lbl} {dist:.2f}m",
                        (box[0], box[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Draw center point
            cv2.circle(img, (center_x, center_y), 5, (0, 0, 255), -1)

    # Draw frame center
    cv2.circle(img, FRAME_CENTER, 5, (255, 0, 0), -1)

    # Update shared data
    with lock:
        detected_objects = current_objs
        object_distance = current_dists
        object_positions = current_positions

    cv2.imshow("VisionGuardian - Object Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("VisionGuardian shut down.")
