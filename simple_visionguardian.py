"""
Simple VisionGuardian - Working Version
Uses OpenCV Haar cascades for reliable face and object detection
"""

import cv2
import pyttsx3
import threading
import speech_recognition as sr
import datetime as dt
import time
import os

# ========== INITIALIZATION ========== #

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Load Haar cascades (these come with OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Text-to-speech setup
engine = pyttsx3.init()
engine.setProperty('rate', 160)
voices = engine.getProperty('voices')
if voices:
    engine.setProperty('voice', voices[0].id)

# Speech recognition
r = sr.Recognizer()
r.energy_threshold = 4000

# System variables
detected_objects = []
lock = threading.Lock()
running = True

# Simple object types we can detect
OBJECT_TYPES = {
    'face': 'person',
    'eyes': 'eyes'
}

def speak(text):
    """Simple speak function"""
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Speech error: {e}")

# ========== OBJECT DETECTION ========== #

def detect_objects(frame):
    """Simple object detection using Haar cascades"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    objects = []

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        objects.append('person')
        # Detect eyes in faces
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(20, 20))
        if len(eyes) > 0:
            objects.append('eyes')

    return objects, frame

# ========== SPEECH THREAD ========== #

def voice_loop():
    """Voice command processing"""
    global running
    speak("Vision Guardian started. Say 'what do you see' to get information.")

    while running:
        try:
            with sr.Microphone() as source:
                print("Listening...")
                audio = r.listen(source, timeout=5, phrase_time_limit=5)
                command = r.recognize_google(audio).lower()
                print(f"Heard: {command}")

                if "what do you see" in command or "what's there" in command:
                    with lock:
                        if detected_objects:
                            unique_objects = list(set(detected_objects))
                            speak(f"I can see: {', '.join(unique_objects)}")
                        else:
                            speak("I don't see any objects right now")

                elif "time" in command:
                    current_time = dt.datetime.now().strftime("%I:%M %p")
                    speak(f"The time is {current_time}")

                elif "exit" in command or "stop" in command:
                    speak("Goodbye!")
                    running = False
                    break

                elif "hello" in command or "hi" in command:
                    speak("Hello! I'm Vision Guardian, ready to help.")

        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            continue
        except Exception as e:
            print(f"Speech error: {e}")
            continue

# Start voice thread
threading.Thread(target=voice_loop, daemon=True).start()

# ========== MAIN LOOP ========== #

print("VisionGuardian starting... Press 'q' to quit")
print("Say 'what do you see?' to hear about detected objects")

while running:
    ret, frame = cap.read()
    if not ret:
        print("Camera error!")
        break

    # Detect objects
    objects, processed_frame = detect_objects(frame)

    # Update detected objects
    with lock:
        detected_objects = objects

    # Display info on frame
    if objects:
        unique_objects = list(set(objects))
        cv2.putText(processed_frame, f"Detected: {', '.join(unique_objects)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("VisionGuardian - Simple Detection", processed_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break

cap.release()
cv2.destroyAllWindows()
print("VisionGuardian stopped.")


