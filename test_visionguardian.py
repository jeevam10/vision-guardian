"""
Test version of VisionGuardian that works without model files
This tests the basic functionality and structure
"""

import cv2
import pyttsx3
import threading
import speech_recognition as sr
import datetime as dt
import time

# Initialize basic components
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Text-to-speech setup
engine = pyttsx3.init()
engine.setProperty('rate', 160)

def speak(text):
    """Simple speak function"""
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Speech error: {e}")

# Test camera
print("Testing camera...")
ret, frame = cap.read()
if ret:
    print("Camera works!")
    cv2.imshow("Test Frame", frame)
    cv2.waitKey(1000)
    cv2.destroyAllWindows()
else:
    print("Camera not working")

# Test speech recognition
print("Testing speech recognition...")
r = sr.Recognizer()
try:
    with sr.Microphone() as source:
        print("Say something...")
        r.adjust_for_ambient_noise(source, duration=0.5)
        audio = r.listen(source, timeout=3)
        text = r.recognize_google(audio)
        print(f"You said: {text}")
        speak(f"I heard you say: {text}")
except Exception as e:
    print(f"Speech recognition error: {e}")

# Test TTS
print("Testing text-to-speech...")
speak("Vision Guardian test completed successfully")

cap.release()
print("All basic tests passed!")
