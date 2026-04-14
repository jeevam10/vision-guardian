# Vision Guardian

An assistive computer vision project for visually impaired users that combines real-time object detection, voice interaction, and spoken feedback.

## Status

This project is functional and being prepared for portfolio presentation. The current version demonstrates the core accessibility workflow, while future updates will focus on packaging, setup automation, and broader model support.

## Features

- Real-time camera-based detection
- Voice command support
- Text-to-speech feedback
- Basic and enhanced implementations
- OpenCV-based pipeline with optional advanced model integrations

## Tech Stack

- Python
- OpenCV
- SpeechRecognition
- pyttsx3
- Optional YOLO / MediaPipe enhancements

## Run Locally

```bash
pip install -r requirements.txt
python visionguardian_final.py
```

## Notes

- Large downloaded model files are excluded from version control to keep the repository lightweight.
- If advanced model files are missing, they can be downloaded locally during setup.

## Roadmap

- Add a reproducible setup script for model downloads
- Improve packaging and dependency setup
- Add lightweight tests for core detection modules
- Expand portfolio documentation and demo guidance
