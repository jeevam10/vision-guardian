# PyAudio Installation Guide for Windows

## Problem
If you see errors like:
- `Could not find PyAudio; check installation`
- `ModuleNotFoundError: No module named 'pyaudio'`

## Solution Options

### Option 1: Use Keyboard Commands (Easiest - Already Working!)
The system now works **perfectly without PyAudio** using keyboard commands:
- Press **'w'** - What do you see?
- Press **'c'** - Count objects
- Press **'t'** - Tell time
- Press **'h'** - Help
- Press **'q'** - Quit

**You don't need PyAudio to use VisionGuardian!**

---

### Option 2: Install PyAudio for Voice Commands

If you want voice commands, try these methods:

#### Method A: Direct pip install (may not work on Windows)
```bash
pip install PyAudio
```

#### Method B: Download pre-built wheel (Recommended for Windows)
1. Go to: https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
2. Download the wheel file matching your Python version:
   - For Python 3.10: `PyAudio-0.2.11-cp310-cp310-win_amd64.whl`
   - For Python 3.11: `PyAudio-0.2.11-cp311-cp311-win_amd64.whl`
3. Install it:
   ```bash
   pip install PyAudio-0.2.11-cp310-cp310-win_amd64.whl
   ```

#### Method C: Install Visual C++ Build Tools first
1. Download Visual C++ Build Tools from Microsoft
2. Install them
3. Then try: `pip install PyAudio`

---

## Current Status

✅ **VisionGuardian works WITHOUT PyAudio!**
- Object detection: ✅ Working
- Text-to-speech: ✅ Working  
- Keyboard commands: ✅ Working
- Voice commands: ⚠️ Requires PyAudio (optional)

The system is fully functional with keyboard input. PyAudio is only needed if you specifically want voice commands.

