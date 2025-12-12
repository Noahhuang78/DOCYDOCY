# local_medication_pipeline.py - Version with Acknowledgment

import tempfile
import sounddevice as sd
import soundfile as sf
import requests
import json
import numpy as np
import time
import sys
import re
import subprocess
import os 
import pyttsx3 
import datetime 
from datetime import timedelta 
from PIL import Image, ImageDraw, ImageFont

# Change to fb1 if needed
FB = "fb0"
FBDEV = f"/dev/{FB}"
SYSFS_VSIZE = f"/sys/class/graphics/{FB}/virtual_size"

def get_resolution():
    with open(SYSFS_VSIZE) as f:
        w, h = f.read().strip().split(",")
    return int(w), int(h)


def rgb_to_565(r, g, b, swap_bytes=True):
    """Convert 24-bit RGB to RGB565."""
    v = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    hi = (v >> 8) & 0xFF
    lo = v & 0xFF
    return bytes([lo, hi]) if swap_bytes else bytes([hi, lo])


def draw_text_to_fb(text, fg=(255, 255, 255), bg=(0, 0, 0)):
    width, height = get_resolution()

    # 1. Create background
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # 2. Load font
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24
        )
    except:
        font = ImageFont.load_default()

    # 3. WORD WRAP: Break long text into multiple lines
    max_line_width = width - 40  # 20px margin on each side
    
    def wrap_text(text, font, max_width):
        """Wrap text to fit within max_width pixels."""
        lines = []
        paragraphs = text.split('\n')  # Respect existing newlines
        
        for paragraph in paragraphs:
            words = paragraph.split(' ')
            current_line = []
            
            for word in words:
                test_line = ' '.join(current_line + [word])
                bbox = draw.textbbox((0, 0), test_line, font=font)
                line_width = bbox[2] - bbox[0]
                
                if line_width <= max_width:
                    current_line.append(word)
                else:
                    if current_line:
                        lines.append(' '.join(current_line))
                        current_line = [word]
                    else:
                        # Single word too long, add it anyway
                        lines.append(word)
            
            if current_line:
                lines.append(' '.join(current_line))
        
        return lines

    wrapped_lines = wrap_text(text, font, max_line_width)

    # 4. Calculate total height
    line_heights = []
    for line in wrapped_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        h = bbox[3] - bbox[1]
        line_heights.append(h)

    total_h = sum(line_heights)

    # 5. Start Y position (centered vertically)
    y = (height - total_h) // 2

    # 6. Draw each wrapped line centered horizontally
    for i, line in enumerate(wrapped_lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = (width - w) // 2
        draw.text((x, y), line, font=font, fill=fg)
        y += h

    # 7. Convert image → RGB565
    buf = bytearray()
    for yy in range(height):
        for xx in range(width):
            r, g, b = img.getpixel((xx, yy))
            buf.extend(rgb_to_565(r, g, b, swap_bytes=True))

    # 8. Push to framebuffer
    with open(FBDEV, "wb") as f:
        f.write(buf)

# --------------- Config ---------------

SAMPLE_RATE = 44100
DEVICE_INDEX = 1  # set to specific device index if needed (or keep None for default)
BASE_VAD_THRESHOLD = 0.01  # base RMS threshold
OLLAMA_URL = "http://localhost:11434/api/generate"
GEMMA_MODEL = "TinyLlama:1.1b"

DOCTOR_SESSION_LOG = "doctor_sessions.jsonl"

CHUNK_DURATION_SECONDS = 4.0           # all recorded chunks = 4 seconds
ASSISTANT_SILENCE_SECONDS = 4.0        # 4 seconds of silence to end prompt

# --- Whisper.cpp Configuration (UPDATE THESE PATHS) ---

# --- Whisper.cpp Configuration (UPDATED for Greengrass) ---
# Greengrass built main executable is in build/bin/Release
WHISPER_CPP_PATH = "/home/rsp/whisper.cpp"
WHISPER_CPP_EXECUTABLE = WHISPER_CPP_PATH + "/build/bin/whisper-cli"
WHISPER_CPP_MODEL = WHISPER_CPP_PATH + "/models/ggml-tiny.en.bin"

# -------------------------------------------

# ------------- Global state -----------

conversation_history = [] 
MAX_HISTORY_TURNS = 10
doctor_session_context = ""
noise_floor = 0.0

# --- GLOBAL STATE FOR REMINDER ---
medication_schedule = [] 
last_reminder_check_time = datetime.datetime.min 
REMINDER_CHECK_INTERVAL_SECONDS = 60 
REMINDER_WINDOW_MINUTES = 60 
medication_acknowledged_today = {} # NEW: {med_name: datetime_object, ...}
# -------------------------------------

# ---------------- Text-to-Speech (TTS) --------------------

import tempfile
import subprocess
import pyttsx3
import os

# Initialize global TTS engine
try:
    TTS_ENGINE = pyttsx3.init()
    TTS_ENGINE_AVAILABLE = True
except Exception as e:
    print(f"[TTS] WARNING: Failed to initialize TTS engine: {e}")
    TTS_ENGINE = None
    TTS_ENGINE_AVAILABLE = False

def speak_text(text):
    """
    Speak text using pyttsx3, saving to temp WAV file and playing with aplay.
    Ensures it works even under systemd services.
    """
    global TTS_ENGINE, TTS_ENGINE_AVAILABLE

    if not TTS_ENGINE_AVAILABLE:
        print("[TTS] ERROR: TTS engine not available.")
        return

    print(f"\n[TTS] Speaking: {text}")

    try:
        # Create temporary WAV file
        tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp_file.name
        tmp_file.close()

        # Save TTS audio to WAV
        TTS_ENGINE.save_to_file(text, tmp_path)
        TTS_ENGINE.runAndWait()

        # Play the WAV via aplay
        subprocess.run(["aplay", tmp_path], check=True)

    except Exception as e:
        print(f"[TTS] ERROR: Failed to speak text: {e}")

    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print("[TTS] Finished speaking.")
# ---------------- Text sanitization ----------------

def sanitize_english(text: str) -> str:
    """
    Keep only ASCII characters (English letters, digits, punctuation).
    Drop any non-ASCII characters and collapse extra whitespace.
    """
    if not isinstance(text, str):
        text = str(text)

    # Drop non-ASCII characters
    ascii_text = text.encode("ascii", errors="ignore").decode("ascii", errors="ignore")
    # Collapse multiple whitespace
    ascii_text = re.sub(r"\s+", " ", ascii_text).strip()
    return ascii_text

# ... (Audio, Whisper, History helper functions are unchanged) ...

# ---------------- Audio helpers --------------------

def detect_voice_activity(duration=0.5, samplerate=SAMPLE_RATE, base_threshold=BASE_VAD_THRESHOLD):
    """
    Listen for a short duration and check if audio level exceeds a dynamic threshold.
    """
    global noise_floor

    audio = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype="float32",
        device=DEVICE_INDEX,
    )
    sd.wait()
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # Adaptive noise floor logic
    if noise_floor == 0.0:
        noise_floor = rms
    else:
        if rms < noise_floor * 1.5:
            noise_floor = 0.98 * noise_floor + 0.02 * rms

    # dynamic threshold: base + multiplier of noise floor
    dyn_threshold = max(base_threshold, noise_floor * 3.0)

    return rms > dyn_threshold

def record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS, samplerate=SAMPLE_RATE):
    """
    Record audio for a fixed duration and save to a temporary WAV file.
    """
    print(f"\n[Record] Recording for {duration:.1f} seconds...")
    audio = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype="float32",
        device=DEVICE_INDEX,
    )
    sd.wait()
    tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp_file.name, audio, samplerate)
    
    # Close file handle before external access
    tmp_file.close() 
    
    print("[Record] Saved:", tmp_file.name)
    return tmp_file.name

# ---------------- Whisper STT (via Whisper.cpp) ----------------------

def transcribe_with_whisper(audio_path):
    """
    Transcribe audio by calling the Whisper.cpp executable via subprocess.
    Also handles cleanup of the temporary audio file.
    """
    print(f"[Whisper.cpp] Transcribing: {audio_path}")
    
    command = [
        WHISPER_CPP_EXECUTABLE,
        "-m", WHISPER_CPP_MODEL, 
        "-f", audio_path,
        "-l", "en",
        "-nt" 
    ]

    raw_text = ""
    try:
        # Run the command and capture output
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True, 
            timeout=15
        )
        
        # Whisper.cpp output includes metadata; the actual text is usually the last line.
        lines = result.stdout.strip().split('\n')
        for line in reversed(lines):
            if line.strip():
                raw_text = line.strip()
                break
        
        text = sanitize_english(raw_text)
        print(f"[Whisper.cpp] Text: {text!r}")
        return text
        
    except subprocess.CalledProcessError as e:
        print(f"[Whisper.cpp] ERROR: C++ process failed (Exit Code {e.returncode}): {e.stderr}")
        return ""
    except subprocess.TimeoutExpired:
        print("[Whisper.cpp] ERROR: Transcription timed out after 15 seconds.")
        return ""
    except Exception as e:
        print(f"[Whisper.cpp] An unexpected error occurred: {e}")
        return ""
    finally:
        # Clean up the temporary file
        if os.path.exists(audio_path):
            os.remove(audio_path)

# ------------- Conversation history ----

def add_to_history(role, content):
    """
    role: "user" or "assistant" (System role is now handled separately)
    """
    global conversation_history
    if role not in ["user", "assistant"]:
        print(f"[History] WARNING: Attempted to add '{role}' role, only 'user'/'assistant' allowed.")
        return
        
    conversation_history.append({"role": role, "content": content})
    # keep last N turns
    if len(conversation_history) > MAX_HISTORY_TURNS:
        conversation_history = conversation_history[-MAX_HISTORY_TURNS:]

def reset_history():
    global conversation_history
    global doctor_session_context
    global medication_schedule 
    global medication_acknowledged_today
    conversation_history = []
    doctor_session_context = ""
    medication_schedule = []
    medication_acknowledged_today = {}

def format_history_for_prompt():
    """
    Format only the user/assistant dialogue turns for the prompt block.
    """
    blocks = []
    for msg in conversation_history:
        prefix = {"user": "User", "assistant": "Assistant"}.get(msg["role"], "Unknown")
        blocks.append(f"{prefix}: {msg['content']}")
    return "\n".join(blocks)

# ------------- Gemma low-level call ----

def call_ollama(prompt: str) -> str:
    payload = {
        "model": GEMMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("\n[OLLAMA ERROR] Connection failed. Is Ollama running?")
        return "I'm sorry, I can't connect to my language model right now. Please check if Ollama is running."
    except requests.exceptions.RequestException as e:
        print(f"\n[OLLAMA ERROR] Request failed: {e}")
        return "I'm sorry, I encountered an error while processing your request."

# ------------- Command classification (Unchanged) ---
# (omitted for brevity, assume start/finish/wake logic is here)

def classify_session_control(user_text: str) -> str:
    print("\n[Gemma-SessionClassifier] Classifying session control...")
    system_prompt = (
        "You are a command classifier for a voice-controlled doctor session recorder.\n"
        "The user may say short phrases like 'Doctor Session Start' or 'Doctor Session Finish'.\n"
        "Only when the user VERY CLEARLY says something extremely close to these exact\n"
        "phrases (as a SHORT command), classify as:\n"
        "- start  (start a doctor session)\n"
        "- finish (finish a doctor session)\n"
        "In ALL OTHER CASES return 'none'.\n"
        "Return only a single word: start, finish, or none. No explanation."
    )
    full_prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"
    raw = call_ollama(full_prompt)
    label = sanitize_english(raw.strip().lower())
    if label in {"start", "finish", "none"}: return label
    if "start" in label and "finish" not in label: return "start"
    if "finish" in label and "start" not in label: return "finish"
    return "none"

def classify_wake_phrase(user_text: str) -> str:
    print("\n[Gemma-WakeClassifier] Classifying wake phrase...")
    system_prompt = (
        "You are a command classifier for a voice-controlled assistant.\n"
        "The wake phrase is 'DocyDocy, need you help' or close variations.\n"
        "Classify whether the user is trying to wake the assistant with this phrase.\n"
        "Return only:\n"
        "- wake  (if the user is clearly using the wake phrase)\n"
        "- none  (for anything else)\n"
        "Return only this single word, no explanation."
    )
    full_prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"
    raw = call_ollama(full_prompt)
    label = sanitize_english(raw.strip().lower())
    if label in {"wake", "none"}: return label
    if "wake" in label: return "wake"
    return "none"

# ----------------- Acknowledge Function ------------------

def acknowledge_medication(medication_name: str):
    """
    Marks a medication as taken for the current day.
    """
    global medication_acknowledged_today, medication_schedule
    now = datetime.datetime.now()
    
    # Check if the medication name exists in the schedule
    target_med = next((m for m in medication_schedule if m['name'] == medication_name), None)
    
    if target_med:
        # Mark as acknowledged for today
        medication_acknowledged_today[medication_name] = now
        print(f"[ACKNOWLEDGE] Marked '{medication_name}' as taken at {now.strftime('%H:%M:%S')}")
        return True
    
    print(f"[ACKNOWLEDGE] Error: Medication '{medication_name}' not found in schedule.")
    return False

# ------------- Voice assistant (UPDATED PROMPT & PARSING) ---------

def call_gemma_voice_assistant(user_text: str) -> str:
    global doctor_session_context
    print("\n[Gemma-Assistant] Generating reply...")

    # --- System Prompt from user's last turn (UPDATED for acknowledgment) ---
    system_prompt_template = (
        "You are a concise, professional doctor and helpful personal health assistant running locally. "
        "Your primary goal is to answer the user's question directly using ONLY the doctor session context provided below. "
        "If the user says anything that means 'I have taken my medicine' (e.g., 'I took the pill', 'medication taken', 'yes'), "
        "you MUST respond in the following JSON format ONLY, and NOTHING else: "
        '{"action": "acknowledge", "medication_name": "PainRelief 10mg"}. '
        "You MUST use the exact full medication name from the context/JSON when responding with the JSON action. "
        "For all other questions, answer concisely in one to three short sentences. Use only English characters."
    )
    
    context_block = f"**LATEST DOCTOR SESSION CONTEXT (JSON):**\n{doctor_session_context}\n"
    history_block = format_history_for_prompt() 
    
    full_prompt = (
        f"{system_prompt_template}\n\n"
        f"{context_block}\n"
        f"Conversation so far:\n{history_block}\n\n"
        f"User: {user_text}\n"
        f"Assistant:"
    )
    
    raw_reply = call_ollama(full_prompt)
    
    # --- Check for Acknowledge Action in Raw Reply ---
    try:
        # Attempt to parse as JSON first
        cleaned_raw = raw_reply.strip()
        if cleaned_raw.startswith('```json'):
            cleaned_raw = cleaned_raw[len('```json'):].strip()
        if cleaned_raw.endswith('```'):
            cleaned_raw = cleaned_raw[:-len('```')].strip()
            
        reply_data = json.loads(cleaned_raw)
        
        if reply_data.get("action") == "acknowledge" and reply_data.get("medication_name"):
            med_name = reply_data["medication_name"]
            success = acknowledge_medication(med_name)
            
            # Formulate the spoken reply based on success
            if success:
                spoken_reply = f"Acknowledged. I have marked your {med_name} dose as taken for today."
            else:
                spoken_reply = f"I am sorry, I couldn't find a pending dose for {med_name} in your schedule. Please ensure you are saying the correct name."
                
            print(f"[Gemma-Assistant] Action detected. Speaking: {spoken_reply}")
            return spoken_reply
            
    except json.JSONDecodeError:
        # Not a JSON command, process as regular text reply
        reply = sanitize_english(raw_reply)
        print("[Gemma-Assistant] Reply:", reply)
        return reply

# ------------- Doctor session logic (Omitted for brevity in final block) ----
# ... (wait_for_doctor_session_start, run_doctor_session, analyze_doctor_session, save_doctor_session_json functions are here) ...

# ------------- Wake + prompt capture (Unchanged) ----

# --- UPDATED wait_for_wake_phrase to include reminder check ---
def wait_for_wake_phrase():
    print("\n[Assistant] Waiting for wake phrase: 'DocyDocy, need you help' ...")
    try:
        while True:
            # --- FIX: Call reminder check inside the waiting loop ---
            check_medication_reminder()
            # -------------------------------------------------------

            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                
                # --- Check for blank or non-speech output ---
                if not text or text.strip() in {"[BLANK_AUDIO]", "[SILENCE]", ""}:
                    print("[Assistant] Skipped: Blank audio transcription detected.")
                    continue
                
                label = classify_wake_phrase(text)
                if label == "wake":
                    print("[Assistant] Wake phrase detected.")
                    speak_text("I am ready to assist you.")
                    return
                else:
                    print(f"[Assistant] Phrase classified as {label!r}, not waking yet...")
            else:
                print(".", end="", flush=True)
                time.sleep(0.5) 
    except KeyboardInterrupt:
        print("\n[Assistant] Wake listening stopped by user.")
        raise SystemExit

def capture_prompt_until_silence(max_silence_seconds=ASSISTANT_SILENCE_SECONDS):
    print(f"[Assistant] Listening for your prompt (stop speaking for {max_silence_seconds:.0f}s to finish)...")
    prompt_parts = []
    last_voice_time = time.time()
    try:
        while True:
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if text:
                    prompt_parts.append(text)
                    last_voice_time = time.time()
            else:
                now = time.time()
                silence_duration = now - last_voice_time
                if silence_duration >= max_silence_seconds:
                    print(f"[Assistant] Detected {silence_duration:.1f}s of silence. Ending prompt.")
                    break
                else:
                    print("-", end="", flush=True)
                    time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Assistant] Prompt capture interrupted by user.")

    prompt_text = " ".join(prompt_parts).strip()
    return prompt_text

# ------------- Medication Reminder Logic (UPDATED for Debugging & Acknowledgment) ----

def check_medication_reminder():
    """
    Checks the medication schedule against the current time and provides a TTS reminder.
    **[DEBUG MODE: Time Check Guardrail REMOVED]**
    """
    global medication_schedule, last_reminder_check_time, medication_acknowledged_today
    now = datetime.datetime.now()
    
    # --- DEBUG PRINT: Show current time and last check time ---
    print(f"\n[DEBUG TIME] Current Time: {now.strftime('%H:%M:%S')} | Last Check: {last_reminder_check_time.strftime('%H:%M:%S')}")
    # ---------------------------------------------------------

    # The time interval check is currently bypassed for debugging purposes.
    # To re-enable the interval check, uncomment the following block:
    # if now - last_reminder_check_time < timedelta(seconds=REMINDER_CHECK_INTERVAL_SECONDS):
    #     return

    print("[Reminder] Checking medication schedule (Check forced)...")
    reminder_window = timedelta(minutes=REMINDER_WINDOW_MINUTES)
    reminders_to_speak = []

    for med in medication_schedule:
        med_name = med["name"]

        # --- NEW: Check if medication is already acknowledged today ---
        if med_name in medication_acknowledged_today:
            acknowledged_time = medication_acknowledged_today[med_name]
            if acknowledged_time.date() == now.date():
                print(f"[Reminder] Skipping '{med_name}': Acknowledged at {acknowledged_time.strftime('%H:%M:%S')}")
                continue # Skip reminder if already taken today
        # -------------------------------------------------------------
        
        target_time = med["target_time"]
        
        target_datetime = now.replace(hour=target_time.hour, minute=target_time.minute, second=0, microsecond=0)
        
        # --- DEBUG PRINT: Show comparison values ---
        time_diff = target_datetime - now
        print(f"[DEBUG WINDOW] Med: {med_name} | Target: {target_datetime.strftime('%H:%M:%S')} | Diff: {time_diff}")
        # ------------------------------------------

        if target_datetime > now - reminder_window and target_datetime < now + reminder_window:
            
            if target_datetime > now:
                reminders_to_speak.append(f"It is time to take your {med_name} in approximately {int(time_diff.total_seconds() / 60)} minutes.")
            else:
                reminders_to_speak.append(f"Reminder: It is time to take your {med_name} now.")

    if reminders_to_speak:
        full_reminder_text = "Attention. " + " ".join(reminders_to_speak)
        print(f"[Reminder] Triggering TTS: {full_reminder_text}")
        draw_text_to_fb(full_reminder_text)
        speak_text(full_reminder_text)
    else:
        print("[Reminder] No medications due soon.")

    # Update the last check time
    last_reminder_check_time = now
# ------------- Medication Reminder Logic ----

def set_medication_schedule(analysis):
    """
    Parses the JSON analysis to populate the global medication_schedule list.
    """
    global medication_schedule
    medication_schedule = []
    
    if analysis and analysis.get("medications"):
        for med in analysis["medications"]:
            name = med.get("medication_name")
            schedule = med.get("schedule", "").lower()
            
            # --- Placeholder Logic for Demonstration ---
            if 'morning' in schedule:
                # Target 9:00 AM (09:00) today
                medication_schedule.append({"name": name, "target_time": datetime.time(9, 0)})
            if 'noon' in schedule or 'lunch' in schedule:
                # Target 1:00 PM (13:00) today
                medication_schedule.append({"name": name, "target_time": datetime.time(13, 0)})
            if 'evening' in schedule or 'night' in schedule:
                # Target 8:00 PM (20:00) today
                medication_schedule.append({"name": name, "target_time": datetime.time(20, 0)})
            # -------------------------------------------
    
    print(f"[Reminder] Medication schedule loaded: {len(medication_schedule)} entries.")

# ------------- Voice assistant loop ----

def run_voice_assistant_loop():
    print("\n=== Voice Assistant Mode ===")
    print("Doctor session context loaded.")
    print("Wake phrase: 'DocyDocy, need you help'.")
    print("Press Ctrl+C to stop.\n")
    try:
        while True:
            # Reminder check is handled inside wait_for_wake_phrase()
            
            wait_for_wake_phrase()
            user_prompt = capture_prompt_until_silence(max_silence_seconds=ASSISTANT_SILENCE_SECONDS)
            if not user_prompt:
                speak_text("I didn't hear a question. Please say the wake phrase again when ready.")
                continue
            
            print("\n[Assistant] ----- TURN -----")
            print("You said:", user_prompt)
            add_to_history("user", user_prompt)
            
            reply = call_gemma_voice_assistant(user_prompt)
            add_to_history("assistant", reply)
            
            print("Assistant:", reply)
            
            speak_text(reply) 
            draw_text_to_fb(reply)
            
            print("[Assistant] -----------------\n")
    except KeyboardInterrupt:
        print("\n[Assistant] Stopped by user.")




# ------------- Main (TEST MODE) --------------------

if __name__ == "__main__":
    print("=== Local Doctor Session + DocyDocy Assistant (TEST MODE) ===")
    print(f"Current System Time: {datetime.datetime.now().strftime('%I:%M:%S %p')}")
    print("--- Skipping doctor session recording and analysis for testing ---")

    # 1. MOCK DATA FOR TESTING REMINDER 
    test_analysis = {
      "summary": "Patient prescribed PainRelief for back pain and continue BloodPressure medication.",
      "medications": [
        {
          "medication_name": "PainRelief 10mg",
          "dose_mg": 10,
          "schedule": "Take once in the evening.", # Will target 20:00 (8 PM)
          "notes": "With food."
        },
        {
          "medication_name": "TestPill AM",
          "dose_mg": 5,
          "schedule": "Take every morning.", # Will target 09:00 (9 AM)
          "notes": "Upon waking."
        }
      ],
      "follow_up_actions": ["Return in 2 weeks"],
      "important_warnings": []
    }

    # 2. Reset history and set context
    reset_history()
    doctor_session_context = json.dumps(test_analysis, ensure_ascii=True, indent=2)
    
    # 3. Load medication schedule from analysis JSON
    set_medication_schedule(test_analysis)
    
    # --- FIX: FORCE THE REMINDER CHECK TO RUN IMMEDIATELY ---
    last_reminder_check_time = datetime.datetime.min 
    # --------------------------------------------------------
    
    print("\n[TEST] Entering voice assistant loop with continuous reminder check (DEBUG MODE)...")
    print(f"Expected Reminder: 'PainRelief 10mg' (Scheduled for 8:00 PM) should trigger if it's currently between 7:00 PM and 9:00 PM.")
    
    # 4. Enter voice assistant loop (DocyDocy)
    run_voice_assistant_loop()
