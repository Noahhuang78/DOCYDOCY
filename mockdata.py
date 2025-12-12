# local_medication_pipeline.py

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

# --------------- Config ---------------

SAMPLE_RATE = 16000
DEVICE_INDEX = None  # set to specific device index if needed (or keep None for default)
BASE_VAD_THRESHOLD = 0.01  # base RMS threshold
OLLAMA_URL = "http://localhost:11434/api/generate"
GEMMA_MODEL = "gemma:2b"

DOCTOR_SESSION_LOG = "doctor_sessions.jsonl"

CHUNK_DURATION_SECONDS = 4.0           # all recorded chunks = 4 seconds
ASSISTANT_SILENCE_SECONDS = 4.0        # 4 seconds of silence to end prompt

# --- Whisper.cpp Configuration (UPDATE THESE PATHS) ---

WHISPER_CPP_PATH = r"C:\Users\NoahHuang\whisper.cpp"
WHISPER_CPP_EXECUTABLE = r"C:\Users\NoahHuang\whisper.cpp\build\bin\Release\whisper-cli.exe"
WHISPER_CPP_MODEL = WHISPER_CPP_PATH + r"\models\ggml-tiny.en.bin"
# -------------------------------------------

# ------------- Global state -----------

conversation_history = [] 
MAX_HISTORY_TURNS = 10
doctor_session_context = ""
noise_floor = 0.0

# --- GLOBAL STATE FOR REMINDER ---
medication_schedule = [] 
last_reminder_check_time = datetime.datetime.min # Initialize to ensure first check runs
REMINDER_CHECK_INTERVAL_SECONDS = 60 # Check every 1 minute for testing
REMINDER_WINDOW_MINUTES = 60 # Remind if schedule is within 60 minutes
# -------------------------------------

# ---------------- Text-to-Speech (TTS) --------------------

def speak_text(text):
    """
    Initializes pyttsx3 engine and speaks the given text.
    """
    print("\n[TTS] Speaking...")
    try:
        # Use a low initialization rate to speed up startup slightly
        engine = pyttsx3.init()
        # Ensure the engine runs the speech before returning
        engine.say(text)
        engine.runAndWait()
        print("[TTS] Finished speaking.")
    except Exception as e:
        print(f"[TTS] ERROR: Failed to speak text: {e}")
        print("Please ensure pyttsx3 is installed and working.")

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
    global medication_schedule # Reset medication schedule too
    conversation_history = []
    doctor_session_context = ""
    medication_schedule = []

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

# ------------- Command classification ---

def classify_session_control(user_text: str) -> str:
    """
    Classifies the user's text as a session command (start, finish, or none).
    """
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
    print(f"[Gemma-SessionClassifier] Raw label: {label!r}")
    if label in {"start", "finish", "none"}:
        return label
    if "start" in label and "finish" not in label:
        return "start"
    if "finish" in label and "start" not in label:
        return "finish"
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
    print(f"[Gemma-WakeClassifier] Raw label: {label!r}")
    if label in {"wake", "none"}:
        return label
    if "wake" in label:
        return "wake"
    return "none"

# ------------- Gemma doctor summary ----

def analyze_doctor_session(session_text: str):
    print("\n[Gemma] Analyzing doctor session...")
    system_prompt = (
        "You are a medical consultation summarizer.\n"
        "The user will provide the full transcript of a doctor visit.\n"
        "Your job is to create a structured JSON object summarizing the session.\n"
        "Output ONLY valid JSON. No explanations, no markdown, no extra text.\n"
        "JSON format:\n"
        "{\n"
        '  "summary": string,\n'
        '  "medications": [\n'
        "    {\n"
        '      "medication_name": string,\n'
        '      "dose_mg": number | null,\n'
        '      "schedule": string,\n'
        '      "start_date": string | null,\n'
        '      "end_date": string | null,\n'
        '      "notes": string\n'
        "    }\n"
        "  ],\n"
        '  "follow_up_actions": [string],\n'
        '  "important_warnings": [string]\n'
        "}\n"
    )
    full_prompt = f"{system_prompt}\n\nDoctor session transcript:\n{session_text}\n\nAssistant:"
    raw = call_ollama(full_prompt)
    print("[Gemma] Raw JSON response (sanitized for print):")
    print(sanitize_english(raw))
    try:
        # Attempt to clean and load JSON
        cleaned_raw = raw.strip()
        if cleaned_raw.startswith('```json'):
            cleaned_raw = cleaned_raw[len('```json'):].strip()
        if cleaned_raw.endswith('```'):
            cleaned_raw = cleaned_raw[:-len('```')].strip()
            
        parsed = json.loads(cleaned_raw)
    except json.JSONDecodeError:
        print("[Gemma] WARNING: Could not parse JSON, wrapping raw text.")
        parsed = {"raw_response": raw}
    return parsed

def save_doctor_session_json(parsed, transcript, log_path=DOCTOR_SESSION_LOG):
    entry = {"timestamp": time.time(), "transcript": transcript, "analysis": parsed}
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=True) + "\n")
        print(f"[JSON] Saved doctor session entry to {log_path}")
    except Exception as e:
        print(f"[JSON] Failed to save doctor session entry: {e}")

# ------------- Voice assistant (UPDATED PROMPT) ---------

def call_gemma_voice_assistant(user_text: str) -> str:
    global doctor_session_context
    print("\n[Gemma-Assistant] Generating reply...")

    # --- System Prompt for conciseness and strict context use ---
    system_prompt_template = (
        "You are a concise, professional doctor and helpful personal health assistant running locally. "
        "Your primary goal is to answer the user's question directly using ONLY the doctor session context provided below. "
        "If the context doesn't contain the answer, state that you don't know and advise consulting a doctor. "
        "Keep your answer to **one to three short sentences**. Use only English characters."
    )
    
    # 2. Add the Doctor Context explicitly to the prompt header
    context_block = f"**LATEST DOCTOR SESSION CONTEXT (JSON):**\n{doctor_session_context}\n"
    
    # 3. Format Dialogue History (Only User/Assistant turns)
    history_block = format_history_for_prompt() 
    
    # Combine all parts into the final prompt
    full_prompt = (
        f"{system_prompt_template}\n\n"
        f"{context_block}\n"
        f"Conversation so far:\n{history_block}\n\n"
        f"User: {user_text}\n"
        f"Assistant:"
    )
    # *** VERIFICATION PRINT STATEMENT ***
    print("\n[Gemma-Assistant] Full Prompt Sent (First 1000 chars):")
    print(full_prompt[:1000])
    # *********************************************
    
    raw_reply = call_ollama(full_prompt)
    reply = sanitize_english(raw_reply)
    print("[Gemma-Assistant] Reply:", reply)
    return reply

# ------------- Doctor session logic ----

def wait_for_doctor_session_start():
    print("\n=== Doctor Session Mode ===")
    print("Say something like: 'Doctor Session Start' to begin recording the doctor visit.")
    print("Listening... (Ctrl+C to exit)\n")
    try:
        while True:
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    continue
                label = classify_session_control(text)
                if label == "start":
                    print("\n[Session] Detected START command. Beginning session recording...")
                    speak_text("Doctor session start.")
                    return
                else:
                    print(f"[Session] Command classified as {label!r}, waiting for 'start'...")
            else:
                print(".", end="", flush=True)
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Session] Stopped by user.")
        raise SystemExit

def run_doctor_session():
    print("\n[Session] Doctor session recording ACTIVE.")
    print("Say something like: 'Doctor Session Finish' when the visit is finished.\n")
    session_chunks = []
    try:
        while True:
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    continue
                session_chunks.append(text)
                label = classify_session_control(text)
                print(f"[Session] Classifier label: {label!r} for text: {text!r}")
                if label == "finish":
                    print("\n[Session] Detected FINISH command. Ending session recording...")
                    speak_text("Doctor session finish.")
                    break
            else:
                print(".", end="", flush=True)
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Session] Stopped by user.")

    print(f"[Session] Collected {len(session_chunks)} chunks.")

    full_transcript = " ".join(session_chunks).strip()
    if not full_transcript:
        print("[Session] No doctor session transcript captured.")
        return None, None

    print("\n[Session] ===== DOCTOR SESSION TRANSCRIPT =====")
    print(full_transcript)
    print("[Session] ======================================\n")

    analysis_json = analyze_doctor_session(full_transcript)
    save_doctor_session_json(analysis_json, full_transcript)

    print("\n[Session] ===== DOCTOR SESSION JSON (ASCII) =====")
    print(json.dumps(analysis_json, ensure_ascii=True, indent=2))
    print("[Session] =======================================\n")

    return full_transcript, analysis_json

# ------------- Wake + prompt capture (FIXED FOR FALSE WAKES) ----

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
                
                # --- FIX: Check for blank or non-speech output ---
                if not text or text.strip() in {"[BLANK_AUDIO]", "[SILENCE]", ""}:
                    print("[Assistant] Skipped: Blank audio transcription detected.")
                    continue
                # --------------------------------------------------
                
                label = classify_wake_phrase(text)
                if label == "wake":
                    print("[Assistant] Wake phrase detected.")
                    speak_text("I am ready to assist you.")
                    return
                else:
                    print(f"[Assistant] Phrase classified as {label!r}, not waking yet...")
            else:
                print(".", end="", flush=True)
                time.sleep(0.5) # Sleep allows the next iteration, which includes the check
    except KeyboardInterrupt:
        print("\n[Assistant] Wake listening stopped by user.")
        raise SystemExit
# --------------------------------------------------------------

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
    print("\n[Assistant] Final prompt text:", repr(prompt_text))
    return prompt_text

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

def check_medication_reminder():
    """
    Checks the medication schedule against the current time and provides a TTS reminder.
    """
    global medication_schedule, last_reminder_check_time
    now = datetime.datetime.now()
    
    # Check if the time interval has elapsed since the last *successful* check
    if now - last_reminder_check_time < timedelta(seconds=REMINDER_CHECK_INTERVAL_SECONDS):
        return

    print("\n[Reminder] Checking medication schedule...")
    reminder_window = timedelta(minutes=REMINDER_WINDOW_MINUTES)
    reminders_to_speak = []

    for med in medication_schedule:
        target_time = med["target_time"]
        
        # Combine today's date with the target time
        target_datetime = now.replace(hour=target_time.hour, minute=target_time.minute, second=0, microsecond=0)
        
        # Check if the target is within the past 1 hour AND within the next 1 hour
        if target_datetime > now - reminder_window and target_datetime < now + reminder_window:
            
            if target_datetime > now:
                time_diff = target_datetime - now
                reminders_to_speak.append(f"It is time to take your {med['name']} in approximately {int(time_diff.total_seconds() / 60)} minutes.")
            else:
                reminders_to_speak.append(f"Reminder: It is time to take your {med['name']} now.")

    if reminders_to_speak:
        full_reminder_text = "Attention. " + " ".join(reminders_to_speak)
        print(f"[Reminder] Triggering TTS: {full_reminder_text}")
        speak_text(full_reminder_text)
    else:
        print("[Reminder] No medications due soon.")

    # Update the last check time only if the function successfully ran
    last_reminder_check_time = now

# ------------- Voice assistant loop ----

# --- UPDATED run_voice_assistant_loop to rely on wait_for_wake_phrase for checks ---
def run_voice_assistant_loop():
    print("\n=== Voice Assistant Mode ===")
    print("Doctor session context loaded.")
    print("Wake phrase: 'DocyDocy, need you help'.")
    print("Press Ctrl+C to stop.\n")
    try:
        while True:
            # check_medication_reminder() is now called inside wait_for_wake_phrase()
            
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
            
            print("[Assistant] -----------------\n")
    except KeyboardInterrupt:
        print("\n[Assistant] Stopped by user.")
# -----------------------------------------------------------------------------------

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
    # By setting the last check time to a very old date/time.
    last_reminder_check_time = datetime.datetime.min 
    # --------------------------------------------------------
    
    print("\n[TEST] Entering voice assistant loop. Reminder check runs periodically inside the waiting loop...")
    print(f"Expected Reminder: 'PainRelief 10mg' (Scheduled for 8:00 PM) should trigger if it's currently between 7:00 PM and 9:00 PM.")
    
    # 4. Enter voice assistant loop (DocyDocy)
    run_voice_assistant_loop()

