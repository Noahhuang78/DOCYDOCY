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
import pyttsx3 # --- NEW IMPORT ---

# --------------- Config ---------------

SAMPLE_RATE = 16000
DEVICE_INDEX = None  # set to specific device index if needed (or keep None for default)
BASE_VAD_THRESHOLD = 0.01  # base RMS threshold
OLLAMA_URL = "http://localhost:11434/api/generate"
GEMMA_MODEL = "gemma:2b"

DOCTOR_SESSION_LOG = "doctor_sessions.jsonl"

CHUNK_DURATION_SECONDS = 4.0           # all recorded chunks = 4 seconds
ASSISTANT_SILENCE_SECONDS = 4.0        # 4 seconds of silence to end prompt

# --- Whisper.cpp Configuration (UPDATED) ---

WHISPER_CPP_PATH = r"C:\Users\NoahHuang\whisper.cpp"
WHISPER_CPP_EXECUTABLE = r"C:\Users\NoahHuang\whisper.cpp\build\bin\Release\whisper-cli.exe"
WHISPER_CPP_MODEL = WHISPER_CPP_PATH + r"\models\ggml-tiny.en.bin"
# -------------------------------------------

# ------------- Global state -----------

conversation_history = [] 
MAX_HISTORY_TURNS = 10
doctor_session_context = ""
noise_floor = 0.0

# ---------------- Text-to-Speech (TTS) --------------------

def speak_text(text):
    """
    Initializes pyttsx3 engine and speaks the given text.
    """
    print("\n[TTS] Speaking...")
    try:
        engine = pyttsx3.init()
        # Optional: Adjust rate or volume here if needed
        # engine.setProperty('rate', 150) # Example: slower rate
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
# ... (detect_voice_activity and record_audio_to_tempfile remain unchanged)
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
    
    CRITICAL FIX: Explicitly close the file handle before returning the path, 
    so the external C++ process can access the file reliably.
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
    
    # *** CRITICAL FIX: Close file handle before external access ***
    tmp_file.close() 
    # *************************************************************
    
    print("[Record] Saved:", tmp_file.name)
    return tmp_file.name

# ---------------- Whisper STT (via Whisper.cpp) ----------------------
# ... (transcribe_with_whisper remains unchanged)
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
        # The C++ process failed. The reason is likely printed in stderr.
        print(f"[Whisper.cpp] ERROR: C++ process failed (Exit Code {e.returncode}): {e.stderr}")
        return ""
    except subprocess.TimeoutExpired:
        print("[Whisper.cpp] ERROR: Transcription timed out after 15 seconds.")
        return ""
    except Exception as e:
        print(f"[Whisper.cpp] An unexpected error occurred: {e}")
        return ""
    finally:
        # Clean up the temporary file whether transcription succeeded or failed
        if os.path.exists(audio_path):
            os.remove(audio_path)
            # print(f"[Whisper.cpp] Cleaned up {audio_path}")

# ------------- Conversation history ----
# ... (history functions remain unchanged)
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
        # We only want to keep the N most recent user/assistant turns
        conversation_history = conversation_history[-MAX_HISTORY_TURNS:]

def reset_history():
    global conversation_history
    global doctor_session_context
    conversation_history = []
    doctor_session_context = ""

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
# ... (call_ollama remains unchanged)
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
# ... (classification functions remain unchanged)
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
# ... (analysis functions remain unchanged)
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
        # Remove any surrounding text or markdown fence if the model included it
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

    # --- UPDATED System Prompt for conciseness and strict context use ---
    system_prompt_template = (
        "You are a concise personal health assistant running locally. "
        "Your primary goal is to answer the user's question directly using ONLY the doctor session context provided below. "
        "If the context doesn't contain the answer, state that you don't know and advise consulting a doctor. "
        "DO NOT include general drug information (like what Ibuprofen is) or generic medical disclaimers unless explicitly asked. "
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
# ... (doctor session functions remain unchanged)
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

# ------------- Wake + prompt capture ----
# ... (wake/capture functions remain unchanged)
def wait_for_wake_phrase():
    print("\n[Assistant] Waiting for wake phrase: 'DocyDocy, need you help' ...")
    try:
        while True:
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    continue
                label = classify_wake_phrase(text)
                if label == "wake":
                    print("[Assistant] Wake phrase detected.")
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
    print("\n[Assistant] Final prompt text:", repr(prompt_text))
    return prompt_text

# ------------- Voice assistant loop (UPDATED FOR TTS) ----

def run_voice_assistant_loop():
    print("\n=== Voice Assistant Mode ===")
    print("Doctor session context loaded.")
    print("Wake phrase: 'DocyDocy, need you help'.")
    print("After wake, speak your question; stop talking to send it (4s silence).")
    print("Press Ctrl+C to stop.\n")
    try:
        while True:
            wait_for_wake_phrase()
            user_prompt = capture_prompt_until_silence(max_silence_seconds=ASSISTANT_SILENCE_SECONDS)
            if not user_prompt:
                # Provide audio feedback for no prompt
                speak_text("I didn't hear a question. Please say the wake phrase again when ready.")
                continue
            
            print("\n[Assistant] ----- TURN -----")
            print("You said:", user_prompt)
            add_to_history("user", user_prompt)
            
            # 1. Generate the reply
            reply = call_gemma_voice_assistant(user_prompt)
            add_to_history("assistant", reply)
            
            # 2. Output the reply on screen
            print("Assistant:", reply)
            
            # 3. Output the reply via audio (TTS)
            speak_text(reply) # --- NEW TTS CALL ---
            
            print("[Assistant] -----------------\n")
    except KeyboardInterrupt:
        print("\n[Assistant] Stopped by user.")

# ------------- Main --------------------
# ... (main block remains unchanged)
if __name__ == "__main__":
    print("=== Local Doctor Session + DocyDocy Assistant ===")
    print("Flow:")
    print("  1) Wait for 'Doctor Session Start'")
    print("  2) Record until 'Doctor Session Finish' with 4s chunks")
    print("  3) Summarize + save JSON, print transcript + JSON")
    print("  4) Reset context, seed persistent doctor JSON")
    print("  5) Enter wake-based assistant mode\n")

    wait_for_doctor_session_start()
    
    # 2) Run doctor session recording and analysis
    transcript, analysis = run_doctor_session()
    if not transcript or not analysis:
        print("[Main] No valid doctor session captured; exiting.")
        raise SystemExit
        
    # 3) Reset conversation history, then prime the global context variable
    reset_history()
    
    # Store the JSON directly into the global variable for use in the prompt template
    doctor_session_context = json.dumps(analysis, ensure_ascii=True, indent=2)
    
    # 4) Enter voice assistant loop (DocyDocy)
    run_voice_assistant_loop()

