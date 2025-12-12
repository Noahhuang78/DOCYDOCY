#!/usr/bin/env python3
# Raspberry Pi Medication Assistant with LCD Display
# Combines voice control, doctor session recording, and medication reminders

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
import datetime
from datetime import timedelta
from PIL import Image, ImageDraw, ImageFont

# =============== LCD FRAMEBUFFER CONFIGURATION ===============

FB = "fb0"  # Change to fb1 if needed
FBDEV = f"/dev/{FB}"
SYSFS_VSIZE = f"/sys/class/graphics/{FB}/virtual_size"

def get_resolution():
    """Get LCD resolution from framebuffer"""
    try:
        with open(SYSFS_VSIZE) as f:
            w, h = f.read().strip().split(",")
        return int(w), int(h)
    except:
        print("[LCD] WARNING: Could not read framebuffer, using default 480x320")
        return 480, 320

def rgb_to_565(r, g, b, swap_bytes=True):
    """Convert 24-bit RGB to RGB565 format for LCD"""
    v = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    hi = (v >> 8) & 0xFF
    lo = v & 0xFF
    return bytes([lo, hi]) if swap_bytes else bytes([hi, lo])

def draw_text_to_fb(text, fg=(255, 255, 255), bg=(0, 0, 128)):
    """Display text on LCD screen with word wrapping"""
    try:
        width, height = get_resolution()
        
        # Create background
        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)
        
        # Load font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
        except:
            font = ImageFont.load_default()
        
        # Word wrap text
        max_line_width = width - 40  # 20px margin on each side
        
        def wrap_text(text, font, max_width):
            lines = []
            paragraphs = text.split('\n')
            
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
                            lines.append(word)
                
                if current_line:
                    lines.append(' '.join(current_line))
            
            return lines
        
        wrapped_lines = wrap_text(text, font, max_line_width)
        
        # Calculate total height
        line_heights = []
        for line in wrapped_lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            h = bbox[3] - bbox[1]
            line_heights.append(h)
        
        total_h = sum(line_heights)
        
        # Start Y position (centered vertically)
        y = (height - total_h) // 2
        
        # Draw each wrapped line centered horizontally
        for i, line in enumerate(wrapped_lines):
            bbox = draw.textbbox((0, 0), line, font=font)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            x = (width - w) // 2
            draw.text((x, y), line, font=font, fill=fg)
            y += h
        
        # Convert image to RGB565
        buf = bytearray()
        for yy in range(height):
            for xx in range(width):
                r, g, b = img.getpixel((xx, yy))
                buf.extend(rgb_to_565(r, g, b, swap_bytes=True))
        
        # Push to framebuffer
        with open(FBDEV, "wb") as f:
            f.write(buf)
        
        print(f"[LCD] Displayed: {text[:50]}...")
    except Exception as e:
        print(f"[LCD] ERROR: Could not display text: {e}")

# =============== AUDIO & MODEL CONFIGURATION ===============

SAMPLE_RATE = 44100
DEVICE_INDEX = 1  # Microphone device index (adjust as needed)
BASE_VAD_THRESHOLD = 0.01
OLLAMA_URL = "http://localhost:11434/api/generate"
GEMMA_MODEL = "gemma-med"  

DOCTOR_SESSION_LOG = "doctor_sessions.jsonl"

CHUNK_DURATION_SECONDS = 4.0           # For voice assistant
DOCTOR_SESSION_CHUNK_SECONDS = 20.0    # For doctor session recording (LONGER)
ASSISTANT_SILENCE_SECONDS = 4.0

# Whisper.cpp Configuration - UPDATE THESE PATHS FOR YOUR RASPBERRY PI
WHISPER_CPP_PATH = "/home/rsp/whisper.cpp"
WHISPER_CPP_EXECUTABLE = f"{WHISPER_CPP_PATH}/build/bin/whisper-cli"
WHISPER_CPP_MODEL = f"{WHISPER_CPP_PATH}/models/ggml-tiny.en.bin"

# =============== GLOBAL STATE ===============

conversation_history = []
MAX_HISTORY_TURNS = 10
doctor_session_context = ""
noise_floor = 0.0

# Medication reminder state
medication_schedule = []
last_reminder_check_time = datetime.datetime.min
REMINDER_CHECK_INTERVAL_SECONDS = 60
REMINDER_WINDOW_MINUTES = 60
medication_acknowledged_today = {}

# =============== TEXT-TO-SPEECH ===============

def speak_text(text):
    """Speak text using espeak (more reliable on Raspberry Pi)"""
    print(f"[TTS] Speaking: {text}")
    try:
        # Use espeak directly - faster and more reliable on Raspberry Pi
        subprocess.run(["espeak", "-s", "150", text], check=True)
        print("[TTS] Finished speaking.")
    except FileNotFoundError:
        print("[TTS] ERROR: espeak not found. Install with: sudo apt install espeak")
    except Exception as e:
        print(f"[TTS] ERROR: {e}")

# =============== TEXT SANITIZATION ===============

def sanitize_english(text: str) -> str:
    """Keep only ASCII characters"""
    if not isinstance(text, str):
        text = str(text)
    ascii_text = text.encode("ascii", errors="ignore").decode("ascii", errors="ignore")
    ascii_text = re.sub(r"\s+", " ", ascii_text).strip()
    return ascii_text

# =============== AUDIO HELPERS ===============

def detect_voice_activity(duration=0.5, samplerate=SAMPLE_RATE, base_threshold=BASE_VAD_THRESHOLD):
    """Detect if voice is present in audio"""
    global noise_floor
    
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32", device=DEVICE_INDEX)
    sd.wait()
    rms = float(np.sqrt(np.mean(audio ** 2)))
    
    if noise_floor == 0.0:
        noise_floor = rms
    else:
        if rms < noise_floor * 1.5:
            noise_floor = 0.98 * noise_floor + 0.02 * rms
    
    dyn_threshold = max(base_threshold, noise_floor * 3.0)
    return rms > dyn_threshold

def record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS, samplerate=SAMPLE_RATE):
    """Record audio to temporary WAV file"""
    print(f"[Record] Recording for {duration:.1f} seconds...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32", device=DEVICE_INDEX)
    sd.wait()
    tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp_file.name, audio, samplerate)
    tmp_file.close()
    print(f"[Record] Saved: {tmp_file.name}")
    return tmp_file.name

# =============== WHISPER STT ===============

def transcribe_with_whisper(audio_path):
    """Transcribe audio using Whisper.cpp"""
    print(f"[Whisper.cpp] Transcribing: {audio_path}")
    
    command = [
        WHISPER_CPP_EXECUTABLE,
        "-m", WHISPER_CPP_MODEL,
        "-f", audio_path,
        "-l", "en",
        "-nt"
    ]
    
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=15)
        lines = result.stdout.strip().split('\n')
        raw_text = ""
        for line in reversed(lines):
            if line.strip():
                raw_text = line.strip()
                break
        
        text = sanitize_english(raw_text)
        print(f"[Whisper.cpp] Text: {text!r}")
        return text
    except subprocess.CalledProcessError as e:
        print(f"[Whisper.cpp] ERROR: {e.stderr}")
        return ""
    except subprocess.TimeoutExpired:
        print("[Whisper.cpp] ERROR: Transcription timed out")
        return ""
    except Exception as e:
        print(f"[Whisper.cpp] ERROR: {e}")
        return ""
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

# =============== CONVERSATION HISTORY ===============

def add_to_history(role, content):
    """Add message to conversation history"""
    global conversation_history
    if role not in ["user", "assistant"]:
        return
    conversation_history.append({"role": role, "content": content})
    if len(conversation_history) > MAX_HISTORY_TURNS:
        conversation_history = conversation_history[-MAX_HISTORY_TURNS:]

def reset_history():
    """Reset all conversation and medication state"""
    global conversation_history, doctor_session_context, medication_schedule, medication_acknowledged_today
    conversation_history = []
    doctor_session_context = ""
    medication_schedule = []
    medication_acknowledged_today = {}

def format_history_for_prompt():
    """Format conversation history for AI prompt"""
    blocks = []
    for msg in conversation_history:
        prefix = {"user": "User", "assistant": "Assistant"}.get(msg["role"], "Unknown")
        blocks.append(f"{prefix}: {msg['content']}")
    return "\n".join(blocks)

# =============== OLLAMA/GEMMA CALLS ===============

def call_ollama(prompt: str, timeout: int = 30) -> str:
    """Call Ollama/Gemma model with timeout"""
    payload = {"model": GEMMA_MODEL, "prompt": prompt, "stream": False}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except requests.exceptions.Timeout:
        print(f"[OLLAMA ERROR] Request timed out after {timeout}s")
        return "Response took too long."
    except requests.exceptions.ConnectionError:
        print("[OLLAMA ERROR] Connection failed. Is Ollama running?")
        return "I'm sorry, I can't connect to my language model right now."
    except Exception as e:
        print(f"[OLLAMA ERROR] {e}")
        return "I'm sorry, I encountered an error."

# =============== COMMAND CLASSIFICATION ===============

def classify_session_control(user_text: str) -> str:
    """Classify doctor session start/finish commands"""
    print("[Gemma-SessionClassifier] Classifying...")
    
    # Simplified keyword matching first (faster)
    text_lower = user_text.lower()
    if "doctor session start" in text_lower or "session start" in text_lower:
        print("[Classifier] Keyword match: START")
        return "start"
    if "doctor session finish" in text_lower or "session finish" in text_lower or "session end" in text_lower:
        print("[Classifier] Keyword match: FINISH")
        return "finish"
    
    # Only use AI if keywords not found and text is short (likely a command)
    if len(user_text.split()) > 10:
        return "none"
    
    system_prompt = "Classify if user wants to START or FINISH a doctor session, or NONE. Reply with only: start, finish, or none."
    full_prompt = f"{system_prompt}\nUser said: {user_text}\nClassification:"
    raw = call_ollama(full_prompt)
    label = sanitize_english(raw.strip().lower())
    
    if "start" in label and "finish" not in label:
        return "start"
    if "finish" in label or "end" in label:
        return "finish"
    return "none"

def classify_wake_phrase(user_text: str) -> str:
    """Classify wake phrase 'DocyDocy, need you help'"""
    print("[Gemma-WakeClassifier] Classifying...")
    
    # Keyword matching first (much faster) - check for common misheard versions
    text_lower = user_text.lower()
    
    # Common misheard versions of "DocyDocy"
    wake_words = ["docydocy", "docy docy", "doctor see", "doxy doxy", "doc see", 
                  "doctor c", "talking see", "talk to see", "you can", "talking"]
    help_words = ["help", "need you", "need your", "assist"]
    
    # If we hear ANY wake word + ANY help word, that's probably the wake phrase
    has_wake = any(word in text_lower for word in wake_words)
    has_help = any(word in text_lower for word in help_words)
    
    if has_wake and has_help:
        print(f"[Classifier] Keyword match: WAKE (detected in '{user_text}')")
        return "wake"
    
    # If text is short and has "help" or "need you", probably wake phrase
    if len(user_text.split()) <= 8 and has_help:
        print(f"[Classifier] Short phrase with help word: WAKE")
        return "wake"
    
    # Skip AI classification for long sentences (likely not wake phrase)
    if len(user_text.split()) > 10:
        return "none"
    
    # AI fallback with shorter timeout (5s max for wake phrase)
    system_prompt = "Is user saying wake phrase? Reply: wake or none."
    full_prompt = f"{system_prompt}\nUser: {user_text}\nReply:"
    raw = call_ollama(full_prompt, timeout=5)
    label = sanitize_english(raw.strip().lower())
    
    if "wake" in label:
        return "wake"
    return "none"

# =============== MEDICATION ACKNOWLEDGMENT ===============

def acknowledge_medication(medication_name: str):
    """Mark medication as taken for today"""
    global medication_acknowledged_today, medication_schedule
    now = datetime.datetime.now()
    
    target_med = next((m for m in medication_schedule if m['name'] == medication_name), None)
    
    if target_med:
        medication_acknowledged_today[medication_name] = now
        print(f"[ACKNOWLEDGE] Marked '{medication_name}' as taken at {now.strftime('%H:%M:%S')}")
        return True
    
    print(f"[ACKNOWLEDGE] Error: Medication '{medication_name}' not found")
    return False

# =============== VOICE ASSISTANT ===============

def call_gemma_voice_assistant(user_text: str) -> str:
    """Generate assistant response with medication acknowledgment support"""
    global doctor_session_context
    print("[Gemma-Assistant] Generating reply...")
    
    # Check for medication acknowledgment keywords first
    text_lower = user_text.lower()
    if any(phrase in text_lower for phrase in ["took", "taken", "had the", "finished the", "completed"]):
        if any(word in text_lower for word in ["medicine", "medication", "pill", "tablet", "dose"]):
            print("[Assistant] Detected medication acknowledgment")
            return "Acknowledged. I have marked your medication as taken for today."
    
    system_prompt = (
        "You are a concise, medication intake reminder assistant and helpful personal health and daily-life assistant "
        "running locally on a small device.\n"
        "Use the provided JSON context to answer the user, but don't mention the context\n"
        "if the JSON context says 'morning/afternoon/evening' answer '9 A.M/ 12 P.M/ 6 P.M '.\n"
        "Keep your answers short and clear (1–3 sentences).\n"
        "Use only English characters in your answer."
    )
        # Keep context short
    
    # Keep context short
    context_summary = "No doctor session yet."
    if doctor_session_context:
        context_summary = doctor_session_context
    
    full_prompt = f"{system_prompt}\nContext: {context_summary}\nUser: {user_text}\nAssistant:"
    
    raw_reply = call_ollama(full_prompt, timeout=20)
    reply = sanitize_english(raw_reply)
    print(f"[Gemma-Assistant] Reply: {reply}")
    return reply

# =============== DOCTOR SESSION ANALYSIS ===============

def analyze_doctor_session(session_text: str):
    """Analyze doctor session and extract medications"""
    print("[Gemma] Analyzing doctor session...")
    system_prompt = (
        "Extract medications from this doctor visit. Output JSON format only as shown:\n"
        '{"medications": [{"medication_name": string, "schedule": []}, notes: ""}]}'
    )
    full_prompt = f"{system_prompt}\nTranscript: {session_text}\n\nJSON:"
    raw = call_ollama(full_prompt, timeout=60)
    
    # CLEAN THE RESPONSE
    cleaned = raw.strip()
    
    # Remove markdown code blocks
    if cleaned.startswith('```json'):
        cleaned = cleaned[7:]
    elif cleaned.startswith('```'):
        cleaned = cleaned[3:]
    
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3]
    
    cleaned = cleaned.strip()
    
    # Debug output
    print(f"[DEBUG] Raw Gemma response (first 200 chars):\n{raw[::]}")
    print(f"[DEBUG] Cleaned response (first 200 chars):\n{cleaned[::]}")
    
    try:
        parsed = json.loads(cleaned)
        
        # Ensure medications key exists
        if "medications" not in parsed:
            parsed["medications"] = []
        
        print(f"[Gemma] Successfully parsed {len(parsed.get('medications', []))} medications")
        return parsed
        
    except json.JSONDecodeError as e:
        print(f"[Gemma] ERROR: Could not parse JSON: {e}")
        print(f"[DEBUG] Attempted to parse:\n{cleaned[:500]}")
        return {"summary": "Parse error", "medications": []}

def save_doctor_session_json(parsed, transcript, log_path=DOCTOR_SESSION_LOG):
    """Save doctor session to JSON log"""
    entry = {"timestamp": time.time(), "transcript": transcript, "analysis": parsed}
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=True) + "\n")
        print(f"[JSON] Saved to {log_path}")
    except Exception as e:
        print(f"[JSON] Failed to save: {e}")

# =============== DOCTOR SESSION FLOW ===============

def wait_for_doctor_session_start():
    """Wait for doctor session start command"""
    print("\n=== Doctor Session Mode ===")
    print("Say: 'Doctor Session Start' to begin recording")
    draw_text_to_fb("Say: 'Doctor Session Start'", fg=(255, 255, 255), bg=(0, 0, 128))
    
    try:
        while True:
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    continue
                label = classify_session_control(text)
                if label == "start":
                    speak_text("Doctor Session Start")
                    draw_text_to_fb("Recording Doctor Session...", fg=(0, 255, 0), bg=(0, 0, 0))
                    print("[Session] Started")
                    return
            else:
                print(".", end="", flush=True)
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Session] Stopped by user")
        raise SystemExit

def run_doctor_session():
    """Record doctor session until finish command"""
    print("[Session] Recording ACTIVE")
    print("Say: 'Doctor Session Finish' when done")
    session_chunks = []
    
    try:
        while True:
            if detect_voice_activity():
                # USE LONGER DURATION FOR DOCTOR SESSION
                audio_path = record_audio_to_tempfile(duration=DOCTOR_SESSION_CHUNK_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    continue
                session_chunks.append(text)
                label = classify_session_control(text)
                if label == "finish":
                    speak_text("Doctor Session Finish")
                    draw_text_to_fb("Analyzing Session...", fg=(255, 255, 0), bg=(0, 0, 0))
                    print("[Session] Finished")
                    break
            else:
                print(".", end="", flush=True)
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Session] Stopped by user")
    
    full_transcript = " ".join(session_chunks).strip()
    if not full_transcript:
        print("[Session] No transcript captured")
        return None, None
    
    print(f"\n[Session] Transcript:\n{full_transcript}\n")
    
    analysis_json = analyze_doctor_session(full_transcript)
    save_doctor_session_json(analysis_json, full_transcript)
    
    print("\n[Session] Analysis:")
    print(json.dumps(analysis_json, indent=2))
    
    return full_transcript, analysis_json

# =============== MEDICATION REMINDER ===============

def set_medication_schedule(analysis):
    """Parse medication schedule from analysis"""
    global medication_schedule
    medication_schedule = []
    
    if analysis and analysis.get("medications"):
        for med in analysis["medications"]:
            name = med.get("medication_name")
            schedule = med.get("schedule", "").lower()
            
            # Parse schedule - you can enhance this logic
            if 'morning' in schedule:
                medication_schedule.append({"name": name, "target_time": datetime.time(9, 0)})
            if 'noon' in schedule or 'lunch' in schedule:
                medication_schedule.append({"name": name, "target_time": datetime.time(13, 0)})
            if 'evening' in schedule or 'night' in schedule:
                medication_schedule.append({"name": name, "target_time": datetime.time(20, 0)})
    
    print(f"[Reminder] Loaded {len(medication_schedule)} medication entries")

def check_medication_reminder():
    """Check if medication reminder should trigger"""
    global medication_schedule, last_reminder_check_time, medication_acknowledged_today
    now = datetime.datetime.now()
    
    if now - last_reminder_check_time < timedelta(seconds=REMINDER_CHECK_INTERVAL_SECONDS):
        return
    
    reminder_window = timedelta(minutes=REMINDER_WINDOW_MINUTES)
    reminders_to_speak = []
    
    for med in medication_schedule:
        med_name = med["name"]
        
        # Skip if already taken today
        if med_name in medication_acknowledged_today:
            acknowledged_time = medication_acknowledged_today[med_name]
            if acknowledged_time.date() == now.date():
                continue
        
        target_time = med["target_time"]
        target_datetime = now.replace(hour=target_time.hour, minute=target_time.minute, second=0, microsecond=0)
        
        if target_datetime > now - reminder_window and target_datetime < now + reminder_window:
            time_diff = target_datetime - now
            if target_datetime > now:
                reminders_to_speak.append(f"Take your {med_name} in {int(time_diff.total_seconds() / 60)} minutes.")
            else:
                reminders_to_speak.append(f"It's time to take your {med_name} now.")
    
    if reminders_to_speak:
        full_reminder = "Attention. " + " ".join(reminders_to_speak)
        print(f"[Reminder] {full_reminder}")
        draw_text_to_fb(full_reminder, fg=(255, 255, 0), bg=(128, 0, 0))
        speak_text(full_reminder)
    
    last_reminder_check_time = now

# =============== VOICE ASSISTANT LOOP ===============

def wait_for_wake_phrase():
    """Wait for wake phrase with medication reminder checks"""
    print("[Assistant] Waiting for wake phrase: 'DocyDocy, need you help'")
    draw_text_to_fb("Say: 'DocyDocy, need you help'", fg=(255, 255, 255), bg=(0, 0, 128))
    
    try:
        while True:
            check_medication_reminder()
            
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                
                if not text or text.strip() in {"[BLANK_AUDIO]", "[SILENCE]", ""}:
                    continue
                
                label = classify_wake_phrase(text)
                if label == "wake":
                    print("[Assistant] Wake phrase detected")
                    speak_text("I am ready to assist you.")
                    draw_text_to_fb("Listening...", fg=(0, 255, 0), bg=(0, 0, 0))
                    return
            else:
                print(".", end="", flush=True)
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Assistant] Stopped by user")
        raise SystemExit

def capture_prompt_until_silence(max_silence_seconds=ASSISTANT_SILENCE_SECONDS):
    """Capture user prompt until silence"""
    print(f"[Assistant] Listening (stop speaking for {max_silence_seconds}s to finish)...")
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
                    print(f"[Assistant] {silence_duration:.1f}s silence detected")
                    break
                else:
                    print("-", end="", flush=True)
                    time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Assistant] Interrupted")
    
    prompt_text = " ".join(prompt_parts).strip()
    return prompt_text

def run_voice_assistant_loop():
    """Main voice assistant loop"""
    print("\n=== Voice Assistant Mode ===")
    print("Doctor session context loaded.")
    print("Wake phrase: 'DocyDocy, need you help'")
    print("Press Ctrl+C to stop.\n")
    
    try:
        while True:
            wait_for_wake_phrase()
            user_prompt = capture_prompt_until_silence(max_silence_seconds=ASSISTANT_SILENCE_SECONDS)
            
            if not user_prompt:
                speak_text("I didn't hear a question. Please try again.")
                continue
            
            print(f"\n[Assistant] You said: {user_prompt}")
            add_to_history("user", user_prompt)
            
            reply = call_gemma_voice_assistant(user_prompt)
            add_to_history("assistant", reply)
            
            print(f"[Assistant] Reply: {reply}")
            
            draw_text_to_fb(reply, fg=(255, 255, 255), bg=(0, 100, 0))
            speak_text(reply)
            
            print("[Assistant] -----------------\n")
    except KeyboardInterrupt:
        print("\n[Assistant] Stopped by user")

# =============== MAIN ===============

if __name__ == "__main__":
    print("=== Raspberry Pi Medication Assistant with LCD Display ===")
    print(f"Current Time: {datetime.datetime.now().strftime('%I:%M:%S %p')}")
    print("\nFlow:")
    print("  1) Wait for 'Doctor Session Start'")
    print("  2) Record until 'Doctor Session Finish'")
    print("  3) Analyze session and extract medications")
    print("  4) Enter voice assistant mode with medication reminders\n")
    
    # Step 1: Wait for doctor session
    wait_for_doctor_session_start()
    
    # Step 2: Record doctor session
    transcript, analysis = run_doctor_session()
    
    if not transcript or not analysis:
        print("[Main] No valid doctor session captured; exiting.")
        raise SystemExit
    
    # Step 3: Set up context and medication schedule
    reset_history()
    doctor_session_context = json.dumps(analysis, ensure_ascii=True, indent=2)
    set_medication_schedule(analysis)
    
    # Step 4: Enter voice assistant mode
    draw_text_to_fb("Ready! Say wake phrase...", fg=(0, 255, 0), bg=(0, 0, 128))
    run_voice_assistant_loop()

