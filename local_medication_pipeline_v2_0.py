# local_medication_pipeline.py

import tempfile
import sounddevice as sd
import soundfile as sf
import whisper
import requests
import json
import numpy as np
import time

# --------------- Config ---------------

SAMPLE_RATE = 16000
DEVICE_INDEX = None  # set to specific device index if needed
VAD_THRESHOLD = 0.02
WHISPER_MODEL_NAME = "small"  # change to "tiny" if you want lighter model
OLLAMA_URL = "http://localhost:11434/api/generate"
GEMMA_MODEL = "gemma:2b"

DOCTOR_SESSION_LOG = "doctor_sessions.jsonl"

CHUNK_DURATION_SECONDS = 4.0           # all recorded chunks = 4 seconds
ASSISTANT_SILENCE_SECONDS = 4.0        # 4 seconds of silence to end prompt


# ------------- Global state -----------

_whisper_model_cache = {}
conversation_history = []  # list of {"role": "user"/"assistant"/"system", "content": str}
MAX_HISTORY_TURNS = 10


# ------------- Audio helpers ----------

def detect_voice_activity(duration=0.5, samplerate=SAMPLE_RATE, threshold=VAD_THRESHOLD):
    """
    Listen for a short duration and check if audio level exceeds threshold.
    Returns True if voice/sound detected, False otherwise.
    """
    audio = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype="float32",
        device=DEVICE_INDEX,
    )
    sd.wait()
    rms = np.sqrt(np.mean(audio ** 2))
    return rms > threshold


def record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS, samplerate=SAMPLE_RATE):
    """
    Record audio for a fixed duration (default 4 seconds) and save to a temporary WAV file.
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
    print("[Record] Saved:", tmp_file.name)
    return tmp_file.name


# ------------- Whisper STT ------------

def get_whisper_model():
    if "model" not in _whisper_model_cache:
        print(f"\n[Whisper] Loading model: {WHISPER_MODEL_NAME} ...")
        _whisper_model_cache["model"] = whisper.load_model(WHISPER_MODEL_NAME)
    return _whisper_model_cache["model"]


def transcribe_with_whisper(audio_path):
    model = get_whisper_model()
    print(f"[Whisper] Transcribing: {audio_path}")
    result = model.transcribe(audio_path)
    text = result.get("text", "").strip()
    print(f"[Whisper] Text: {text!r}")
    return text


# ------------- Conversation history ----

def add_to_history(role, content):
    """
    role: "user", "assistant", or "system"
    content: str
    """
    global conversation_history
    conversation_history.append({"role": role, "content": content})
    # keep last N turns
    if len(conversation_history) > MAX_HISTORY_TURNS:
        conversation_history = conversation_history[-MAX_HISTORY_TURNS:]


def reset_history():
    global conversation_history
    conversation_history = []


def format_history_for_prompt():
    """
    Flatten our simple conversation history into a text block
    for the /generate prompt.
    """
    blocks = []
    for msg in conversation_history:
        if msg["role"] == "user":
            prefix = "User"
        elif msg["role"] == "assistant":
            prefix = "Assistant"
        else:
            prefix = "System"
        blocks.append(f"{prefix}: {msg['content']}")
    return "\n".join(blocks)


# ------------- Gemma low-level call ----

def call_ollama(prompt: str) -> str:
    payload = {
        "model": GEMMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    resp = requests.post(OLLAMA_URL, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "").strip()


# ------------- Command classification ---

def classify_session_control(user_text: str) -> str:
    """
    Use Gemma to decide if user_text means starting or ending doctor session.
    Returns one of: "start", "end", "none".
    """
    print("\n[Gemma-SessionClassifier] Classifying session control...")
    system_prompt = (
        "You are a command classifier for a voice-controlled doctor session recorder.\n"
        "The user may say short phrases like 'Doctor Session Start' or 'Doctor Session End'.\n"
        "Most of the time, they are just talking normally and you must return 'none'.\n"
        "Only when the user VERY CLEARLY says something extremely close to these exact\n"
        "phrases (as a SHORT command), classify as:\n"
        "- start  (start a doctor session)\n"
        "- end    (end a doctor session)\n"
        "In ALL OTHER CASES return 'none'.\n"
        "Return only a single word: start, end, or none. No explanation."
    )

    full_prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"
    raw = call_ollama(full_prompt)
    label = raw.strip().lower()
    print(f"[Gemma-SessionClassifier] Raw label: {label!r}")

    if label in {"start", "end", "none"}:
        return label
    if "start" in label and "end" not in label:
        return "start"
    if "end" in label and "start" not in label:
        return "end"
    return "none"


def classify_wake_phrase(user_text: str) -> str:
    """
    Use Gemma to decide if user_text is the assistant wake phrase
    'DocyDocy, need you help' (or a close variation).
    Returns 'wake' or 'none'.
    """
    print("\n[Gemma-WakeClassifier] Classifying wake phrase...")
    system_prompt = (
        "You are a command classifier for a voice-controlled assistant.\n"
        "The wake phrase is 'DocyDocy, need you help' or close variations like\n"
        "'DocyDocy, I need your help' or 'DocyDocy, need your help'.\n"
        "Classify whether the user is trying to wake the assistant with this phrase.\n"
        "Return only:\n"
        "- wake  (if the user is clearly using the wake phrase)\n"
        "- none  (for anything else)\n"
        "Return only this single word, no explanation."
    )

    full_prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"
    raw = call_ollama(full_prompt)
    label = raw.strip().lower()
    print(f"[Gemma-WakeClassifier] Raw label: {label!r}")

    if label in {"wake", "none"}:
        return label
    if "wake" in label:
        return "wake"
    return "none"


# ------------- Gemma doctor summary ----

def analyze_doctor_session(session_text: str):
    """
    Send the full doctor session transcript to Gemma and ask for a JSON summary.
    """
    print("\n[Gemma] Analyzing doctor session...")

    system_prompt = (
        "You are a medical consultation summarizer.\n"
        "The user will provide the full transcript of a doctor visit.\n"
        "Your job is to create a structured JSON object summarizing the session.\n"
        "Output ONLY valid JSON. No explanations, no markdown, no extra text.\n"
        "JSON format:\n"
        "{\n"
        '  \"summary\": string,                // concise summary of the visit\n'
        '  \"medications\": [                 // list of medications discussed\n'
        "    {\n"
        '      \"medication_name\": string,\n'
        '      \"dose_mg\": number | null,\n'
        '      \"schedule\": string,          // e.g. \"twice a day after meals\"\n'
        '      \"start_date\": string | null,\n'
        '      \"end_date\": string | null,\n'
        '      \"notes\": string\n'
        "    }\n"
        "  ],\n"
        '  \"follow_up_actions\": [string],   // things the patient should do\n'
        '  \"important_warnings\": [string]   // key cautions, red flags\n'
        "}\n"
    )

    full_prompt = (
        f"{system_prompt}\n\n"
        f"Doctor session transcript:\n{session_text}\n\n"
        "Assistant:"
    )

    raw = call_ollama(full_prompt)
    print("[Gemma] Raw JSON response:", raw)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        print("[Gemma] WARNING: Could not parse JSON, wrapping raw text.")
        parsed = {"raw_response": raw}

    print("[Gemma] Parsed JSON summary ready.")
    return parsed


def save_doctor_session_json(parsed, transcript, log_path=DOCTOR_SESSION_LOG):
    """
    Append doctor session info to a JSONL log.
    """
    entry = {
        "timestamp": time.time(),
        "transcript": transcript,
        "analysis": parsed,
    }
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"[JSON] Saved doctor session entry to {log_path}")
    except Exception as e:
        print(f"[JSON] Failed to save doctor session entry: {e}")


# ------------- Voice assistant ---------

def call_gemma_voice_assistant(user_text: str) -> str:
    """
    Generic voice assistant using current conversation history
    (which includes doctor session context after it is captured).
    """
    print("\n[Gemma-Assistant] Generating reply...")

    system_prompt = (
        "You are a concise, helpful personal health and daily-life assistant "
        "running locally on a small device.\n"
        "The user speaks through a microphone; your replies are shown as text on the screen.\n"
        "Use the doctor session context if it is relevant, but do NOT invent medical advice.\n"
        "If you are not sure about something medical, say so and suggest contacting a doctor.\n"
        "Keep your answers short and clear (1–3 sentences).\n"
    )

    history_block = format_history_for_prompt()
    full_prompt = (
        f"{system_prompt}\n\n"
        f"Conversation so far:\n{history_block}\n\n"
        f"User: {user_text}\n"
        f"Assistant:"
    )

    reply = call_ollama(full_prompt)
    print("[Gemma-Assistant] Reply:", reply)
    return reply


# ------------- Doctor session logic ----

def wait_for_doctor_session_start():
    """
    Wait until Gemma classifies a spoken utterance as 'start'.
    """
    print("\n=== Doctor Session Mode ===")
    print("Say something like: 'Doctor Session Start' to begin recording the doctor visit.")
    print("Listening... (Ctrl+C to exit)\n")

    try:
        while True:
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    print("[Session] Empty transcription, continuing...")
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
    """
    After 'start' is detected, record chunks and accumulate transcript
    until Gemma classifies an utterance as 'end'.

    We ALWAYS store each chunk. The 'start'/'end' phrases will be part of
    the transcript, which is fine – Gemma can ignore them when summarising.
    """
    print("\n[Session] Doctor session recording ACTIVE.")
    print("Say something like: 'Doctor Session End' when the visit is finished.\n")

    session_chunks = []

    try:
        while True:
            # Only record when there's voice, to avoid silence files.
            if detect_voice_activity():
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if not text:
                    print("[Session] Empty transcription, continuing...")
                    continue

                # 1) ALWAYS store the text
                session_chunks.append(text)

                # 2) Ask Gemma if this chunk is a control phrase
                label = classify_session_control(text)
                print(f"[Session] Classifier label: {label!r} for text: {text!r}")

                if label == "end":
                    print("\n[Session] Detected END command. Finishing session recording...")
                    # We KEEP this chunk in the transcript now
                    break

                # If it's 'start' or 'none', we simply keep recording

            else:
                # Just a small visual heartbeat
                print(".", end="", flush=True)
                time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[Session] Stopped by user.")
        # Still use whatever has been recorded so far.

    # Debug: show how many chunks we actually collected
    print(f"[Session] Collected {len(session_chunks)} chunks.")

    # Combine all chunks into a single transcript
    full_transcript = " ".join(session_chunks).strip()
    if not full_transcript:
        print("[Session] No doctor session transcript captured.")
        return None, None

    print("\n[Session] ===== DOCTOR SESSION TRANSCRIPT =====")
    print(full_transcript)
    print("[Session] ======================================\n")

    # Analyze with Gemma and save JSON
    analysis_json = analyze_doctor_session(full_transcript)
    save_doctor_session_json(analysis_json, full_transcript)

    print("\n[Session] ===== DOCTOR SESSION JSON =====")
    print(json.dumps(analysis_json, ensure_ascii=False, indent=2))
    print("[Session] =================================\n")

    return full_transcript, analysis_json


# ------------- Wake + prompt capture ----

def wait_for_wake_phrase():
    """
    Wait until Gemma classifies an utterance as the wake phrase:
    'DocyDocy, need you help' (or close variation).
    """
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
    """
    After wake phrase, capture user speech as a single prompt.
    Keep recording/transcribing chunks until at least `max_silence_seconds`
    of continuous silence is observed.
    """
    print(f"[Assistant] Listening for your prompt (stop speaking for {max_silence_seconds:.0f}s to finish)...")
    prompt_parts = []

    last_voice_time = time.time()

    try:
        while True:
            if detect_voice_activity():
                # user is speaking -> record a chunk (4 seconds)
                audio_path = record_audio_to_tempfile(duration=CHUNK_DURATION_SECONDS)
                text = transcribe_with_whisper(audio_path)
                if text:
                    prompt_parts.append(text)
                    last_voice_time = time.time()
            else:
                # check silence duration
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


# ------------- Voice assistant loop ----

def run_voice_assistant_loop():
    """
    After the doctor session has been processed, run a continuous
    voice assistant loop using the doctor session context:
    - Wait for 'DocyDocy, need you help' (via Gemma)
    - Capture prompt until 4s silence
    - Reply once, then go back to waiting for wake phrase
    """
    print("\n=== Voice Assistant Mode ===")
    print("Doctor session context loaded.")
    print("Wake phrase: 'DocyDocy, need you help'.")
    print("After wake, speak your question; stop talking to send it (4s silence).")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            # 1) Wait for wake phrase
            wait_for_wake_phrase()

            # 2) Capture full prompt until 4 seconds of silence
            user_prompt = capture_prompt_until_silence(max_silence_seconds=ASSISTANT_SILENCE_SECONDS)
            if not user_prompt:
                print("[Assistant] Empty prompt, returning to wake listening...")
                continue

            print("\n[Assistant] ----- TURN -----")
            print("You said:", user_prompt)

            # 3) Update history and call assistant
            add_to_history("user", user_prompt)
            reply = call_gemma_voice_assistant(user_prompt)
            add_to_history("assistant", reply)

            # 4) Show reply on screen
            print("Assistant:", reply)
            print("[Assistant] -----------------\n")

            # 5) Loop back to listening for wake phrase
    except KeyboardInterrupt:
        print("\n[Assistant] Stopped by user.")


# ------------- Main --------------------

if __name__ == "__main__":
    print("=== Local Doctor Session + DocyDocy Assistant ===")
    print("Flow:")
    print("  1) Wait for 'Doctor Session Start' (Gemma classifier)")
    print("  2) Record until 'Doctor Session End' (Gemma classifier) with 4s chunks")
    print("  3) Summarize + save JSON, print transcript + JSON")
    print("  4) Reset context, seed with doctor JSON")
    print("  5) Enter wake-based assistant mode:")
    print("     - Wake with 'DocyDocy, need you help'")
    print("     - Capture prompt until 4s silence")
    print("     - Show reply, then wait for wake again\n")

    # 1) Wait for the start command (classified by Gemma)
    wait_for_doctor_session_start()

    # 2) Run doctor session recording and analysis
    transcript, analysis = run_doctor_session()
    if not transcript or not analysis:
        print("[Main] No valid doctor session captured; exiting.")
        raise SystemExit

    # 3) Reset conversation history, then prime it with doctor session context
    reset_history()
    doctor_context_str = json.dumps(analysis, ensure_ascii=False, indent=2)
    add_to_history(
        "system",
        "Latest doctor session context (JSON):\n" + doctor_context_str
    )

    # 4) Enter voice assistant loop (DocyDocy)
    run_voice_assistant_loop()
