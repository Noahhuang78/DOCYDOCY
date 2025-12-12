## local_medication_pipeline version history
- Early tests of DOCYDOCY on windows laptop without implementation of TTS and LCD display
### local_medication_pipeline_v1.0 - Initial Implementation
- Basic voice-activated medical assistant pipeline
- Whisper (base model) for speech-to-text
- Static VAD threshold (0.02)
- Variable chunk durations for different contexts
- 8-second silence threshold for assistant mode

### local_medication_pipeline_v2.0 - Performance & Standardization
- **Whisper model upgrade**: base → small (better accuracy)
- **Standardized audio chunks**: 4.0 seconds across all recording contexts
- **Faster response time**: 8s → 4s silence threshold for assistant prompts
- Improved user experience with consistent timing

### local_medication_pipeline_v3.0 - Robustness & Reliability
- **Adaptive VAD**: Dynamic threshold based on noise floor (0.01 base)
- **Text sanitization**: ASCII-only output to prevent encoding issues
- **Language forcing**: Whisper language="en" for English-only transcription
- **Cross-platform compatibility**: Safe JSON printing with ensure_ascii=True
- Better performance in varying acoustic environments

### local_medication_pipeline_v4.0 - Edge Computing Optimization
- **Complete STT replacement**: Python Whisper → Whisper.cpp (C++ subprocess)
- **Quantized model**: tiny.en for faster, memory-efficient inference
- **Raspberry Pi optimized**: Lower memory footprint, faster startup
- **Enhanced error handling**: Subprocess timeout protection and detailed logging

## Tests Version History
- Intermediary iterations of DOCYDOCY tested on windows and later to be deployed and tested on Raspberry Pi. (Still missing LCD integration)
### test_v1 - Context Management Foundation
- **Windows Whisper.cpp integration** (C:\Users\NoahHuang\whisper.cpp)
- **Critical fix**: File handle closure before subprocess access
- **Context architecture**: Separated `conversation_history` from `doctor_session_context`
- **Conversation management**: User/assistant dialogue tracking (max 10 turns)
- **Persistent context**: Doctor session JSON stored globally for all assistant interactions
- **Session control**: "Doctor Session Start" → record → "Doctor Session Finish"
- Temp file cleanup in transcription error handling

### test_v2 - Text-to-Speech Integration
- **New dependency**: `pyttsx3` for offline TTS
- **TTS function**: `speak_text()` with error handling
- **Assistant voice output**: Responses now spoken aloud after generation
- **Audio feedback**: Empty prompt detection with TTS message
- **Improved UX**: Visual + auditory assistant interaction
- Shortened system prompt for faster TTS delivery (1-3 sentences)

### test_v3 - Comprehensive Audio Feedback
- **Extended TTS coverage**:
  - "Doctor session start" confirmation
  - "Doctor session finish" confirmation  
  - "I am ready to assist you" on wake phrase detection
  - Empty prompt handling
- **User guidance**: Audio cues at every interaction point
- **Seamless workflow**: Hands-free operation with audio confirmations
- Cleaner code comments and structure

### test_v4 - Medication Reminder System
- **New imports**: `datetime`, `timedelta` for time-based features
- **Device configuration**: `DEVICE_INDEX = 1` (explicit audio device selection)
- **Global reminder state**:
  - `medication_schedule` list
  - `last_reminder_check_time` tracking
  - `REMINDER_CHECK_INTERVAL_SECONDS = 300` (5-minute checks)
  - `REMINDER_WINDOW_MINUTES = 60` (notify if within 1 hour)
- **New functions**:
  - `set_medication_schedule(analysis)`: Parse doctor session for medication times
  - `check_medication_reminder()`: Time-based reminder checks
- **Schedule parsing**: Maps keywords (morning/noon/evening) to times (9:00/13:00/20:00)
- **Proactive reminders**: Checks during assistant idle time before wake phrase
- **False wake prevention**: Filters blank audio transcriptions (`[BLANK_AUDIO]`, `[SILENCE]`)
- **Integration**: Medication reminders run continuously in assistant loop



## Raspberry Pi Medication App (Final Iterations) Version History
- Final iterations of DOCYDOCY
### rasberrypi_medication_app_old - Framebuffer Display + Debug Mode
- **LCD integration**: Direct framebuffer writing (`/dev/fb0`)
- **RGB565 conversion**: 24-bit RGB → 16-bit framebuffer format
- **Word wrapping**: Automatic text wrapping for LCD display
- **Display function**: `draw_text_to_fb(text, fg, bg)` with centered text
- **Device index**: Explicit `DEVICE_INDEX = 1`
- **TTS implementation**: pyttsx3 with aplay subprocess
- **Medication acknowledgment**: `medication_acknowledged_today` dict to track taken medications
- **Debug mode**: Time check guardrails REMOVED for testing
  - Debug prints for current time vs last check
  - Debug prints for medication window calculations
  - Forced reminder checks (bypasses interval)
- **Reminder interval**: 60 seconds (1 minute checks)
- **Whisper.cpp**: Linux path `/home/rsp/whisper.cpp/build/bin/whisper-cli`
- **Test mode main**: Mock data for testing without doctor session

### rasberrypi_medication_app_old_2 - Production-Ready Clean Version
- **Removed debug mode**: Re-enabled time interval checks
- **Cleaner code structure**: Better comments and organization
- **Shebang added**: `#!/usr/bin/env python3` for direct execution
- **LCD color scheme**: Blue background (0, 0, 128) for idle state
- **Enhanced LCD feedback**:
  - Yellow text on red background for medication reminders
  - Green background for assistant replies
  - Different colors for different states
- **Production flow**: Full doctor session → medication schedule → assistant loop
- **Error handling**: Improved try-except blocks for LCD operations
- **Session controls**: Separate TTS for "Doctor Session Start/Finish"

### rasberrypi_medication_app_v2 - Streamlined Production
- **Identical to old_2** with minor refinements
- **File size**: 679 lines (vs 723 in old_2)
- Slight code cleanup and optimization
- Same core functionality and features

### rasberrypi_medication_app_v3 - Performance Optimization
- **Dual chunk durations**:
  - `CHUNK_DURATION_SECONDS = 4.0` (voice assistant - fast response)
  - `DOCTOR_SESSION_CHUNK_SECONDS = 20.0` (doctor recording - better context)
- **Optimized recording**: Longer chunks during doctor session reduce transcription overhead
- **Doctor session improvement**: 20-second chunks capture more complete thoughts
- **Assistant responsiveness**: Maintains 4-second chunks for quick interaction

