"""
EchoMind — a fully offline, Arm-optimized voice assistant.

Pipeline:
  microphone -> whisper.cpp (speech-to-text)
             -> llama.cpp quantized LLM (reasoning / reply generation)
             -> pyttsx3 (text-to-speech, uses OS-native voice engine)

Everything runs locally on the CPU. No internet calls happen at inference
time (only the very first run downloads the small model files).

Run:
    python app.py
Then speak into your microphone after you see "Listening...".
Press Ctrl+C to stop.
"""

import time
import queue
import numpy as np
import sounddevice as sd
import pyttsx3
from pywhispercpp.model import Model as WhisperModel
from llama_cpp import Llama

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000          # whisper.cpp expects 16kHz mono audio
RECORD_SECONDS = 5           # length of each listening window
WHISPER_MODEL = "base.en"    # small, fast, quantized automatically by pywhispercpp
LLM_MODEL_PATH = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
LLM_CONTEXT = 2048
LLM_THREADS = 4              # tune to your Arm core count (Pi 5 = 4, M-series = 8+)

SYSTEM_PROMPT = (
    "You are EchoMind, a concise, friendly offline voice assistant. "
    "Keep answers under 3 sentences since they will be spoken aloud."
)


def record_audio(seconds: int, sample_rate: int) -> np.ndarray:
    """Record `seconds` of mono audio from the default microphone."""
    print("Listening...")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate,
                    channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


def transcribe(whisper_model: WhisperModel, audio: np.ndarray) -> str:
    segments = whisper_model.transcribe(audio)
    text = " ".join(seg.text for seg in segments).strip()
    return text


def generate_reply(llm: Llama, user_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    start = time.time()
    output = llm.create_chat_completion(messages=messages, max_tokens=120)
    elapsed = time.time() - start
    reply = output["choices"][0]["message"]["content"].strip()
    tokens_used = output["usage"]["completion_tokens"]
    tok_per_sec = tokens_used / elapsed if elapsed > 0 else 0
    print(f"[LLM] {tokens_used} tokens in {elapsed:.2f}s "
          f"-> {tok_per_sec:.1f} tok/s on this Arm CPU")
    return reply


def speak(engine: pyttsx3.Engine, text: str) -> None:
    print(f"EchoMind: {text}")
    engine.say(text)
    engine.runAndWait()


def main():
    print("Loading whisper.cpp model (speech-to-text)...")
    whisper_model = WhisperModel(WHISPER_MODEL, n_threads=LLM_THREADS)

    print("Loading quantized LLM (llama.cpp)...")
    llm = Llama(
        model_path=LLM_MODEL_PATH,
        n_ctx=LLM_CONTEXT,
        n_threads=LLM_THREADS,
        verbose=False,
    )

    tts_engine = pyttsx3.init()

    print("\nEchoMind is ready. Speak after 'Listening...' appears.\n")
    try:
        while True:
            audio = record_audio(RECORD_SECONDS, SAMPLE_RATE)
            user_text = transcribe(whisper_model, audio)
            if not user_text:
                print("(nothing heard, listening again)")
                continue
            print(f"You said: {user_text}")
            reply = generate_reply(llm, user_text)
            speak(tts_engine, reply)
            print()
    except KeyboardInterrupt:
        print("\nStopping EchoMind. Goodbye!")


if __name__ == "__main__":
    main()
