# EchoMind — A Fully Offline, Arm-Optimized Voice Assistant

EchoMind is a voice assistant that runs **entirely on-device, on Arm CPUs**, with
no cloud calls at inference time. It chains together three quantized/optimized
open-source models:

1. **whisper.cpp** — speech-to-text
2. **llama.cpp** (4-bit quantized LLM) — reasoning / reply generation
3. **pyttsx3** — text-to-speech (uses your OS's built-in voice engine)

This project targets **Track 1: Optimization** — it demonstrates real Arm CPU
inference speedups from 4-bit quantization (see `benchmark.py`), running
natively on Arm64 hardware with no GPU required.

---

## 1. Requirements

- An Arm64 device: Apple Silicon Mac (M1/M2/M3/M4), Raspberry Pi 4/5, or an
  AWS Graviton instance (e.g. `t4g.small`, free-tier eligible).
- Python 3.10+
- A microphone and speakers (for the live demo). Benchmarking alone needs no mic.

No Docker, no GPU drivers, no CUDA. Just Python + pip.

---

## 2. Setup (same on Mac / Pi / Graviton Linux)

```bash
# 1. Clone your repo (after you've pushed these files to GitHub)
git clone https://github.com/<your-username>/echomind.git
cd echomind

# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies (pure pip, prebuilt Arm64 wheels)
pip install -r requirements.txt
```

**macOS only:** if `sounddevice`/`portaudio` complains, run `brew install portaudio` first (Homebrew is usually already installed on dev Macs).

**Raspberry Pi / Linux only:** if `portaudio` is missing, run:
```bash
sudo apt update && sudo apt install -y portaudio19-dev
```

---

## 3. Download the models (one-time, ~600MB total)

```bash
mkdir -p models
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Qwen/Qwen2.5-0.5B-Instruct-GGUF',
                 filename='qwen2.5-0.5b-instruct-q4_k_m.gguf', local_dir='models')
hf_hub_download(repo_id='Qwen/Qwen2.5-0.5B-Instruct-GGUF',
                 filename='qwen2.5-0.5b-instruct-q8_0.gguf', local_dir='models')
"
```
The whisper.cpp speech model downloads automatically the first time `app.py` runs.

---

## 4. Run the voice assistant

```bash
python app.py
```

- You'll see `Listening...` — speak a question (e.g. "What's the capital of Japan?").
- After ~5 seconds it transcribes, thinks, and speaks the answer out loud.
- Console also prints the tokens/sec the LLM achieved on your Arm CPU — this is
  your live optimization proof.
- Press `Ctrl+C` to stop.

**Headless server (Graviton) note:** Graviton instances have no mic/speaker.
Either (a) run this on your Mac/Pi for the live demo, or (b) run `benchmark.py`
on Graviton to show optimized inference numbers, and demo the voice loop
separately on a device with audio hardware.

---

## 5. Run the benchmark (Track 1 proof artifact)

```bash
python benchmark.py
```

This runs 5 prompts through both the 4-bit and 8-bit quantized model and
prints a tokens/sec comparison table plus the speedup factor — screenshot
this output for your submission's proof artifacts / write-up.

---

## 6. What to show in your demo video (keep it under 3 minutes)

1. Open a terminal on your Arm device, show `uname -m` (confirms `arm64`/`aarch64`).
2. Run `python benchmark.py`, briefly show the speed table + speedup number.
3. Run `python app.py`, ask it 2–3 spoken questions live, let it answer out loud.
4. One sentence to camera on why on-device Arm inference matters (privacy,
   offline capability, no cloud cost).

---

## Project structure

```
echomind/
├── app.py            # main voice assistant loop
├── benchmark.py       # quantization speed benchmark (Track 1 proof)
├── requirements.txt
├── LICENSE            # MIT
├── README.md
└── models/            # (created by you; not committed — see .gitignore)
```

Add a `.gitignore` with `models/` and `venv/` in it before pushing, since GGUF
model files are large and shouldn't be committed to GitHub.
