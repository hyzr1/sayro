# Sayro

Experimental English text-to-speech for conversational sales agents. Sayro runs Chatterbox locally with a quantized speech transformer and a three-step, mixed INT4 decoder. It produces one complete 24 kHz WAV per request. Streaming, transcription and calls are future work.

**Model team** · [Start with the engineering roadmap](ROADMAP.md)

## Run a demo

Use Python 3.11 in a fresh virtual environment. Run from the repository root. Allow about 2 GB for model assets plus runtime packages.

~~~sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux instead: source .venv/bin/activate
python -m pip install -r requirements.txt onnxruntime==1.32.0
python download.py
python build.py
python say.py "Hey, how are you?"
~~~

For NVIDIA CUDA 12 use the following install **instead of** the CPU install in a fresh environment. Use a compatible NVIDIA driver. Run download and build as above.

~~~sh
python -m pip install -r requirements.txt "onnxruntime-gpu[cuda,cudnn]==1.23.2"
python say.py "Okay, so I just spent like ten minutes looking for my phone. And I was on the phone. With my mom." --cuda --runs 4 --output story.wav
~~~

The first run writes the file. Each run reports generation and decoding separately, excluding model loading, reference encoding and disk writes. Discard run one for warm averages. Use short prompts under 20 seconds. For a different voice, supply an authorized 24 kHz mono recording with `--reference voice.wav`. The demo uses the upstream default. No private voice data is included.

## What changed

[Chatterbox](https://github.com/resemble-ai/chatterbox) supplies the model. The inference loop adapts the [ONNX community example](https://huggingface.co/onnx-community/chatterbox-ONNX). See [upstream MIT notice](CHATTERBOX-LICENSE). The downloader verifies pinned assets against SHA256SUMS. The builder groups the original ten flow intervals at indices 0, 2 and 4, removes unused nodes and packs eligible constant matrix weights into 4-bit blocks of 32. This experimental schedule was chosen by listening. It is specific to this graph revision.

## Historical baseline

On a shared RTX 4070, three warm runs of the phone story with a private reference averaged 2.061 s for 145 speech tokens and 0.377 s for decoding. Total 2.438 s for 5.80 s of audio (real-time factor 0.42). A separate fixed 153-token decoder test averaged 0.501 s over five warm runs versus 13.64 s in one CPU run. Different references and load will change timings. The full clip must finish before playback starts.

Only use recordings with appropriate permissions. Keep voice data local. Review consent, disclosure and opt-out requirements before deploying any calling system.
# Casual reference prompt

Use a clean 24 kHz mono reference recording with permission.

~~~sh
python say.py "Oh, okay. So when you're out on a job, you're, like... you're just calling people back whenever you get a chance?" --reference voice.wav --exaggeration 0.4 --temperature 0.75 --seed 66 --decoder three --output casual.wav
~~~

Set `--decoder full` for the original ten-step FP32 decoder. The speech transformer remains INT4. Each CLI call generates a complete utterance. See [voice experiment notes](VOICE_EXPERIMENTS.md) for the mixed-decoder baseline, known artifacts and comparison method.

See [voice experiments](voice/README.md) for full-quality offline rendering and the Smooth local practice call.

[Downloadable learned weights and restoration instructions](weights/README.md)
