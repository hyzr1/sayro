# Sayro voice experiments

This directory adds a full-quality offline renderer and the Smooth Windows call prototype. It does not start training, place calls, or include private references, recordings, model weights or keys.

## Full-quality reference

From the repo root, follow the main README for the pinned model downloads. Use a fresh virtual environment with one ONNX Runtime distribution. For CUDA install the matching NVIDIA runtime libraries and run the following with a mono 24 kHz reference you have permission to use.

    python -m pip install -r voice/requirements.txt
    python voice/render.py reference.wav "Wait, did you say Tuesday, or was it Thursday?" --cuda --cache

This writes full.wav using the unshortened 10-step decoder, full prompt and a single waveform pass. The speech-token model is still Q4. Omit --cuda for CPU. Add --decoder-reference clean.wav to use a separately isolated recording of the same speaker for waveform generation while retaining the first recording for speech-token conditioning. The original listening comparison reused fixed tokens across decoders. New recordings and runtime randomness affect the result.

## Streaming comparison

    python build_smooth.py
    python voice/render.py reference.wav "Wait, did you say Tuesday, or was it Thursday?" --cuda --smooth

The separate build stores large weights in half precision with casts for computation. It keeps the original INT4 build intact. Smooth uses 14 initial tokens, 19 subsequent tokens, four future tokens, 24 context tokens and an 80-token reference cap. It moves boundaries toward quiet frames and aligns overlapping waveforms before blending. Small length changes are intentional. The full decoder is the listening reference. No claim of identical audio or real-time performance on other GPUs.

## Local practice call

Run the cache command above once. Place a Windows CUDA llama.cpp distribution including llama-server.exe under voice/llcuda, Qwen2.5 1.5B Instruct Q4 as voice/qwen.gguf and the extracted Vosk English model at voice/vosk-model-small-en-us-0.15. Run python voice/soft.py and visit http://127.0.0.1:18781/ when ready. Use headphones. The service binds loopback on ports 18781 through 18783. Keep one session active. Browser speech synthesis can provide a local English backup after a three-second delay. Speech recognition and the small dialogue model can make errors.

Without private timing weights the demo uses a 340 ms default with phrase-specific overrides and disables experimental acknowledgments. Optional research scripts turn.py and projection.py expect local paired activity features at voicefit/<session>-speaker{1,2}.flac.features.npz with a db array of 10 ms levels. Substitute authorized recordings and update the session lists before using them. The browser loads optional projection.npz and the server reads turn.npy from voice/. These experimental timing models are separate from voice synthesis.

For a microphone state-machine smoke test run node test_ui.cjs inside voice/. The test uses mock audio. Source packaging was tested with syntax and mock checks only. The original workspace used locally installed models and a separate dependency layout.
