# Streaming

Roadmap P2. `Engine.stream` yields 24 kHz mono float32 chunks while tokens are still being generated. It stops on a `threading.Event`. Target: warm first audio under 300 ms (p50) and 500 ms (p95), with uninterrupted playback.

## Use it

~~~python
import threading
from sayro_engine import Engine
from sayro_stream import StreamConfig, to_pcm16

engine = Engine("three", cuda=True)
engine.condition(reference_audio)        # 24 kHz mono float32
cancel = threading.Event()              # set it when the caller barges in
for chunk in engine.stream("Hi, is this Siobhan?", cancel=cancel, config=StreamConfig()):
    send(to_pcm16(chunk))                # little-endian PCM16 bytes
~~~

Run the stream in a worker thread and set `cancel` from the call-handling thread. The stream stops at the next token or chunk boundary and yields nothing more. The worst case is one decoder call. Closing the generator also stops it.

## Two modes

**window** (default) decodes overlapping token windows during generation. The first chunk is decoded once `first_tokens + holdback_tokens` tokens exist. Each later chunk adds `chunk_tokens`. The `holdback_tokens` past each chunk's end give the decoder future context at the boundary. `context_tokens` before it are re-decoded and discarded, so the window starts mid-sound. Chunks join with an equal-power crossfade of `fade_ms`.

**phrase** splits the text at punctuation and synthesizes each phrase whole. It needs no seam handling, but nothing plays until the first phrase is fully generated and decoded.

## Reference length matters

Every decoder call re-processes the reference prompt (186 tokens, 7.4 s, for the default voice). That is a fixed cost per chunk. On CPU, decoding a 16-token window took 2.5 s with the full prompt and 0.7 s with the last 50 tokens. Streaming defaults to `prompt_tokens=50`. Offline synthesis still uses the whole prompt. Prompts of 25 to 80 tokens stayed within about 1 dB of the decoder's own call-to-call spectral variation. At 10 tokens it was clearly worse. Spectral distance does not measure speaker identity, so blind-listen to `results/prompt*.wav` (from 186 down to 10 prompt tokens) before trusting the shorter prompt.

## Benchmark

~~~sh
python stream_bench.py --cuda --label stream --save-audio stream-clips
~~~

Times run from the call to `stream` (text arrival) to each chunk being ready. A playback simulator counts underruns: a chunk not ready when the previous one finishes is an audible gap. `--prebuffer-ms` adds a player buffer before playback starts. The first timed run of each prompt is also decoded offline from the same tokens, and its log-spectral distance is reported next to the noise floor between two offline decodes. The decoder samples noise on every call, so compare spectra, not waveforms. Each prompt and mode also gets a cancellation test from another thread. `--first-tokens`, `--chunk-tokens`, `--holdback-tokens`, `--context-tokens`, `--fade-ms` and `--prompt-tokens` tune the window mode.

## CPU results (Ryzen 5 3600XT, 6 prompts, 2 timed runs each)

| mode | first audio p50 / p95 | runs with gaps | compute ÷ audio | spectral distance vs offline | cancel |
| --- | --- | --- | --- | --- | --- |
| window | 1.30 s / 1.46 s | 12/12 | 2.01 | 8.0 dB (floor 7.1) | ≤ 9 ms |
| phrase | 2.98 s / 4.89 s | 6/12 | 1.26 | 8.4 dB (floor 7.3) | ≤ 0.30 s |

Window mode reaches first audio 2.3× sooner than phrase mode at p50, and seams cost under 1 dB above the decoder's own variation. On CPU, neither meets the target. Window first audio is roughly 0.4 s prefill + 0.25 s for 12 tokens + 0.65 s for the first decode. Every window run had gaps because the CPU computes 2 s for every second of audio. No chunk was ever produced after a cancel. Window cancels landed during token generation, so their worst case (one decoder call) was not exercised.

**Not yet measured: the RTX 4070.** There, the offline decoder handled 331 tokens (prompt plus speech) in 0.38 s, so a 62-token first window should take well under 100 ms. With the bound token loop, a rough estimate of first audio is 150 to 250 ms, with compute well below real time. That estimate is the claim to test. Listen to `stream-clips/*.window.wav` for seams before relying on the numbers.

## Next

- Run `stream_bench.py --cuda` and tune `--first-tokens` down (try 4 and 6) if p50 is above 300 ms, checking that spectral distance stays near the floor.
- If prefill dominates, cache the reference conditioning part of the language model's KV cache once per voice instead of re-running it for every utterance.
- The application owner can build against `stream` and `to_pcm16` now.
