# Conversational realism

Roadmap P3. The plan compares two ways of making Sayro sound like a real person on a call. One is reference conditioning (choosing the reference clip and sampling settings), which works today. The other is a rank-16 LoRA on the T3 speech transformer, trained on authorized dialogue. Both are judged the same way: blind listening by both founders, on clean and 8 kHz phone audio.

## 1. Test lines

[benchmarks/realism.jsonl](benchmarks/realism.jsonl) has 12 conversational lines with fillers, restarts, trailing thoughts and a laugh. It also includes a price, a time and a name to catch dropped or changed words. The 30-prompt set in `prompts.jsonl` is still the latency and correctness benchmark.

## 2. Make clips from two configurations

~~~sh
python bench.py --prompts benchmarks/realism.jsonl --warmup 0 --runs 1 --decoder-runs 0 --label control --save-audio realism/control
python bench.py --prompts benchmarks/realism.jsonl --warmup 0 --runs 1 --decoder-runs 0 --label casual --exaggeration 0.4 --temperature 0.75 --seed 66 --save-audio realism/casual
~~~

Change one thing at a time: reference clip (`--reference`), exaggeration, temperature, decoder (`--decoder full`) or, later, the LoRA build. VOICE_EXPERIMENTS.md asks for exactly this separation.

## 3. Blind listening test

~~~sh
python listen.py build --control realism/control --candidate realism/casual --prompts benchmarks/realism.jsonl --out listening/casual-1
~~~

This writes `listening/casual-1/` (a page plus audio) and `listening/casual-1.key.json` beside it. Give each rater the folder only. The key stays with you. Each pair is the same line from both builds:

- loudness-matched, so the louder clip doesn't win by default
- in random order, with random A/B sides
- given once as clean 24 kHz audio and once as 8 kHz telephone audio

The intended text is shown so raters can tick dropped or changed words, prices, dates and names. Raters score naturalness, identity, pronunciation and pauses from 1 to 5, and pick which clip sounds more like a real person on a call. Answers save in the browser. "Download ratings" writes a JSON file. Pass `--reference voice.wav` to give raters the target voice for identity scores.

Open `index.html` through a web server rather than straight from disk, because some browsers block the audio otherwise:

~~~sh
python -m http.server --directory listening/casual-1
~~~

~~~sh
python listen.py score listening/casual-1 ratings-casual-1-alex.json ratings-casual-1-sam.json
~~~

The verdict is **candidate** only if all three hold:

- it wins more pairs than it loses in both clean and phone audio
- a sign test over all pairs gives p < 0.05
- it has no more error flags than the control

Otherwise the verdict is **keep control**, following the roadmap's rule to keep the control if uncertain. Rater agreement is the share of pairs where both raters picked the same clip. A low number means a disagreement to discuss rather than a result.

## 4. Dialogue dataset (for the LoRA)

Only use recordings where every speaker has agreed to this use. Each manifest line is one utterance: `session_id`, `speaker_id`, `audio`, `text`, `consent_id`, and optionally `start_s` and `end_s`. See `dataset.py` for an example.

~~~sh
python dataset.py check data/manifest.jsonl
python dataset.py split data/manifest.jsonl --holdout 0.15 --out data/splits
~~~

`check` rejects these:

- missing fields, including the consent ID
- unreadable files
- stereo audio
- sample rates below 16 kHz
- bad cut times
- utterances outside 0.5 to 20 s

It also prints hours per speaker. `split` assigns whole sessions to train or held-out, so held-out scores are never on calls the model trained on. The tool only checks that each line names a consent record. It cannot check that consent itself.

## 5. LoRA training

[train_lora.py](train_lora.py) trains a rank-16 LoRA on the T3 speech transformer, with S3Gen and the voice encoder frozen. Use a separate environment from the ONNX demo, because chatterbox-tts pins its own package versions. On a CUDA machine, install the matching PyTorch build first.

~~~sh
python -m venv .venv-train
.venv-train/Scripts/python -m pip install -r requirements-train.txt
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('ResembleAI/chatterbox'))"   # prints CKPT
python train_lora.py prepare data/splits/train.jsonl data/splits/heldout.jsonl --ckpt CKPT --out data/prepared
python train_lora.py train data/prepared --ckpt CKPT --out runs/lora1 --steps 2000
python train_lora.py merge runs/lora1/best --ckpt CKPT --out runs/lora1/merged
~~~

- **prepare** turns each utterance into text tokens and S3 speech tokens once. Each speaker is conditioned on one fixed reference (their longest training clip, or `--reference`), as at inference.
- **train** updates 11.3M of 544M parameters (attention and MLP projections). It uses AdamW at 1e-4 with warmup and cosine decay, accumulates 8 utterances per step and uses bf16 on CUDA. It scores held-out sessions every 100 steps and keeps the best adapter. `runs/lora1/log.jsonl` records every step.
- **merge** folds the adapter into a full `t3_cfg.safetensors` that loads in `ChatterboxTTS.from_local`. Copy the other four checkpoint files beside it.

The library's own `T3.loss` scores each speech position against its own input token, and passes logits in the wrong layout for `cross_entropy`. This script uses a shifted next-token loss on speech tokens instead.

**Checked on CPU, without real data.** A 12-clip practice set made from Sayro's own default-voice output ran through every step: `dataset.py split`, `prepare`, 6 training steps (about 12 s each on a Ryzen 5 3600XT), `merge`, then loading the merged model and synthesizing a line. Held-out loss went from 3.46 to 3.17. A pretrained model that predicts the next token correctly should start around there; chance would be about 9.0. This shows the code works. It says nothing about realism, because the data was the model's own speech.

**Still needed:**

- authorized conversational recordings, a few hours from the target speaking style, prepared with `dataset.py`
- a CUDA GPU. At about 12 s per utterance-step on CPU, real training is impractical without one.

## 6. ONNX export of a fine-tuned model

[export_lm.py](export_lm.py) turns a merged `t3_cfg.safetensors` into a `language_model_q4.onnx` that Sayro's engine runs unchanged. It needs only `numpy`, `onnx`, `onnxruntime` and `safetensors`, so it runs in the main environment.

A LoRA changes only the weights of the attention and MLP projections. So the script keeps the pinned graph and rewrites its 151 4-bit matrices from the checkpoint: fused q/k/v, o, gate, up and down in each of 30 layers, plus the output head. It also copies the norm weights. It quantizes the same way as ONNX Runtime's builder: symmetric, blocks of 32, scale = signed peak / -8. Every input, output and cache layout stays the same.

~~~sh
python export_lm.py CKPT/t3_cfg.safetensors --verify
mkdir models-lora1
copy models\* models-lora1\        # then overwrite the language model:
python export_lm.py runs/lora1/merged/t3_cfg.safetensors --out models-lora1/language_model_q4.onnx
python bench.py --models models-lora1 --label lora1
~~~

`say.py`, `bench.py` and `stream_bench.py` take `--models`. `bench.py` records the language model's SHA-256 in each run's metadata.

**Checked:**

- `--verify` on the original checkpoint matches the pinned file. All 151 scale tensors and 61 norm weights are identical. Of 512 million 4-bit values, 4,798 (0.001%) differ by one step. Each sits exactly halfway between two steps, where the original builder's floating-point order rounded the other way. The check fails on anything else.
- The practice model from section 5 exported, loaded in ONNX Runtime with the pinned inputs, and ran through Sayro's engine with no benchmark errors or warnings.
- Logits on one prompt, compared on identical inputs:

| Comparison | Top-1 agreement | Logit correlation |
|---|---|---|
| Original PyTorch vs pinned ONNX (normal 4-bit loss) | 70% | 0.9971 |
| Merged PyTorch vs exported ONNX | 59% | 0.9966 |
| Merged PyTorch vs pinned ONNX (fine-tune lost) | 62% | 0.9954 |

  The LoRA's change to the logits carries into ONNX with correlation 0.78. The rest is 4-bit rounding. The practice LoRA is tiny (6 steps), so its change is about the same size as the quantization error; a real run should stand out more. If 4-bit rounding washes out a real fine-tune, the fp16 export path is the fallback, and it is not built.

- The original checkpoint, exported and run through Sayro's engine: the most likely next token always matches the pinned model's, and the sampling distributions differ by about 1% per step (total variation). That changes sampled tokens, so the same seed gives a different take within a few tokens. Use the export of the original checkpoint, not the pinned file, as the control for a fine-tune, so both sides carry the same rounding.

Then compare the fine-tuned model against the best reference-conditioning setting, with `bench.py` and `compare.py` first (no new failures), and then a blind listening test.