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

## 5. LoRA training (not built yet)

Training needs three things that aren't here:

- authorized dialogue (typically a few hours from the target speaker style)
- the original PyTorch Chatterbox checkpoint
- a CUDA GPU

The roadmap's recipe:

1. Train a rank-16 LoRA on T3 with S3Gen frozen.
2. Merge the LoRA into the weights.
3. Export to ONNX and requantize to INT4 like `language_model_q4`.
4. Score with steps 2 and 3 against the best reference-conditioning setting.

The merged model must pass `bench.py` and `compare.py` with no new failures before it is worth a listening test.
