# Recording guide

The goal is two people having a real conversation, each recorded on their own track.

## How much

- **Pilot:** 30 minutes with two people. Check it before recording more.
- **First useful set:** 3 to 5 hours of speech, with at least an hour from the person whose style you want most.
- A few good, warm talkers beat many flat ones.

## Setup

- **Separate rooms, on a call, both wearing headphones.** This keeps each voice on its own track. Two people in one room bleed into each other's microphones, and those clips are unusable.
- **Each person records their own microphone locally.** Don't use the call's own recording: it is compressed and mixes both voices.
- **Microphone:** any decent USB microphone, 15 to 20 cm away and slightly to the side of the mouth. Not a laptop microphone or Bluetooth earbuds.
- **Room:** small and soft, with carpet, curtains or a full wardrobe. Turn off fans, air conditioning and notifications.
- **Format:** WAV, mono, 48 kHz (44.1 or 24 is fine), 16 or 24-bit. Never MP3.
- **Turn off** noise suppression, echo cancellation, auto gain and "voice enhancement" in the recording app and in Windows. They damage the detail the model learns from.
- **Level:** normal talking peaks around -12 dB. Laugh loudly once as a test. It must not hit 0 dB.

## Recording a session

1. Both people sign [CONSENT.md](CONSENT.md) first.
2. Start both recordings, then clap once together so the tracks can be lined up.
3. Record 10 seconds of silence.
4. Say the consent ID and session number out loud.
5. Pick scenarios from [SCENARIOS.md](SCENARIOS.md), about 3 minutes each. Swap roles halfway.
6. Take a break every 20 minutes. Tired voices go flat.

## What makes it sound human

- **Talk, don't read.** Reading aloud is exactly the robotic sound we want to get rid of. Scenarios give you a situation, not lines.
- Leave in the "um"s, pauses, restarts, laughs and "mm-hmm"s.
- React to each other for real. Interrupt occasionally, but not constantly: overlapping speech is hard to use.
- If something goes badly wrong, pause for three seconds and say it again. Don't stop recording.

**Never say real private details.** Invent names, phone numbers, addresses, card numbers and medical details.

## Naming files

`S001_C-0001.wav` is session 1, speaker with consent ID C-0001. Their partner's track is `S001_C-0002.wav`. Keep signed forms separate from the audio, and keep both out of Git.

## After recording

Each utterance becomes one line in a manifest with `session_id`, `speaker_id`, `audio`, `start_s`, `end_s`, `text` and `consent_id`. Transcripts should keep the "um"s, use normal punctuation, and mark laughs as `[laughter]`. Then:

~~~sh
python dataset.py check data/manifest.jsonl
python dataset.py split data/manifest.jsonl --holdout 0.15 --out data/splits
~~~

Training steps are in [REALISM.md](../REALISM.md).
