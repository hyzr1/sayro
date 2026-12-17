# Voice experiment notes

The founder preferred the approximately 30-second casual sample generated with a quiet reference, exaggeration 0.4, temperature 0.75, top-k 32 and seeds 66 through 71. It uses short, separately generated phrases. The first phrase used the original full-precision ten-step decoder. The rest used the three-step mixed INT4 decoder. This is a subjective preference from one sample, not proof of better general quality.

A later sample introduced casual restarts, fillers and more time between phrases. Its wording was preferred, but the listener heard robotic, slowed-down artifacts. A ten-step FP32 decoder version was generated for comparison. The outcome has not been confirmed. The transformer remains quantized in both cases. Preserve these as separate test dimensions.

The reference used for the preferred sample is not in this repository. It was taken from approximately 2:05 in the supplied video. Later waveform matching showed that it matched a different speaker track from the female reference near 1:30. Do not assume these tracks are the same speaker or voice. The earlier claim that the quiet reference was definitely Dessa was unverified.

The reference is conditioning, not fine-tuning. It can affect delivery and identity. Use reference recordings only with appropriate rights and permission.

## Controlled next test

1. Use a short, clean, authorized 24 kHz mono reference and the same short prompts and seeds for each setting.
2. Compare the full decoder with the three-step decoder. To isolate decoder differences, cache and reuse the same generated speech tokens and decoder inputs. Current CLI calls regenerate tokens, so they do not guarantee the same sequence.
3. Separately vary reference, text, exaggeration and sampling. Include a curious question, a pause, names and prices. Listen for truncated words, robotic timing and voice changes.
4. Blind-score naturalness, voice consistency and intelligibility on multiple prompts. Keep the earlier baseline until a candidate wins consistently.
5. For deployment, test streaming seams, cancellation and telephone-bandwidth audio. Pauses inserted between complete generated clips are an offline editing technique and do not establish live latency.

A brief pitch drop was observed in one take. The corrected clip spliced a different take at the ending. A low automatic pitch estimate can also be caused by octave errors or vocal fry, so treat the cause as unresolved.
