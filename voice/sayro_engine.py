"""Chatterbox ONNX inference shared by say.py and bench.py.

The bound loop passes cache OrtValues directly between runs.
The reference loop uses NumPy. Check token equivalence on each runtime.
"""

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from sayro_stream import SAMPLES_PER_TOKEN, StreamConfig, crossfade, split_phrases

SAMPLE_RATE = 24000
START_TOKEN = 6561
STOP_TOKEN = 6562
MAX_TOKENS = 500
DECODERS = {"three": "three", "full": "conditional_decoder"}
GENERATORS = ("bound", "reference")
TOP_K = 32
REPETITION_PENALTY = 1.2


class TokenLimitError(RuntimeError):
    """Generation hit MAX_TOKENS without producing the stop token."""


@dataclass
class Synthesis:
    audio: np.ndarray
    tokens: list
    generation_s: float
    decoder_s: float

    @property
    def total_s(self):
        return self.generation_s + self.decoder_s

    @property
    def audio_s(self):
        return len(self.audio) / SAMPLE_RATE


def _enable_cuda_dlls():
    if os.name == "nt":
        bins = [
            str(p.resolve())
            for root in sys.path
            for p in Path(root).glob("nvidia/*/bin")
            if p.is_dir()
        ]
        os.environ["PATH"] = os.pathsep.join(bins + [os.environ["PATH"]])
    ort.preload_dlls(directory="")


class Engine:
    def __init__(
        self,
        decoder="three",
        cuda=False,
        models="models",
        threads=4,
        generator="bound",
        voice_cache=None,
    ):
        if decoder not in DECODERS:
            raise ValueError(f"Unknown decoder {decoder!r}")
        if generator not in GENERATORS:
            raise ValueError(f"Unknown generator {generator!r}")
        if cuda:
            _enable_cuda_dlls()
        self.decoder = decoder
        self.generator = generator
        self.device = "cuda" if cuda else "cpu"
        self.providers = ["CPUExecutionProvider"]
        if cuda:
            self.providers.insert(0, "CUDAExecutionProvider")
        self.threads = threads
        self.models = Path(models)
        ort.set_seed(42)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads

        def load(name):
            session = ort.InferenceSession(
                str(self.models / (name + ".onnx")), options, providers=self.providers
            )
            if self.providers[0] not in session.get_providers():
                raise RuntimeError("Requested execution provider unavailable")
            session.disable_fallback()
            return session

        self.enc = None if voice_cache else load("speech_encoder")
        self.emb, self.lm, self.dec = map(
            load,
            ["embed_tokens", "language_model_q4", DECODERS[decoder]],
        )
        self.tok = Tokenizer.from_file(str(self.models / "tokenizer.json"))
        self.cond = None
        if voice_cache:
            with np.load(voice_cache, allow_pickle=False) as data:
                self.cond = tuple(
                    data[k] for k in ("conditioning", "prompt", "embedding", "features")
                )
        self.past_names = [i.name for i in self.lm.get_inputs() if "past" in i.name]
        outputs = [o.name for o in self.lm.get_outputs()]
        self.logits_name, self.present_names = outputs[0], outputs[1:]
        self.present_to_past = {
            name: name.replace("present.", "past_key_values.")
            for name in self.present_names
        }
        if sorted(self.present_to_past.values()) != sorted(self.past_names):
            raise RuntimeError("Language model cache outputs do not match its inputs")
        self.embed_name = self.emb.get_outputs()[0].name

    def condition(self, audio):
        """Encode a 24 kHz mono reference. Required before generate or decode."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Expected mono reference audio")
        if self.enc is None:
            raise RuntimeError("Fixed voice mode has no encoder")
        self.cond = self.enc.run(None, {"audio_values": audio[None]})

    def _require_condition(self):
        if self.cond is None:
            raise RuntimeError("Call condition() with a reference first")
        return self.cond

    def generate(self, text, seed=41, exaggeration=0.48, temperature=0.77):
        """Return speech tokens for text, excluding the start token."""
        return list(self.iter_tokens(text, seed, exaggeration, temperature))

    def iter_tokens(self, text, seed=41, exaggeration=0.48, temperature=0.77):
        """Yield speech tokens one at a time as they are sampled."""
        if self.generator == "reference":
            return self._iter_reference(text, seed, exaggeration, temperature)
        return self._iter_bound(text, seed, exaggeration, temperature)

    def _iter_bound(self, text, seed, exaggeration, temperature):
        c, p, v, f = self._require_condition()
        t = self.tok.encode(text)
        ids = np.array([t.ids], np.int64)
        pos = np.where(
            ids >= START_TOKEN, 0, np.arange(ids.size, dtype=np.int64)[None] - 1
        )
        ex = np.array([exaggeration], "f")
        empty = np.zeros((1, 16, 0, 64), "f")
        cache = {
            name: ort.OrtValue.ortvalue_from_numpy(empty, self.device, 0)
            for name in self.past_names
        }

        rng = np.random.default_rng(seed)
        seq = [START_TOKEN]
        seen = None
        n = 0
        for j in range(MAX_TOKENS):
            x = self.emb.run(
                None, dict(input_ids=ids, position_ids=pos, exaggeration=ex)
            )[0]
            if not j:
                x = np.concatenate([c, x], 1)
            n += x.shape[1]
            feeds = dict(cache)
            feeds["inputs_embeds"] = ort.OrtValue.ortvalue_from_numpy(x)
            mask = np.ones((1, n), np.int64)
            feeds["attention_mask"] = ort.OrtValue.ortvalue_from_numpy(mask)
            out = self.lm.run_with_ort_values(
                [self.logits_name] + self.present_names, feeds
            )
            z = out[0].numpy()[0, -1].copy()
            cache = {
                self.present_to_past[k]: val
                for k, val in zip(self.present_names, out[1:])
            }

            # Same sampling as the reference loop, without sorting the whole vocabulary.
            if seen is None:
                seen = np.zeros(z.size, bool)
                seen[seq] = True
            zs = z[seen]
            z[seen] = np.where(zs < 0, zs * REPETITION_PENALTY, zs / REPETITION_PENALTY)
            top = np.argpartition(z, -TOP_K)[-TOP_K:]
            top = top[np.argsort(z[top])]
            probs = np.exp((z[top] - z.max()) / temperature)
            a = int(rng.choice(top, p=probs / probs.sum()))
            if a == STOP_TOKEN:
                break
            seq.append(a)
            seen[a] = True
            yield a
            ids = np.array([[a]], np.int64)
            pos = np.array([[j + 1]], np.int64)
        else:
            raise TokenLimitError(
                "Token limit reached. Split the prompt into shorter phrases."
            )

    def _iter_reference(self, text, seed, exaggeration, temperature):
        c, p, v, f = self._require_condition()
        t = self.tok.encode(text)
        ids = np.array([t.ids], np.int64)
        pos = np.where(
            ids >= START_TOKEN, 0, np.arange(ids.size, dtype=np.int64)[None] - 1
        )
        cache = {
            i.name: np.zeros((1, 16, 0, 64), "f")
            for i in self.lm.get_inputs()
            if "past" in i.name
        }
        seq = [START_TOKEN]
        n = 0
        for j in range(MAX_TOKENS):
            x = self.emb.run(
                None,
                dict(
                    input_ids=ids,
                    position_ids=pos,
                    exaggeration=np.array([exaggeration], "f"),
                ),
            )[0]
            if not j:
                x = np.concatenate([c, x], 1)
            n += x.shape[1]
            y, *kv = self.lm.run(
                None,
                dict(
                    inputs_embeds=x, attention_mask=np.ones((1, n), np.int64), **cache
                ),
            )
            cache = dict(zip(cache, kv))
            z = y[0, -1]
            z[seq] = np.where(z[seq] < 0, z[seq] * 1.2, z[seq] / 1.2)
            if j == 0:
                rng = np.random.default_rng(seed)
            top = z.argsort()[-32:]
            probs = np.exp((z[top] - z.max()) / temperature)
            a = int(rng.choice(top, p=probs / probs.sum()))
            if a == STOP_TOKEN:
                break
            seq.append(a)
            yield a
            ids = np.array([[a]], np.int64)
            pos = np.array([[j + 1]], np.int64)
        else:
            raise TokenLimitError(
                "Token limit reached. Split the prompt into shorter phrases."
            )

    def decode(self, tokens, prompt_tokens=None):
        """Return float32 24 kHz audio for speech tokens.

        prompt_tokens keeps only the last N tokens of the reference prompt (and the
        matching speaker frames). Decoder cost grows with prompt length, so short
        streaming windows use a shorter prompt. None keeps the whole reference.
        """
        c, p, v, f = self._require_condition()
        if prompt_tokens is not None:
            if prompt_tokens < 1:
                raise ValueError("prompt_tokens must be at least 1")
            if prompt_tokens < p.shape[1]:
                frames = round(prompt_tokens * f.shape[1] / p.shape[1])
                p, f = p[:, -prompt_tokens:], f[:, -frames:]
        return self.dec.run(
            None,
            dict(
                speech_tokens=np.concatenate([p, np.array([tokens], np.int64)], 1),
                speaker_embeddings=v,
                speaker_features=f,
            ),
        )[0].flatten()

    def synthesize(self, text, seed=41, exaggeration=0.48, temperature=0.77):
        """Generate and decode one utterance, timing each stage separately."""
        start = time.perf_counter()
        tokens = self.generate(text, seed, exaggeration, temperature)
        mid = time.perf_counter()
        audio = self.decode(tokens)
        end = time.perf_counter()
        return Synthesis(audio, tokens, mid - start, end - mid)

    def stream(
        self,
        text,
        seed=41,
        exaggeration=0.48,
        temperature=0.77,
        cancel=None,
        config=None,
        tokens_out=None,
    ):
        """Yield float32 24 kHz mono chunks as soon as each is playable.

        cancel is a threading.Event. When it is set, the stream stops at the next
        token or chunk boundary without yielding more audio. Closing the generator
        also stops it. tokens_out, if a list, receives the generated tokens.
        """
        config = config or StreamConfig()
        if config.mode == "phrase":
            gen = self._stream_phrases(
                text, seed, exaggeration, temperature, cancel, config, tokens_out
            )
        elif config.mode == "window":
            gen = self._stream_windows(
                text, seed, exaggeration, temperature, cancel, config, tokens_out
            )
        else:
            raise ValueError(f"Unknown stream mode {config.mode!r}")
        return gen

    def _stream_windows(
        self, text, seed, exaggeration, temperature, cancel, cfg, tokens_out
    ):
        stopped = cancel.is_set if cancel is not None else (lambda: False)
        fade = int(SAMPLE_RATE * cfg.fade_ms / 1000)
        tokens = tokens_out if tokens_out is not None else []
        emitted = 0  # tokens whose audio has been yielded
        tail = None  # previous window's audio just past the emitted boundary
        size = cfg.first_tokens
        source = self.iter_tokens(text, seed, exaggeration, temperature)
        try:
            for token in source:
                if stopped():
                    return
                tokens.append(token)
                if len(tokens) >= emitted + size + cfg.holdback_tokens:
                    chunk, tail = self._decode_window(
                        tokens, emitted, emitted + size, tail, fade, cfg
                    )
                    emitted += size
                    size = cfg.chunk_tokens
                    if stopped():
                        return
                    yield chunk
            if len(tokens) > emitted and not stopped():
                chunk, _ = self._decode_window(
                    tokens, emitted, len(tokens), tail, fade, cfg
                )
                yield chunk
        finally:
            source.close()

    def _decode_window(self, tokens, start, stop, tail, fade, cfg):
        """Decode tokens[start-context:] and return audio for [start, stop) plus the next tail."""
        lo = max(0, start - cfg.context_tokens)
        audio = self.decode(tokens[lo:], cfg.prompt_tokens)
        a, b = (start - lo) * SAMPLES_PER_TOKEN, (stop - lo) * SAMPLES_PER_TOKEN
        chunk = crossfade(tail, audio[a:b].copy())
        return chunk, audio[b : b + fade]

    def _stream_phrases(
        self, text, seed, exaggeration, temperature, cancel, cfg, tokens_out
    ):
        stopped = cancel.is_set if cancel is not None else (lambda: False)
        for phrase in split_phrases(text):
            tokens = []
            source = self.iter_tokens(phrase, seed, exaggeration, temperature)
            try:
                for token in source:
                    if stopped():
                        return
                    tokens.append(token)
            finally:
                source.close()
            if tokens_out is not None:
                tokens_out.extend(tokens)
            if stopped():
                return
            if tokens:
                yield self.decode(tokens, cfg.prompt_tokens)
