import os, sys, time, json, threading, subprocess, re
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

import numpy as np, soundfile as sf, vosk, requests, onnxruntime as ort
from smooth import Smooth as Engine
from sayro_stream import StreamConfig, to_pcm16
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ort.set_default_logger_severity(3)
vosk.SetLogLevel(-1)
from listening import Listener, delivery
from sayro_engine import DECODERS

DECODERS["soft"] = str(Path("../models/half3").resolve())
cache = Path("soft_cache")
cache.mkdir(exist_ok=True)
common = {
    "intro": "Hey, I'm Sadie, Sayro's AI assistant. Got a second?",
    "ack": "Uh-huh.",
    "stop": "Okay, I'll let you go. Take care.",
}


def build():
    global e, asr
    asr = vosk.Model("vosk-model-small-en-us-0.15")
    e = Engine(decoder="soft", cuda=True, models="../models", voice_cache="voice.npz")
    for k, line in common.items():
        file = cache / (k + ".wav")
        if not file.exists():
            w = np.concatenate(
                list(
                    e.stream(
                        line,
                        66,
                        0.4,
                        0.75,
                        config=StreamConfig(
                            first_tokens=14,
                            chunk_tokens=19,
                            prompt_tokens=80,
                            holdback_tokens=4,
                            context_tokens=24,
                        ),
                    )
                )
            )
            sf.write(file, w * 0.90 / max(1e-8, max(abs(w))), 24000)
        print(k, flush=True)


if __name__ == "__main__" and "--prepare" in sys.argv:
    build()
    sys.exit()
from websockets.sync.server import serve
import secrets
from concurrent.futures import ThreadPoolExecutor

worker = ThreadPoolExecutor(max_workers=1)
lock = threading.Lock()
url = "http://127.0.0.1:18783"
key = secrets.token_hex(18)
http = requests.Session()
http.trust_env = False


def chat(history, ev=None, style="neutral"):
    r = http.post(
        url + "/v1/chat/completions",
        headers={"Authorization": "Bearer " + key},
        json=dict(
            messages=[
                dict(
                    role="system",
                    content=(
                        "The caller sounds rushed. Keep it under ten words. "
                        if style == "brisk"
                        else "Give them space. Be warm and concise. "
                        if style == "gentle"
                        else ""
                    )
                    + """You are Sadie, Sayro's AI assistant in a practice call with a plumber. You offer to answer missed calls and take messages. If they have a receptionist, ask who picks up when both lines are busy. For message details, give name, callback number and reason. Use contractions. Be relaxed, short and specific. Answer the latest question in one conversational sentence under 20 words. No invented prices, bookings, promises, names, or claims of external actions. No lists or stage directions.""",
                )
            ]
            + history[-8:],
            cache_prompt=True,
            stream=True,
            temperature=0.35,
            max_tokens=40,
            stop=["\n"],
        ),
        stream=True,
        timeout=15,
    )
    r.raise_for_status()
    a = ""
    with r:
        for line in r.iter_lines(chunk_size=1):
            if ev and ev.is_set():
                return ""
            if not line.startswith(b"data: "):
                continue
            if line.endswith(b"[DONE]"):
                break
            a += json.loads(line[6:])["choices"][0]["delta"].get("content", "") or ""
            if len(a) > 5 and re.search(r"[!?]$|(?<![0-9])\.$", a.strip()):
                break
    return a.strip() or "Sorry, could you say that again?"


def session(ws):
    hist = []
    cancel = threading.Event()
    rec = vosk.KaldiRecognizer(asr, 16000)
    listener = Listener()

    def respond(turn, txt, ev, style):
        try:
            with lock:
                if ev.is_set():
                    return
                k = (
                    "intro"
                    if not txt
                    else (
                        "stop"
                        if re.search(
                            r"\b(stop|do not call|don't call|not interested|goodbye|bye|remove me|take me off)\b",
                            txt.lower(),
                        )
                        else None
                    )
                )
                history = hist[-8:] + ([dict(role="user", content=txt)] if txt else [])
                answer = common[k] if k else chat(history, ev, style)
                if not k and re.search(
                    r"\b(call (?:you |them |him |her )?back|return (?:the|your) call|i.ll (?:book|schedule|send|call))\b",
                    answer,
                    re.I,
                ):
                    answer = (
                        "I can take a message, but I can't make calls or book anything."
                    )
                if ev.is_set():
                    return
                ws.send(
                    json.dumps(
                        dict(
                            id=turn,
                            reply=answer,
                            mode="cached" if k else "generated / " + style,
                        )
                    )
                )
                chunks = (
                    [memory[k]]
                    if k
                    else e.stream(
                        answer,
                        *delivery(
                            answer,
                            style,
                            bool(re.search("slow down|more slowly", txt, re.I)),
                        ),
                        cancel=ev,
                        config=StreamConfig(
                            first_tokens=14,
                            chunk_tokens=19,
                            prompt_tokens=80,
                            holdback_tokens=4,
                            context_tokens=24,
                        ),
                    )
                )
                for w in chunks:
                    if ev.is_set():
                        return
                    ws.send(
                        turn.to_bytes(4, "little")
                        + to_pcm16(w if k else np.tanh(w * 9.0))
                    )
                if not ev.is_set():
                    hist[:] = history[-7:] + [dict(role="assistant", content=answer)]
                    ws.send(
                        json.dumps(dict(id=turn, done=True, end=k in ("stop", "busy")))
                    )
        except Exception as ex:
            if not ev.is_set():
                ws.send(json.dumps(dict(id=turn, error=str(ex)[:120])))

    try:
        pieces = []
        partial_time = 0
        for msg in ws:
            if isinstance(msg, bytes):
                listener.feed(msg)
                if rec.AcceptWaveform(msg):
                    pieces.append(json.loads(rec.Result())["text"])
                if time.monotonic() - partial_time > 0.11:
                    partial_time = time.monotonic()
                    ws.send(
                        json.dumps(
                            dict(
                                limit=listener.limit,
                                ack=listener.ack,
                                partial=" ".join(
                                    pieces
                                    + [json.loads(rec.PartialResult())["partial"]]
                                ).strip(),
                            )
                        )
                    )
                continue
            m = json.loads(msg)
            if m.get("listen"):
                rec.Reset()
                listener.reset()
                pieces = []
                continue
            if m.get("probe"):
                txt = " ".join(pieces + [json.loads(rec.FinalResult())["text"]]).strip()
                rec.Reset()
                pieces = []
                ws.send(json.dumps(dict(probed=txt, id=m["id"])))
                continue
            cancel.set()
            cancel = threading.Event()
            if m.get("reset"):
                hist.clear()
                listener.floor.clear()
            if m.get("cancel"):
                rec.Reset()
                listener.reset()
                pieces = []
                continue
            txt = m.get("text")
            if txt is None:
                txt = " ".join(pieces + [json.loads(rec.FinalResult())["text"]]).strip()
                rec.Reset()
                pieces = []
                ws.send(json.dumps(dict(id=m["id"], heard=txt)))
                if not txt:
                    ws.send(json.dumps(dict(id=m["id"], empty=True)))
                    continue
            worker.submit(respond, m["id"], txt, cancel, listener.style(txt))
            listener.reset()
    finally:
        cancel.set()


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/ack.wav":
            body = (cache / "ack.wav").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.end_headers()
            self.wfile.write(body)
            return
        body = Path("soft.html").read_bytes()
        if Path("projection.npz").is_file():
            with np.load("projection.npz") as params:
                values = json.dumps([params[k].round(7).tolist() for k in ("a", "b")])
            body = body.replace(
                b"window.projection||[null,null]", values.encode("ascii")
            )
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    os.environ["PATH"] = os.pathsep.join(
        [str(x.resolve()) for x in Path("../gpu/nvidia").glob("*/bin")]
        + [os.environ["PATH"]]
    )
    ll = subprocess.Popen(
        [
            "llcuda/llama-server.exe",
            "-ngl",
            "99",
            "-m",
            "qwen.gguf",
            "-t",
            "5",
            "-c",
            "2048",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            "18783",
            "--api-key",
            key,
        ],
        stdout=subprocess.DEVNULL,
        stderr=open("softlm.log", "w"),
    )
    try:
        build()
        for _ in range(240):
            if ll.poll() is not None:
                raise RuntimeError("See softlm.log")
            try:
                if requests.get(url + "/health", timeout=1).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.25)
        print(chat([dict(role="user", content="Hello")]), flush=True)
        memory = {k: sf.read(cache / (k + ".wav"), dtype="float32")[0] for k in common}
        worker.submit(
            lambda: list(
                e.stream(
                    "How can I help?",
                    66,
                    0.4,
                    0.75,
                    config=StreamConfig(
                        first_tokens=14,
                        chunk_tokens=19,
                        prompt_tokens=80,
                        holdback_tokens=4,
                        context_tokens=24,
                    ),
                )
            )
        ).result()
        home = "http://127.0.0.1:18781"
        with serve(
            session, "127.0.0.1", 18782, compression=None, origins=[home]
        ) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(home, flush=True)
            ThreadingHTTPServer(("127.0.0.1", 18781), Page).serve_forever()
    finally:
        ll.terminate()
