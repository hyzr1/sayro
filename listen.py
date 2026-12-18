"""Blind A/B listening tests, as the roadmap's review requires.

build: pair clips from a control folder and a candidate folder (same file names,
       for example from bench.py --save-audio), match loudness, randomize order and
       A/B sides, add 8 kHz telephone copies, and write a self-contained page.
score: unblind the downloaded ratings and decide whether the candidate wins.

    python listen.py build --control clips-a --candidate clips-b --prompts benchmarks/realism.jsonl --out listening/t1
    python listen.py score listening/t1 ratings-alex.json ratings-sam.json
"""

import argparse
import html
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import sayro_bench as sb

CRITERIA = ("naturalness", "identity", "pronunciation", "pauses")
TARGET_RMS = 0.05  # about -26 dBFS, leaving headroom for peaks


def key_path(test_dir):
    """The answer key sits beside the test folder, so the folder can go to raters as is."""
    test_dir = Path(test_dir)
    return test_dir.parent / f"{test_dir.name}.key.json"


def match_loudness(audio):
    audio = np.asarray(audio, np.float64)
    rms = np.sqrt(np.mean(audio**2))
    if rms > 0:
        audio = audio * (TARGET_RMS / rms)
    peak = np.max(np.abs(audio)) if audio.size else 0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return audio.astype(np.float32)


def load_clip(path):
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim != 1 or rate != sb.SAMPLE_RATE:
        raise ValueError(f"{path}: expected 24 kHz mono")
    return audio


def build(control, candidate, out, prompts=None, reference=None, telephone=True, seed=None):
    control, candidate, out = Path(control), Path(candidate), Path(out)
    names = sorted(
        p.name for p in control.glob("*.wav")
        if not p.name.endswith(".8k.wav") and (candidate / p.name).exists()
    )
    if not names:
        raise ValueError("No matching .wav names in the two folders")
    texts = {}
    if prompts:
        texts = {p["id"]: p["text"] for p in sb.load_prompts(prompts)}
    rng = random.Random(seed)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    items, key = [], {}
    conditions = ["clean", "phone"] if telephone else ["clean"]
    plan = [(name, condition) for name in names for condition in conditions]
    rng.shuffle(plan)
    for number, (name, condition) in enumerate(plan, 1):
        item = f"i{number:03d}"
        control_is_a = rng.random() < 0.5
        sides = {"A": control if control_is_a else candidate, "B": candidate if control_is_a else control}
        files = {}
        for side, folder in sides.items():
            audio = match_loudness(load_clip(folder / name))
            rate = sb.SAMPLE_RATE
            if condition == "phone":
                audio, rate = match_loudness(sb.telephone(audio)), sb.TELEPHONE_RATE
            files[side] = f"audio/{item}-{side}.wav"
            sf.write(out / files[side], audio, rate)
        stem = name.split(".")[0]
        items.append({"id": item, "condition": condition, "text": texts.get(stem, ""), "files": files})
        key[item] = {"clip": name, "condition": condition, "A": "control" if control_is_a else "candidate",
                     "B": "candidate" if control_is_a else "control"}
    if reference:
        sf.write(out / "reference.wav", match_loudness(load_clip(reference)), sb.SAMPLE_RATE)
    test_id = out.name
    key_path(out).write_text(json.dumps({
        "test": test_id, "control": str(control), "candidate": str(candidate), "items": key,
    }, indent=1))
    (out / "index.html").write_text(page(test_id, items, bool(reference)), encoding="utf-8")
    return items, key


def page(test_id, items, has_reference):
    reference = (
        '<p><b>Reference voice</b> (rate identity against this): <audio controls src="reference.wav"></audio></p>'
        if has_reference else '<p>No reference clip: rate identity as consistency between the two clips.</p>'
    )
    return PAGE.replace("{{TITLE}}", html.escape(test_id)).replace("{{REFERENCE}}", reference).replace(
        "{{ITEMS}}", json.dumps(items).replace("</", "<\\/")
    )


def sign_test(wins, losses):
    """Two-sided binomial sign test p-value, ignoring ties."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def score(test_dir, rating_files, alpha=0.05):
    key = json.loads(key_path(test_dir).read_text())
    items = key["items"]
    raters = []
    for path in rating_files:
        data = json.loads(Path(path).read_text())
        if data.get("test") != key["test"]:
            raise ValueError(f"{path} belongs to test {data.get('test')!r}, not {key['test']!r}")
        raters.append(data)

    scores = {}  # (condition, system, criterion) -> list
    prefs = {}  # condition -> {"control": n, "candidate": n, "tie": n}
    flags = {"control": 0, "candidate": 0}
    by_item = {}  # item -> list of preferred systems
    unanswered = 0
    for rater in raters:
        for item, answer in rater.get("answers", {}).items():
            if item not in items:
                continue
            k = items[item]
            cond = k["condition"]
            for side in ("A", "B"):
                system = k[side]
                for criterion in CRITERIA:
                    value = answer.get(f"{side}_{criterion}")
                    if value:
                        scores.setdefault((cond, system, criterion), []).append(int(value))
                if answer.get(f"{side}_error"):
                    flags[system] += 1
            pref = answer.get("preference")
            if pref not in ("A", "B", "tie"):
                unanswered += 1
                continue
            winner = "tie" if pref == "tie" else k[pref]
            prefs.setdefault(cond, {"control": 0, "candidate": 0, "tie": 0})[winner] += 1
            by_item.setdefault(item, []).append(winner)

    agreed = [len(set(w)) == 1 for w in by_item.values() if len(w) > 1]
    total = {s: sum(p[s] for p in prefs.values()) for s in ("control", "candidate", "tie")}
    p_value = sign_test(total["candidate"], total["control"])
    wins_everywhere = bool(prefs) and all(p["candidate"] > p["control"] for p in prefs.values())
    candidate_wins = wins_everywhere and p_value < alpha and flags["candidate"] <= flags["control"]
    return {
        "raters": [r.get("rater") or "?" for r in raters],
        "means": {
            f"{cond} {system} {criterion}": round(float(np.mean(v)), 2)
            for (cond, system, criterion), v in sorted(scores.items())
        },
        "preferences": prefs,
        "total_preferences": total,
        "sign_test_p": round(p_value, 4),
        "error_flags": flags,
        "rater_agreement": None if not agreed else round(sum(agreed) / len(agreed), 2),
        "unanswered": unanswered,
        "verdict": "candidate" if candidate_wins else "keep control",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--control", required=True)
    b.add_argument("--candidate", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--prompts", help="Prompt file, to show raters the intended text")
    b.add_argument("--reference", help="Reference voice clip shown for identity ratings")
    b.add_argument("--no-telephone", action="store_true")
    b.add_argument("--seed", type=int)
    s = sub.add_parser("score")
    s.add_argument("test_dir")
    s.add_argument("ratings", nargs="+")
    args = parser.parse_args()

    if args.command == "build":
        out = Path(args.out)
        if key_path(out).exists() or (out / "index.html").exists():
            parser.error(f"{out} already holds a test; use a new folder")
        items, _ = build(args.control, args.candidate, out, args.prompts, args.reference,
                         not args.no_telephone, args.seed)
        print(f"{len(items)} pairs in {out / 'index.html'}")
        print(f"Send raters the {out.name} folder. Keep {key_path(out).name} until scoring.")
        return

    result = score(args.test_dir, args.ratings)
    print(f"raters: {', '.join(result['raters'])}")
    for cond, p in sorted(result["preferences"].items()):
        print(f"{cond:6} preferred candidate {p['candidate']}, control {p['control']}, no preference {p['tie']}")
    print(f"sign test p = {result['sign_test_p']} | error flags control {result['error_flags']['control']}, "
          f"candidate {result['error_flags']['candidate']} | rater agreement {result['rater_agreement']}")
    for name, value in result["means"].items():
        print(f"  {name:36} {value}")
    if result["unanswered"]:
        print(f"{result['unanswered']} pairs had no preference recorded")
    print(f"verdict: {result['verdict'].upper()}")
    sys.exit(0)


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening test {{TITLE}}</title>
<style>
  :root { color-scheme: light dark; --line: #8884; }
  body { font: 15px/1.5 system-ui, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; }
  h1 { font-size: 1.4rem; margin-bottom: .2rem; }
  .muted { opacity: .7; }
  .item { border: 1px solid var(--line); border-radius: 8px; padding: 1rem; margin: 1rem 0; }
  .item.done { border-color: #2a7; }
  .head { display: flex; justify-content: space-between; gap: 1rem; }
  .text { font-style: italic; margin: .3rem 0 .8rem; }
  .sides { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  .side h3 { margin: 0 0 .4rem; font-size: 1rem; }
  audio { width: 100%; }
  table { border-collapse: collapse; margin-top: .4rem; }
  td { padding: 2px 4px; }
  td:first-child { padding-right: .6rem; }
  .pref { margin-top: .8rem; display: flex; gap: 1.2rem; flex-wrap: wrap; }
  .bar { position: sticky; top: 0; background: Canvas; padding: .6rem 0; border-bottom: 1px solid var(--line); display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; z-index: 1; }
  button { font: inherit; padding: .35rem .8rem; }
  @media (max-width: 640px) { .sides { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<h1>Blind listening test</h1>
<p class="muted">Test {{TITLE}}. Each pair is the same line from two builds, in random order, loudness-matched. "phone" pairs are 8 kHz telephone audio. Score 1 (bad) to 5 (excellent). Tick the error box for any dropped or changed word, price, date or name. Answers save in this browser as you go.</p>
{{REFERENCE}}
<div class="bar">
  <label>Your name <input id="rater" size="14"></label>
  <span id="progress"></span>
  <button id="download">Download ratings</button>
</div>
<div id="items"></div>
<script>
const ITEMS = {{ITEMS}};
const TEST = document.title.replace("Listening test ", "");
const STORE = "sayro-listening-" + TEST;
const CRITERIA = ["naturalness", "identity", "pronunciation", "pauses"];
const state = JSON.parse(localStorage.getItem(STORE) || '{"rater":"","answers":{}}');
const root = document.getElementById("items");
const rater = document.getElementById("rater");
rater.value = state.rater;
rater.oninput = () => { state.rater = rater.value; save(); };

function radios(name, values, labels) {
  return values.map((v, i) => `<label><input type="radio" name="${name}" value="${v}"> ${labels ? labels[i] : v}</label>`).join(" ");
}

ITEMS.forEach((item, index) => {
  const box = document.createElement("div");
  box.className = "item";
  box.id = item.id;
  const side = s => `
    <div class="side"><h3>${s}</h3><audio controls preload="none" src="${item.files[s]}"></audio>
    <table>${CRITERIA.map(c => `<tr><td>${c}</td><td>${radios(item.id + "-" + s + "_" + c, [1, 2, 3, 4, 5])}</td></tr>`).join("")}</table>
    <label><input type="checkbox" name="${item.id}-${s}_error"> dropped or changed words</label></div>`;
  box.innerHTML = `
    <div class="head"><b>${index + 1} / ${ITEMS.length}</b><span class="muted">${item.condition}</span></div>
    ${item.text ? `<div class="text">"${item.text.replace(/</g, "&lt;")}"</div>` : ""}
    <div class="sides">${side("A")}${side("B")}</div>
    <div class="pref"><b>Overall, which sounds more like a real person on a call?</b>
      ${radios(item.id + "-preference", ["A", "B", "tie"], ["A", "B", "no preference"])}</div>`;
  root.appendChild(box);
  const answer = state.answers[item.id] || {};
  box.querySelectorAll("input").forEach(input => {
    const field = input.name.slice(item.id.length + 1);
    if (input.type === "checkbox") input.checked = !!answer[field];
    else if (String(answer[field]) === input.value) input.checked = true;
    input.onchange = () => {
      const a = state.answers[item.id] = state.answers[item.id] || {};
      a[field] = input.type === "checkbox" ? input.checked : input.value;
      save();
    };
  });
});

function save() {
  localStorage.setItem(STORE, JSON.stringify(state));
  let done = 0;
  ITEMS.forEach(item => {
    const a = state.answers[item.id] || {};
    const complete = a.preference && ["A", "B"].every(s => CRITERIA.every(c => a[s + "_" + c]));
    document.getElementById(item.id).classList.toggle("done", !!complete);
    if (complete) done++;
  });
  document.getElementById("progress").textContent = `${done} of ${ITEMS.length} complete`;
}

document.getElementById("download").onclick = () => {
  const blob = new Blob([JSON.stringify({ test: TEST, rater: state.rater, answers: state.answers }, null, 1)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `ratings-${TEST}-${(state.rater || "anonymous").replace(/\W+/g, "_")}.json`;
  link.click();
};
save();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
