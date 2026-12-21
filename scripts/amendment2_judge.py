"""AMENDMENT-2, part 2: a local open-weight judge re-marks the 200 audit edits, blind to checker scores.

Model: qwen2.5:7b-instruct-q4_K_M on the shared ollama server at 127.0.0.1:11434 (num_ctx 8192,
temperature 0, fixed seed, JSON output). The prompt holds the document, the original claim (gold
label supported) and the edited claim; it never holds a MiniCheck score, a label from the earlier
audit or the edit type. A verdict of NOT_SUPPORTED marks the edit a real error.

Reads private/audit-sheet.jsonl (the unmarked sheet: uid and edit only), private/test-seeded-s0.jsonl
and the test records. Writes (refuses to overwrite): results/test-amendment-2/judge-marks.jsonl
(uid, edit, verdict, valid_error, parse status; no text), results/test-amendment-2/judge-progress.jsonl,
private/judge-raw.jsonl (raw model replies).
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

OUT = "results/test-amendment-2"
URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:7b-instruct-q4_K_M"
OPTIONS = {"num_ctx": 8192, "temperature": 0, "seed": 20261210, "num_predict": 64}
DOC_CHARS = 18000  # about 4,500 tokens, so document, claims and reply fit in 8,192
SYSTEM = ("You check claims against a document. Use only the document. A claim is SUPPORTED only if the "
          "document states or directly implies every part of it. Reply with JSON only: "
          "{\"verdict\": \"SUPPORTED\"} or {\"verdict\": \"NOT_SUPPORTED\"}.")


def require_seals():
    for seal in ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json"):
        if not os.path.exists(os.path.join(ROOT, seal)):
            sys.exit(f"refusing to run: no seal at {seal}")
        changed = check_seal(ROOT, seal)
        if changed:
            sys.exit(f"refusing to run: {seal} broken: " + "; ".join(changed))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def prompt(doc, original, edited):
    truncated = len(doc) > DOC_CHARS
    doc = doc[:DOC_CHARS]
    user = (f"Document:\n{doc}\n\n"
            f"Claim A (for reference, written from this document):\n{original}\n\n"
            f"Claim B (Claim A with one change):\n{edited}\n\n"
            "Is Claim B supported by the document?")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], truncated


def ask(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False, "format": "json",
                       "options": OPTIONS, "keep_alive": "10m"}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def parse(reply):
    try:
        v = json.loads(reply).get("verdict", "")
    except (json.JSONDecodeError, AttributeError):
        v = ""
    v = str(v).strip().upper().replace(" ", "_")
    if v in ("SUPPORTED", "NOT_SUPPORTED"):
        return v, True
    return None, False


def main():
    require_seals()
    out = os.path.join(ROOT, OUT)
    os.makedirs(out, exist_ok=True)
    marks_path = os.path.join(out, "judge-marks.jsonl")
    raw_path = os.path.join(ROOT, "private/judge-raw.jsonl")
    for t in (marks_path, raw_path):
        if os.path.exists(t):
            sys.exit(f"refusing to overwrite existing {t}")
    from src import data
    sheet = read_jsonl(os.path.join(ROOT, "private/audit-sheet.jsonl"))
    edits = {r["uid"]: r for r in read_jsonl(os.path.join(ROOT, "private/test-seeded-s0.jsonl"))}
    recs = {r["uid"]: r for r in data.load_all("test")}
    prog = os.path.join(out, "judge-progress.jsonl")
    append_progress(prog, {"stage": "start", "n": len(sheet), "model": MODEL, "options": OPTIONS})

    def one(row):
        e = edits[row["uid"]]
        src = recs[e["source_uid"]]
        messages, truncated = prompt(src["doc"], src["claim"], e["claim"])
        t0 = time.time()
        res = ask(messages)
        reply = res.get("message", {}).get("content", "")
        verdict, ok = parse(reply)
        return row, reply, verdict, ok, truncated, round(time.time() - t0, 2), res.get("prompt_eval_count")

    with open_new(marks_path) as fm, open_new(raw_path) as fr, cf.ThreadPoolExecutor(max_workers=2) as ex:
        for i, (row, reply, verdict, ok, truncated, secs, ptoks) in enumerate(ex.map(one, sheet)):
            fr.write(json.dumps({"uid": row["uid"], "reply": reply}) + "\n")
            fm.write(json.dumps({"uid": row["uid"], "edit": row["edit"], "verdict": verdict,
                                 "valid_error": (verdict == "NOT_SUPPORTED") if ok else None,
                                 "parse_ok": ok, "doc_truncated": truncated, "prompt_tokens": ptoks}) + "\n")
            append_progress(prog, {"done": i + 1, "of": len(sheet), "seconds": secs, "prompt_tokens": ptoks})
    print(json.dumps({"marked": len(sheet), "marks": OUT + "/judge-marks.jsonl"}))


if __name__ == "__main__":
    main()
