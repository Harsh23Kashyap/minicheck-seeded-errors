"""MiniCheck-Flan-T5-Large scoring, reimplemented from minicheck/inference.py (Apache-2.0, commit b58b9fa).

Same mechanism as upstream: NLTK sentence split keeping newlines, greedy chunks of at most 500
whitespace words, input "predict: " + chunk + EOS + claim truncated to 2,048 tokens, one decoder
step from token 0, softmax over logits of token ids 3 and 209, maximum over chunks. Id 3 is the first
piece of the label string "0" (tokenized [3, 632]) and id 209 is the label string "1"; they are not
the words "no" and "yes" (ids 150 and 4273).
Difference: batches mix chunks from different claims (upstream batches chunks of one claim), 4 chunks per pass.
Weights: model.safetensors if present; otherwise the released pickle is read with torch.load(weights_only=True)
after its sha256 is checked, so no extra copy of the 3.13 GB checkpoint is written to disk.
"""
import hashlib
import os

import torch
from nltk.tokenize import sent_tokenize

CHUNK_WORDS = 500
MAX_LEN = 2048
NO_ID, YES_ID = 3, 209
PICKLE_SHA256 = "41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def load_model(model_dir, dtype):
    from transformers import AutoConfig, AutoModelForSeq2SeqLM
    if os.path.exists(os.path.join(model_dir, "model.safetensors")):
        return AutoModelForSeq2SeqLM.from_pretrained(model_dir, torch_dtype=dtype, use_safetensors=True), "safetensors"
    src = os.path.join(model_dir, "pickle-src/pytorch_model.bin")
    got = _sha256(src)
    if got != PICKLE_SHA256:
        raise RuntimeError(f"checkpoint sha256 {got} != {PICKLE_SHA256}")
    state = torch.load(src, weights_only=True, map_location="cpu")
    model = AutoModelForSeq2SeqLM.from_config(AutoConfig.from_pretrained(model_dir))
    missing, unexpected = model.load_state_dict(state, strict=False)
    tied = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    if set(missing) - tied or unexpected:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    return model.to(dtype), "pickle-weights-only"


def split_sentences(text):
    out = []
    for block in text.split("\n"):
        out.extend(sent_tokenize(block))
        out.append("\n")
    return out[:-1]


def chunk_document(doc, n=CHUNK_WORDS):
    sents = split_sentences(doc) or [""]
    chunks, cur, count = [], [], 0
    for s in sents:
        w = len(s.split())
        if count + w > n:
            chunks.append(" ".join(cur))
            cur, count = [s], w
        else:
            cur.append(s)
            count += w
    if cur:
        chunks.append(" ".join(cur))
    chunks = [c.replace(" \n ", "\n").strip() for c in chunks]
    return [c for c in chunks if c != ""]


class Scorer:
    def __init__(self, model_dir, device=None, batch_size=None, dtype=torch.float32):
        from transformers import AutoTokenizer
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model, self.weights_source = load_model(model_dir, dtype)
        self.model.to(self.device).eval()
        # 4 chunks per forward pass keeps peak unified memory near 8 GB; 8 reached 22 GB on MPS (9 Dec, dev attempt 1).
        self.batch_size = batch_size or int(os.environ.get("MINICHECK_BATCH", "4"))
        assert self.tok("0").input_ids[0] == NO_ID and self.tok("1").input_ids[0] == YES_ID

    @torch.no_grad()
    def _probs(self, texts):
        enc = self.tok(["predict: " + t for t in texts], max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        dec = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long, device=self.device)
        logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], decoder_input_ids=dec).logits[:, 0, :]
        pair = logits[:, [NO_ID, YES_ID]].float().cpu()
        return torch.softmax(pair, dim=-1)[:, 1].tolist()

    def score(self, pairs):
        """pairs: list of (doc, claim). Returns (max support probability, per-chunk probabilities) per pair."""
        flat, owner = [], []
        for i, (doc, claim) in enumerate(pairs):
            for c in chunk_document(doc):
                flat.append(c + self.tok.eos_token + claim)
                owner.append(i)
        order = sorted(range(len(flat)), key=lambda j: len(flat[j]))
        probs = [0.0] * len(flat)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            for j, p in zip(idx, self._probs([flat[j] for j in idx])):
                probs[j] = p
        if self.device == "mps":
            torch.mps.empty_cache()
        per = [[] for _ in pairs]
        for j, i in enumerate(owner):
            per[i].append(probs[j])
        return [(max(p), p) for p in per]


def default_model_dir():
    cache = os.environ.get("PRT_CACHE", "../../cache")
    return os.path.join(cache, "models/lytang-MiniCheck-Flan-T5-Large-96eafd0")
