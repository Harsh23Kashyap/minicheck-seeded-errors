"""Deterministic error seeding: number change, date shift, same-document entity swap, negation.

Every edit is a pure function of (claim, doc, seed). An edit is skipped (returns None) when no
eligible span exists or when the replacement text already appears in the document, so the seeded
claim is unsupported unless the document supports it some other way (checked by the hand audit).
"""
import hashlib
import random
import re

EDIT_TYPES = ("number", "date", "entity", "negation")

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
YEAR = re.compile(r"(?<![\d.,])(1[89]\d\d|20\d\d)(?!\d|[.,]\d)")
NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w,]|\.\d)")
NUMBER_WORDS = {"two": "three", "three": "four", "four": "five", "five": "six", "six": "eight",
                "seven": "nine", "eight": "ten", "nine": "eleven", "ten": "twelve"}
AUX = re.compile(r"\b(is|are|was|were|has|have|had|will|would|can|could|should|does|do|did|may|might|must)\b", re.I)
NEGATED = re.compile(r"\b(not|never|no)\b|n't\b", re.I)
ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT", "WORK_OF_ART", "PRODUCT"}


def _rng(seed, claim, kind):
    h = hashlib.sha256(f"{seed}|{kind}|{claim}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _absent(text, doc):
    return re.search(rf"(?<!\w){re.escape(text)}(?!\w)", doc, re.I) is None


def _replace(claim, start, end, new):
    return claim[:start] + new + claim[end:]


def edit_number(claim, doc, seed=0):
    rng = _rng(seed, claim, "number")
    years = {m.span() for m in YEAR.finditer(claim)}
    spans = [m for m in NUMBER.finditer(claim) if (m.start(1), m.end(1)) not in years]
    rng.shuffle(spans)
    for m in spans:
        raw = m.group(1)
        n = int(raw.replace(",", ""))
        for new_n in (n + max(1, round(0.25 * n)), n + 2, max(0, n - 1) if n > 1 else n + 3):
            new = f"{new_n:,}" if "," in raw else str(new_n)
            if new_n != n and _absent(new, doc):
                return _replace(claim, m.start(1), m.end(1), new), {"from": raw, "to": new}
    words = [m for m in re.finditer(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", claim, re.I)]
    rng.shuffle(words)
    for m in words:
        new = NUMBER_WORDS[m.group(1).lower()]
        new = new.capitalize() if m.group(1)[0].isupper() else new
        if _absent(new, doc):
            return _replace(claim, m.start(1), m.end(1), new), {"from": m.group(1), "to": new}
    return None


def edit_date(claim, doc, seed=0):
    rng = _rng(seed, claim, "date")
    cands = []
    for m in YEAR.finditer(claim):
        cands.append(("year", m))
    for m in re.finditer(r"\b(" + "|".join(MONTHS + DAYS) + r")\b", claim):
        cands.append(("name", m))
    rng.shuffle(cands)
    for kind, m in cands:
        raw = m.group(1)
        if kind == "year":
            options = [str(int(raw) + d) for d in (3, -3, 5, -5, 7)]
        else:
            seq = MONTHS if raw in MONTHS else DAYS
            options = [seq[(seq.index(raw) + k) % len(seq)] for k in (3, 4, 5)]
        for new in options:
            if _absent(new, doc):
                return _replace(claim, m.start(1), m.end(1), new), {"from": raw, "to": new}
    return None


def edit_entity(claim, doc, nlp, seed=0, doc_ents=None):
    rng = _rng(seed, claim, "entity")
    ents = [e for e in nlp(claim).ents if e.label_ in ENTITY_LABELS]
    if not ents:
        return None
    if doc_ents is None:
        doc_ents = [(e.text, e.label_) for e in nlp(doc[:100000]).ents]
    rng.shuffle(ents)
    claim_low = claim.lower()
    for e in ents:
        pool = sorted({t for t, lab in doc_ents if lab == e.label_
                       and t.lower() not in claim_low and e.text.lower() not in t.lower()
                       and len(t) > 1})
        if not pool:
            continue
        new = rng.choice(pool)
        return _replace(claim, e.start_char, e.end_char, new), {"from": e.text, "to": new, "label": e.label_}
    return None


def edit_negation(claim, doc=None, seed=0):
    if NEGATED.search(claim):
        return None
    m = AUX.search(claim)
    if not m:
        return None
    word = m.group(1)
    new = ("cannot" if word.lower() == "can" else word + " not")
    if word[0].isupper():
        new = new[0].upper() + new[1:]
    return _replace(claim, m.start(1), m.end(1), new), {"from": word, "to": new}


def seed_all(claim, doc, nlp, seed=0, doc_ents=None):
    out = {}
    for kind in EDIT_TYPES:
        if kind == "number":
            r = edit_number(claim, doc, seed)
        elif kind == "date":
            r = edit_date(claim, doc, seed)
        elif kind == "entity":
            r = edit_entity(claim, doc, nlp, seed, doc_ents)
        else:
            r = edit_negation(claim, doc, seed)
        if r is not None and r[0] != claim:
            out[kind] = r
    return out
