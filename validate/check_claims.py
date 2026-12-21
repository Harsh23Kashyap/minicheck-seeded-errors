"""Re-read every display value in claims.json from its evidence and fail on any mismatch.

Each claim carries `checks`, one per display value. A check names a JSON pointer (`ptr`), a list of pointers to
add (`sum`), a text file that must contain a phrase (`literal_in` and `phrase`), or pointers whose values must all
be above 0 (`all_above_zero`, for a displayed 0 that every lower end exceeds). Pointer values are multiplied by
`scale` (and by the value at `mul`, if given), rounded to `digits`, and compared with the display value after
dropping thousands separators, a leading plus, a trailing percent sign and, when `abs` is set, the sign.
Usage: python3 validate/check_claims.py [package_dir]
"""
import json
import os
import sys


def resolve(pkg, ref):
    path, _, pointer = ref.partition("#")
    with open(os.path.join(pkg, path)) as f:
        node = json.load(f)
    for part in [p for p in pointer.split("/") if p]:
        part = part.replace("~1", "/").replace("~0", "~")
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def shown(display, use_abs):
    text = display.replace(",", "").rstrip("%").lstrip("+")
    value = float(text)
    return abs(value) if use_abs else value


def run_check(pkg, chk):
    if "literal_in" in chk:
        with open(os.path.join(pkg, chk["literal_in"]), encoding="utf-8") as f:
            ok = chk["phrase"] in f.read()
        return ok, f"phrase {chk['phrase']!r} in {chk['literal_in']}"
    if "all_above_zero" in chk:
        values = [resolve(pkg, r) for r in chk["all_above_zero"]]
        return all(v > 0 for v in values) and float(chk["display"]) == 0, f"lower ends {values}"
    if "sum" in chk:
        raw = sum(resolve(pkg, r) for r in chk["sum"])
    else:
        raw = resolve(pkg, chk["ptr"])
    value = raw * chk.get("scale", 1) * (resolve(pkg, chk["mul"]) if "mul" in chk else 1)
    if chk.get("abs"):
        value = abs(value)
    rounded = round(value, chk.get("digits", 0))
    ok = abs(rounded - shown(chk["display"], chk.get("abs", False))) < 1e-9
    return ok, f"evidence {raw!r} gives {rounded}"


def main(pkg):
    with open(os.path.join(pkg, "claims.json")) as f:
        claims = json.load(f)["claims"]
    failures, n = [], 0
    for claim in claims:
        checked = {c["display"] for c in claim.get("checks", [])}
        for value in claim.get("display_values", []):
            if value not in checked:
                failures.append(f"{claim['id']}: display value {value} has no check")
        for chk in claim.get("checks", []):
            n += 1
            if chk["display"] not in claim["text"] and not chk.get("not_in_text"):
                failures.append(f"{claim['id']}: {chk['display']} is not in the claim text")
            try:
                ok, note = run_check(pkg, chk)
            except (KeyError, IndexError, ValueError, OSError) as exc:
                ok, note = False, f"could not resolve: {exc!r}"
            if not ok:
                failures.append(f"{claim['id']}: {chk['display']} does not match ({note})")
    for line in failures:
        print("FAIL", line)
    print(f"{'PASS' if not failures else 'FAIL'} check_claims: {n} checks over {len(claims)} claims, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
