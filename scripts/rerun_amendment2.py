"""Clean rerun of the three AMENDMENT-2 steps into a new directory, using the sealed scripts unchanged.

The sealed scripts (scripts/amendment2_score.py, amendment2_judge.py, analyse_amendment2.py) write to
fixed paths and refuse to overwrite them. This driver loads each one as a module without editing it,
sets its OUT to the rerun directory, and redirects every write under private/ to the rerun's private
directory (writes and the existence checks before them). The analysis step also reads the rerun's judge marks and rejected-source scores instead of
the first run's. Base scores and accepted-source seeded scores stay results/test/ (their own clean
rerun, results/rerun.json, matched exactly).

Usage: rerun_amendment2.py {score,judge,analyse} [--out results/rerun-3/test-amendment-2] [--private private/rerun-3]
"""
import argparse
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIRST_OUT = "results/test-amendment-2"
SCRIPTS = {"score": "amendment2_score.py", "judge": "amendment2_judge.py", "analyse": "analyse_amendment2.py"}


def load(step):
    path = os.path.join(ROOT, "scripts", SCRIPTS[step])
    spec = importlib.util.spec_from_file_location(f"sealed_{step}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=sorted(SCRIPTS))
    ap.add_argument("--out", default="results/rerun-3/test-amendment-2")
    ap.add_argument("--private", default="private/rerun-3")
    a = ap.parse_args(argv)
    if os.path.normpath(a.out) == FIRST_OUT:
        sys.exit("refusing: --out is the first run's directory")
    priv_root = os.path.join(ROOT, "private")
    priv_new = os.path.join(ROOT, a.private)
    os.makedirs(priv_new, exist_ok=True)
    mod = load(a.step)
    mod.OUT = a.out
    orig_open_new = mod.open_new

    def open_new(path, *args, **kw):
        p = os.path.abspath(path)
        if p.startswith(priv_root + os.sep) and not p.startswith(priv_new + os.sep):
            p = os.path.join(priv_new, os.path.relpath(p, priv_root))
        return orig_open_new(p, *args, **kw)

    mod.open_new = open_new

    # The sealed scripts test os.path.exists(target) before open_new, so redirect those tests too.
    class PathProxy:
        def __getattr__(self, name):
            return getattr(os.path, name)

        def exists(self, path):
            p = os.path.abspath(path)
            if p.startswith(priv_root + os.sep) and not p.startswith(priv_new + os.sep):
                p = os.path.join(priv_new, os.path.relpath(p, priv_root))
            return os.path.exists(p)

    class OsProxy:
        path = PathProxy()

        def __getattr__(self, name):
            return getattr(os, name)

    mod.os = OsProxy()
    if a.step == "analyse":
        def remap(rel):
            return a.out + rel[len(FIRST_OUT):] if rel.startswith(FIRST_OUT + "/") else rel

        orig_read, orig_sha = mod.read_jsonl, mod.sha256
        mod.read_jsonl = lambda rel: orig_read(remap(rel))
        mod.sha256 = lambda rel: orig_sha(remap(rel))
    print(f"rerun {a.step}: sealed {SCRIPTS[a.step]}, OUT={a.out}, private={a.private}", flush=True)
    mod.main()


if __name__ == "__main__":
    main()
