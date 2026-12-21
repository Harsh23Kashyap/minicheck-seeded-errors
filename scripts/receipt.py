"""Run one expensive command and keep a gzip receipt: python scripts/receipt.py <receipt.json.gz> -- <cmd ...>"""
import os
import sys

sys.path.insert(0, "../../toolkit")
from prt.integrity import run_with_receipt  # noqa: E402

if __name__ == "__main__":
    i = sys.argv.index("--")
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "KEY", "AWS", "PASSWORD"))}
    r = run_with_receipt(sys.argv[i + 1:], sys.argv[1], timeout=int(os.environ.get("RECEIPT_TIMEOUT", "14400")), env=env)
    sys.stdout.write(r["stdout"][-4000:])
    sys.stderr.write(r["stderr"][-4000:])
    sys.exit(0 if r["returncode"] == 0 else 1)
