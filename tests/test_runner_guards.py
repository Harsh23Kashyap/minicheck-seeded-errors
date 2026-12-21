import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")


def _copy_runner(tmp):
    os.makedirs(tmp / "scripts")
    os.makedirs(tmp / "results")
    shutil.copy(os.path.join(ROOT, "scripts/run_test.py"), tmp / "scripts/run_test.py")
    (tmp / "PROTOCOL.md").write_text("x\n")
    return tmp / "scripts/run_test.py"


def test_refuses_without_seal(tmp_path):
    runner = _copy_runner(tmp_path)
    p = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True)
    assert p.returncode != 0 and "no seal" in p.stderr


def test_refuses_when_sealed_file_changed(tmp_path):
    from prt.integrity import seal
    runner = _copy_runner(tmp_path)
    seal(str(tmp_path), ["PROTOCOL.md"])
    (tmp_path / "PROTOCOL.md").write_text("changed\n")
    p = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True)
    assert p.returncode != 0 and "changed: PROTOCOL.md" in p.stderr


def test_refuses_to_overwrite_existing_output(tmp_path):
    from prt.integrity import seal
    runner = _copy_runner(tmp_path)
    seal(str(tmp_path), ["PROTOCOL.md"])
    os.makedirs(tmp_path / "results/test")
    p = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True)
    assert p.returncode != 0 and "refusing to overwrite" in p.stderr


def test_open_new_refuses_existing(tmp_path):
    from prt.integrity import open_new
    f = tmp_path / "a.json"
    f.write_text(json.dumps({}))
    try:
        open_new(str(f))
    except FileExistsError:
        return
    raise AssertionError("open_new overwrote a file")
