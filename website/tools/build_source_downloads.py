"""Package a reviewed release for static hosting without dropping large evidence files.

Run after building PUBLIC_RELEASE. Keep --archive-dir outside that release tree.
The complete ZIP is split into 23 MiB parts; the compact ZIP omits QA and design screenshots.
"""
import argparse
import hashlib
import html
import json
import re
import zipfile
from pathlib import Path

PART_BYTES = 23 * 1024 * 1024


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_zip(target, root, files, extra=None):
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
        for name, content in (extra or {}).items():
            archive.writestr(name, content)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive CRC check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "dist/source")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.slug):
        parser.error("slug must contain lowercase letters, digits and hyphens")
    root, archives, output = args.source_dir.resolve(), args.archive_dir.resolve(), args.output_dir.resolve()
    if not root.is_dir() or root == archives or root in archives.parents or root == output or root in output.parents:
        parser.error("archive and output directories must be outside the source release")
    archives.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if any(".git" in p.relative_to(root).parts for p in files):
        parser.error("Use the reviewed release tree, not a Git checkout")
    full = archives / (args.slug + "-source.zip")
    write_zip(full, root, files)
    parts = []
    with full.open("rb") as stream:
        while chunk := stream.read(PART_BYTES):
            name = full.name + f".{len(parts) + 1:03d}"
            path = output / name
            with path.open("xb") as target:
                target.write(chunk)
            parts.append({"name": name, "bytes": len(chunk), "sha256": digest(path)})
    manifest = {"archive": full.name, "bytes": full.stat().st_size, "sha256": digest(full), "files": len(files), "parts": parts}
    manifest_path = output / "source-parts.json"
    with manifest_path.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    compact_files = [p for p in files if not p.relative_to(root).as_posix().startswith(("qa/screenshots/", "website/shots/")) and p.relative_to(root).as_posix() != "MANIFEST.sha256"]
    omitted = [p.relative_to(root).as_posix() for p in files if p.relative_to(root).as_posix().startswith(("qa/screenshots/", "website/shots/"))]
    note = ("COMPACT CODE AND SUMMARIES BUNDLE\n\nThis is not the complete evidence archive. "
            "QA and design screenshots listed below are omitted. Download and assemble the full archive "
            "for those files. Original protocol seals are historical records; see SOURCE_RELEASE_NOTES.md "
            "for privacy substitutions and withheld inputs.\n\nOmitted files:\n" + "\n".join(omitted) + "\n")
    compact_manifest = "".join(digest(p) + "  " + p.relative_to(root).as_posix() + "\n" for p in compact_files)
    compact_manifest += hashlib.sha256(note.encode()).hexdigest() + "  DOWNLOAD_CONTENTS.txt\n"
    compact = output / (args.slug + "-code-and-summaries.zip")
    write_zip(compact, root, compact_files, {"DOWNLOAD_CONTENTS.txt": note, "MANIFEST.sha256": compact_manifest})
    if compact.stat().st_size >= 25 * 1024 * 1024:
        raise RuntimeError("Compact bundle exceeds the static host's per-file limit; keep the failure and revise packaging")
    assembler = '''"""Run beside source-parts.json and every numbered archive part."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
manifest = json.loads((here / "source-parts.json").read_text())
target = here / manifest["archive"]
if Path(manifest["archive"]).name != manifest["archive"]:
    raise SystemExit("Invalid archive filename")
for part in manifest["parts"]:
    if Path(part["name"]).name != part["name"]:
        raise SystemExit("Invalid part filename")
    path = here / part["name"]
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != part["bytes"] or actual != part["sha256"]:
        raise SystemExit("Missing, truncated or changed part: " + part["name"])
with target.open("xb") as out:
    for part in manifest["parts"]:
        with (here / part["name"]).open("rb") as stream:
            while block := stream.read(1024 * 1024):
                out.write(block)
with target.open("rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if target.stat().st_size != manifest["bytes"] or actual != manifest["sha256"]:
    raise SystemExit("Assembled archive does not match; do not extract it")
print("Verified " + target.name + ". Open it with your usual ZIP tool.")
'''
    with (output / "assemble_source.py").open("x") as stream:
        stream.write(assembler)
    links = "".join(f'<li><a download href="{p["name"]}">Part {i + 1} of {len(parts)}</a> <span>{p["bytes"] / 1048576:.1f} MiB</span></li>' for i, p in enumerate(parts))
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex"><title>Source downloads · {html.escape(args.title)}</title>
<style>body{{margin:0;background:#dfdedb;color:#26251e;font:18px/1.6 system-ui,sans-serif}}main{{max-width:740px;margin:auto;padding:48px 24px 80px}}h1{{font-size:clamp(32px,5vw,48px);line-height:1.1}}h2{{margin-top:48px;font-size:26px}}a{{color:#8b234c;text-underline-offset:4px}}a:focus-visible{{outline:3px solid #8b234c;outline-offset:4px}}li{{padding:10px 0}}li span{{margin-left:16px;color:#57564f}}code{{overflow-wrap:anywhere}}pre{{padding:16px;background:#d3d2ce;white-space:pre-wrap}}small{{display:block;overflow-wrap:anywhere}}.button{{display:inline-block;padding:12px 18px;background:#8b234c;color:#f4f3f1;border-radius:6px}}@media(prefers-color-scheme:dark){{body{{background:#26251e;color:#dfdedb}}a{{color:#f49ab4}}pre{{background:#313029}}li span{{color:#a9a8a2}}.button{{background:#f49ab4;color:#26251e}}a:focus-visible{{outline-color:#f49ab4}}}}</style></head>
<body><main><a href="../">← Back to {html.escape(args.title)}</a><h1>Code and saved evidence</h1>
<p>The compact bundle includes the code and result summaries. The complete archive also includes every released QA and design screenshot.</p>
<h2>Code and summaries</h2><p><a class="button" download href="{compact.name}">Download ZIP · {compact.stat().st_size / 1048576:.1f} MiB</a></p><p>This compact bundle omits {len(omitted)} QA and design screenshots. Its download notes list them. Use the complete archive for those files.</p>
<h2>Complete archive</h2><p>{len(files)} files, {full.stat().st_size / 1048576:.1f} MiB compressed. To fit the host's per-file limit, the ZIP is divided into {len(parts)} parts. Each part is a fragment of one ZIP, not a separate archive.</p>
<ol>{links}</ol><p>Also download <a download href="source-parts.json">the part manifest</a> and <a download href="assemble_source.py">the assembly script</a> into the same folder.</p>
<p>From that folder, run:</p><pre><code>python3 assemble_source.py</code></pre><p>The script checks every part and the assembled ZIP before you open it. It does not run any study code. Python 3.11 or later is required.</p><small>Complete archive SHA-256: {manifest["sha256"]}</small>
<h2>Scope and provenance</h2><p>These are release copies of existing results. They do not include private notes, contact records, third-party raw inputs or installed environments. Read SOURCE_RELEASE_NOTES.md for path substitutions and historical seal limitations.</p></main></body></html>
'''
    with (output / "index.html").open("x") as stream:
        stream.write(page)
    print(json.dumps({"full_archive": str(full), "full_bytes": full.stat().st_size, "parts": len(parts), "compact_bytes": compact.stat().st_size, "omitted_screenshots_from_compact": len(omitted), "manifest": str(manifest_path)}))


if __name__ == "__main__":
    main()
