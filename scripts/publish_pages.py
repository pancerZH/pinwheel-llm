"""Publish static site updates to gh-pages (without .gguf weights) and model releases to GitHub Releases.

GGUF weights live in GitHub Releases (pinned in demo/pages-models.json) and are assembled into the Pages artifact
by .github/workflows/pages.yml, so gh-pages stays small and never accumulates ~80 MB per model update.

Examples:
    # Update static files on gh-pages (skips any *.gguf automatically), push, and trigger Pages deploy:
    uv run python scripts/publish_pages.py site --replace-dir game=runs/game -m "Update /game/" --push --deploy
    uv run python scripts/publish_pages.py site --put index.html=runs/flow.html --orphan -m "Update flow" --push --deploy

    # Upload a new model pair to a GitHub Release and update demo/pages-models.json:
    uv run python scripts/publish_pages.py models --target game --run 10e-quint-canon-120k --tag models-game-10e --push
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MANIFEST = Path("demo/pages-models.json")
TARGETS = {
    "game": ("game/models", "pinwheel-50m-game", "Apache-2.0"),
    "reader": ("demo/models", "pinwheel-50m-reader", "CC BY-SA 4.0"),
}


def run(cmd, *, env=None, capture=False):
    r = subprocess.run(cmd, env=env, text=True, capture_output=capture, check=True)
    return r.stdout.strip() if capture else ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_site(args):
    base = args.base
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        run(["git", "read-tree", base], env=env)

        # Drop any .gguf files that might still exist in base, plus replaced/removed prefixes.
        tracked = run(["git", "ls-files"], env=env, capture=True).splitlines()
        replace_dirs = [pair.split("=", 1) for pair in args.replace_dir]
        prefixes = [dst.rstrip("/") + "/" for dst, _ in replace_dirs] + [d.rstrip("/") + "/" for d in args.remove_dir]
        to_remove = [p for p in tracked if p.endswith(".gguf") or any(p.startswith(pre) for pre in prefixes)]
        if to_remove:
            run(["git", "update-index", "--force-remove", "--", *to_remove], env=env)

        def add_file(dst: str, src: Path):
            if dst.endswith(".gguf"):
                print(f"skip .gguf: {dst}")
                return
            blob = run(["git", "hash-object", "-w", str(src)], env=env, capture=True)
            run(["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},{dst}"], env=env)

        for dst_dir, src_dir in replace_dirs:
            root = Path(src_dir)
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    add_file(f"{dst_dir.rstrip('/')}/{f.relative_to(root).as_posix()}", f)

        for pair in args.put:
            dst, src = pair.split("=", 1)
            add_file(dst, Path(src))

        tree = run(["git", "write-tree"], env=env, capture=True)
        commit_cmd = ["git", "commit-tree", tree, "-m", args.message]
        if not args.orphan:
            parent = run(["git", "rev-parse", base], capture=True)
            commit_cmd += ["-p", parent]
        commit = run(commit_cmd, capture=True)
        run(["git", "update-ref", "refs/heads/gh-pages", commit])
        print(f"gh-pages -> {commit[:7]} (orphan={args.orphan})")

    if args.push:
        push_cmd = ["git", "push", "origin", "gh-pages"]
        if args.orphan:
            push_cmd.insert(2, "--force")
        run(push_cmd)
    if args.deploy:
        run(["gh", "workflow", "run", "pages.yml"])
        print("Triggered workflow pages.yml")


def cmd_models(args):
    dest_dir, name, lic = TARGETS[args.target]
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        staged = []
        lines = []
        for typ in ("q4_0", "q8_0"):
            src = Path("runs/gguf") / f"{args.run}-{typ}.gguf"
            if not src.is_file():
                raise SystemExit(f"Missing {src}")
            asset = f"{name}-{typ}.gguf"
            digest = sha256_file(src)
            dst_tmp = Path(tmp) / asset
            shutil.copy(src, dst_tmp)
            staged.append(str(dst_tmp))
            manifest[f"{dest_dir}/{asset}"] = {"tag": args.tag, "asset": asset, "sha256": digest}
            lines.append(f"  - `{asset}` ({src.stat().st_size / 1e6:.1f} MB) — SHA-256: `{digest}`")

        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Updated {MANIFEST} for {args.target} -> {args.tag}")

        if args.push:
            title = args.title or f"Pinwheel 50M {args.target} ({args.run}) GGUF weights"
            notes = f"Quantized GGUF weights exported from `{args.run}`.\n\n- **License**: {lic}\n- **Files**:\n" + "\n".join(lines)
            run(["gh", "release", "create", args.tag, *staged, "--target", "main", "--title", title, "--notes", notes])
            print(f"Published GitHub Release {args.tag}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("site", help="update gh-pages without .gguf files")
    s.add_argument("--base", default="origin/gh-pages", help="git ref to start from")
    s.add_argument("--replace-dir", action="append", default=[], metavar="DST=SRC")
    s.add_argument("--remove-dir", action="append", default=[], metavar="DIR")
    s.add_argument("--put", action="append", default=[], metavar="DST=SRC")
    s.add_argument("--orphan", action="store_true", help="squash gh-pages to a single root commit")
    s.add_argument("-m", "--message", required=True)
    s.add_argument("--push", action="store_true", help="push gh-pages to origin")
    s.add_argument("--deploy", action="store_true", help="trigger .github/workflows/pages.yml")

    m = sub.add_parser("models", help="update demo/pages-models.json and optionally publish a GitHub Release")
    m.add_argument("--target", choices=sorted(TARGETS), required=True)
    m.add_argument("--run", required=True, help="runs/gguf/<run>-{q4_0,q8_0}.gguf")
    m.add_argument("--tag", required=True, help="GitHub Release tag, e.g. models-game-11a")
    m.add_argument("--title", default="")
    m.add_argument("--push", action="store_true", help="create GitHub Release and upload assets")

    args = p.parse_args()
    (cmd_site if args.cmd == "site" else cmd_models)(args)


if __name__ == "__main__":
    main()
