"""Assemble the unified in-browser multi-game demo (demo/game/) into runs/game/, ready to publish as /game/.

    uv run python scripts/game_site.py --run 11d-quint-bidir-canon-120k           # needs runs/gguf/<run>-{q4_0,q8_0}.gguf
    uv run python scripts/game_site.py --run 11d-quint-bidir-canon-120k --serve 8000

Copies the unified shell + game modules (2048, 3D Rubik's Cube, 9x9 Minesweeper, 8x8 Othello), the two shared GGUF files,
wllama (llama.cpp in WebAssembly) and coi-serviceworker (adds cross-origin isolation headers for multi-threaded
WASM on static hosts), both fetched with npm pack at pinned versions, and their licenses.
"""

import argparse
import functools
import http.server
import shutil
import subprocess
import tarfile
from pathlib import Path

PACKAGES = {"@wllama/wllama": "4.0.0", "coi-serviceworker": "0.1.7"}
SRC = Path("demo/game")
OUT = Path("runs/game")
NAME = "pinwheel-50m-game"


def npm_package(name, version, cache=Path("runs/demo-npm")):
    """The unpacked package directory of name@version."""
    dest = cache / f"{name.replace('/', '_')}-{version}"
    if not dest.exists():
        dest.mkdir(parents=True)
        tgz = subprocess.run(["npm", "pack", f"{name}@{version}", "--pack-destination", str(dest)],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        with tarfile.open(dest / tgz) as t:
            t.extractall(dest, filter="data")
    return dest / "package"


def build(run):
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "wllama").mkdir(parents=True)
    (OUT / "models").mkdir()
    for f in sorted(SRC.iterdir()):
        if f.is_file():
            shutil.copy(f, OUT / f.name)
    wllama = npm_package("@wllama/wllama", PACKAGES["@wllama/wllama"])
    coi = npm_package("coi-serviceworker", PACKAGES["coi-serviceworker"])
    shutil.copy(wllama / "esm/index.js", OUT / "wllama/wllama.js")
    shutil.copy(wllama / "esm/wasm/wllama.wasm", OUT / "wllama/wllama.wasm")
    shutil.copy(coi / "coi-serviceworker.js", OUT / "coi-serviceworker.js")
    licenses = [f"wllama {PACKAGES['@wllama/wllama']} (https://github.com/ngxson/wllama)\n\n" + (wllama / "LICENCE").read_text(),
                f"coi-serviceworker {PACKAGES['coi-serviceworker']} (https://github.com/gzuidhof/coi-serviceworker)\n\n"
                + (coi / "LICENSE").read_text()]
    (OUT / "LICENSES.txt").write_text(("\n" + "-" * 72 + "\n\n").join(licenses))
    for typ in ("q4_0", "q8_0"):
        shutil.copy(Path("runs/gguf") / f"{run}-{typ}.gguf", OUT / "models" / f"{NAME}-{typ}.gguf")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"{f.relative_to(OUT)}  {f.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="11d-quint-bidir-canon-120k",
                   help="the GGUF files are runs/gguf/<run>-{q4_0,q8_0}.gguf")
    p.add_argument("--serve", type=int, help="then serve runs/game on this port (localhost)")
    args = p.parse_args()
    build(args.run)
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=OUT)
        print(f"http://127.0.0.1:{args.serve}/")
        http.server.ThreadingHTTPServer(("127.0.0.1", args.serve), handler).serve_forever()


if __name__ == "__main__":
    main()
