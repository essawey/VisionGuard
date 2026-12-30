"""Download the shared code and the models of the team into team/.

The files come from fixed commits, so no branch has to be merged and a new push
cannot change our results. Every file is checked with its git hash.
Run from the repository folder: python -m phase3_attacks.get_team_files
"""
import hashlib
import urllib.error
import urllib.request
from pathlib import Path

REPO = "https://raw.githubusercontent.com/essawey/VisionGuard"
TEAM = Path("team")
MENNA = "6c73001637e67219fe2c263c653ef7e0168bf080"
AYA = "9dfe50a338a50b89f3a325662b1f39cea3673cfa"

# (commit, path in the repository, git blob hash)
FILES = [
    (MENNA, "data.py", "fb8234e071fbb7aac229336d1f92d71efa65b159"),
    (MENNA, "evaluate.py", "82df84a260b8f891240a2ea247e4a01ad5e26b9f"),
    (MENNA, "splits/pcb1.csv", "d88ea441a067d0b98808b58bae8e88eee6440d59"),
    (MENNA, "phase1_baseline/gallery/pin_direction.csv", "9a45350d5ef7b6f5d1bdd87296ac858025b814f9"),
    (MENNA, "phase1_baseline/models.py", "05b1b5a60bfb9fd40067701b3a5f66c040ea3090"),
    (MENNA, "phase1_baseline/release.py", "5c15af8a5f3913f2730faaef946d252a74a98f0b"),
    (MENNA, "models/v1.0/config.json", "a6d398ab62c102c938bb5a8acc10cf2860d76753"),
    (MENNA, "models/v1.0/model.pt", "3085dd90662dd065db429b351d74337dcf7596f0"),
    (AYA, "models/v2.0/config.json", "a3bb87d321531001907db09b4120c8d419217d46"),
    (AYA, "models/v2.0/visionguard_model.py", "c7ce5fadd362b54b732cf6a2f90342299f118076"),
    (AYA, "models/v2.0/model.pt", "55fc2a6b6d474712a4a8cc7d2dc30a5898ffcab8"),
]


def git_hash(content):
    """The hash that git uses for a file."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def download(url, path):
    """Download into path.part. A stopped download continues where it was."""
    part = path.with_name(path.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with open(part, "ab" if response.status == 206 else "wb") as f:
                while chunk := response.read(64 * 1024):
                    f.write(chunk)
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416: the part file is already complete
            raise
    return part


def get_file(url, path, expected, attempts=20):
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            part = download(url, path)
        except OSError as error:
            print(f"  attempt {attempt} stopped: {error}", flush=True)
            continue
        if git_hash(part.read_bytes()) == expected:
            part.replace(path)
            return
        if attempt % 5 == 0:
            part.unlink()  # a complete but wrong file starts again
    raise SystemExit(f"Could not download {path}. Run the script again to continue.")


def main():
    for commit, name, expected in FILES:
        path = TEAM / name
        if path.exists() and git_hash(path.read_bytes()) == expected:
            print("already here:", name)
            continue
        print("downloading:", name, flush=True)
        get_file(f"{REPO}/{commit}/{name}", path, expected)
    print("All team files are ready.")


if __name__ == "__main__":
    main()
