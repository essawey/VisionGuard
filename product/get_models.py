import hashlib
import os
import urllib.error
import urllib.request

from config import DETECTOR_DIR, TEAM_DIR, UNET_DIR

REPO = "https://raw.githubusercontent.com/essawey/visionGuard"

# Fixed commits, so a new push from the team cannot change the product
AYA = "9dfe50a338a50b89f3a325662b1f39cea3673cfa"
MENNA = "6c73001637e67219fe2c263c653ef7e0168bf080"

# (commit, path in the repo, local folder, git blob hash)
FILES = [
    (AYA, "models/v2.0/visionguard_model.py", TEAM_DIR, "c7ce5fadd362b54b732cf6a2f90342299f118076"),
    (AYA, "models/v2.0/config.json", DETECTOR_DIR, "a3bb87d321531001907db09b4120c8d419217d46"),
    (MENNA, "data.py", TEAM_DIR, "fb8234e071fbb7aac229336d1f92d71efa65b159"),
    (MENNA, "phase1_baseline/localise_model.py", TEAM_DIR, "876178324b1348e8cde20c284030d557ba7f2a09"),
    (MENNA, "phase1_baseline/localisation/config.json", UNET_DIR, "4c982fd5b815c22aa81fbdc9d3bddb8179a5693a"),
    (AYA, "models/v2.0/model.pt", DETECTOR_DIR, "55fc2a6b6d474712a4a8cc7d2dc30a5898ffcab8"),
    (MENNA, "phase1_baseline/localisation/model.pt", UNET_DIR, "69f1e98203736ba1a867a51d9bca11e6ae4d9302"),
]

def git_hash(path):
    # The same hash that git uses for a file
    with open(path, "rb") as f:
        content = f.read()
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()

def download(url, path):
    # Continue from the part that is already on the disk
    part = path + ".part"
    start = os.path.getsize(part) if os.path.exists(part) else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            mode = "ab" if response.status == 206 else "wb"
            with open(part, mode) as f:
                while chunk := response.read(64 * 1024):
                    f.write(chunk)
    except urllib.error.HTTPError as e:
        # 416 means that the part file is already complete
        if e.code != 416:
            raise
    return part

def get_file(commit, repo_path, folder, expected_hash, attempts=20):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, os.path.basename(repo_path))
    if os.path.exists(path) and git_hash(path) == expected_hash:
        print(f"Already here: {repo_path}")
        return

    for attempt in range(1, attempts + 1):
        try:
            part = download(f"{REPO}/{commit}/{repo_path}", path)
        except OSError as e:
            print(f"Attempt {attempt} stopped for {repo_path}: {e}")
            continue
        if git_hash(part) == expected_hash:
            os.replace(part, path)
            print(f"Downloaded: {repo_path}")
            return
        # A short file continues in the next attempt. A complete wrong file starts again
        print(f"Attempt {attempt}: {repo_path} is not complete yet")
        if attempt % 5 == 0:
            os.remove(part)
    raise SystemExit(f"Could not download {repo_path}. Run the script again to continue.")

def main():
    for file in FILES:
        get_file(*file)
    print("All team files are ready.")

if __name__ == "__main__":
    main()
