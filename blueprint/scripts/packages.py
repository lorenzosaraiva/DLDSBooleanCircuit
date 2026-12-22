"""Prepare the four pinned documentation dependencies in the local Lake cache."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess

cache = Path(".lake/packages")


def fingerprint(root):
    result = sha256()
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if rel.parts[0] in (".lake", ".git") or not path.is_file():
            continue
        result.update(rel.as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    return result.hexdigest()


def structures(root):
    # This version of the renderer needs to classify structures as definitions.
    base = root / "src/VersoBlueprint"
    changes = [
        ("Data.lean", "| .inductInfo _ => none", "| .inductInfo _ => some .definition"),
        ("ExternalRefSnapshot.lean", "| .defnInfo _ => pure Data.NodeKind.definition",
         "| .defnInfo _ | .inductInfo _ => pure Data.NodeKind.definition"),
    ]
    for name, before, after in changes:
        path = base / name
        text = path.read_text()
        if text.count(before) != 1:
            raise SystemExit(f"Unexpected source in {path}")
        path.write_text(text.replace(before, after))


def prepare():
    pins = json.loads(Path("packages.json").read_text())
    for name, pin in pins.items():
        root = cache / name
        if not root.exists():
            root.mkdir(parents=True)
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True)
            git("init", "-q")
            git("fetch", "--depth=1", pin["url"], pin["rev"])
            git("checkout", "--detach", pin["rev"])
            if name == "VBlueprint":
                structures(root)
        if fingerprint(root) != pin["sha256"]:
            raise SystemExit(f"Unexpected documentation sources in {root}")


if __name__ == "__main__":
    prepare()
