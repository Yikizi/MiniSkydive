"""Install individually verified Core ML files. Never overwrite an unknown existing model."""
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request
import shutil
import concurrent.futures

spec = json.loads(Path(__file__).with_name("assets.json").read_text())
root = Path.home() / "Library/Application Support/FluidAudio/Models/parakeet-tdt-0.6b-v3"
base = "https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml/resolve/" + spec["revision"]

def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {path}. Existing data was not replaced.")

def install(item):
    name, expected = item
    dest = root / name
    if dest.exists():
        check(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        with urllib.request.urlopen(f"{base}/{name}", timeout=120) as response:
            if not response.url.startswith("https://"):
                raise ValueError("Insecure model URL")
            shutil.copyfileobj(response, tmp)
        tmp.flush()
        check(Path(tmp.name), expected)
        dest.hardlink_to(tmp.name)

with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(install, spec["files"].items()))
print("Verified Parakeet v3")
