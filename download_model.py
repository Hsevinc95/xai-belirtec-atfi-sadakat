"""Download the pinned public checkpoint as plain files and verify its weights."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = (ROOT / "MODEL_REVISION").read_text(encoding="ascii").strip()
URL = f"https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/resolve/{REVISION}"
WEIGHTS = "model.safetensors"
SHA256 = "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer_config.json", "vocab.txt", WEIGHTS):
        target = args.directory / name
        temporary = target.with_suffix(target.suffix + ".partial")
        with urlopen(f"{URL}/{name}?download=true", timeout=60) as source, temporary.open("wb") as out:
            copyfileobj(source, out, 1024 * 1024)
        if name == WEIGHTS:
            with temporary.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                    raise ValueError("The downloaded model weights do not match the pinned SHA-256.")
        temporary.replace(target)
