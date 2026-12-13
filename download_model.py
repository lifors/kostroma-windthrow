"""Загрузить ONNX-веса SAM 2.1 Hiera Tiny с проверкой SHA-256."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_URL = "https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX/resolve/main/"
FILES = {
    "encoder.onnx": "4fda6e68561e27808cedffa8689749a622bba5f11ba66f4ca4e3a8a9f6360db5",
    "decoder.onnx": "0ae944e08e55814c19afa4d143ef07b1a3dbad2decd77c15ec3ab220b9f57247",
}


def download_weights() -> None:
    ASSETS.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        target = ASSETS / name
        if target.is_file():
            with target.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                    print(f"{name} — SHA-256 совпадает")
                    continue

        print(f"Загружается {name}…", flush=True)
        with NamedTemporaryFile(dir=ASSETS, suffix=".part", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with urlopen(MODEL_URL + name, timeout=90) as response, temporary.open("wb") as handle:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(block)
            with temporary.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 файла {name} отличается от опубликованной.")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    download_weights()
