from pathlib import Path
import hashlib
import urllib.request

URL = "https://huggingface.co/onnx-community/chatterbox-ONNX/resolve/3cab09af388d3f02bba43443fce88c1f4525ac43/"
folder = Path("models")
folder.mkdir(exist_ok=True)
for line in Path("SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    target = folder / name

    def checksum(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if target.exists() and checksum(target) == digest:
        continue
    print("Downloading", name)
    tmp = target.with_suffix(".part")
    urllib.request.urlretrieve(URL + ("onnx/" if ".onnx" in name else "") + name, tmp)
    if checksum(tmp) != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    tmp.replace(target)
