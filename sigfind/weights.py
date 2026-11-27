"""Model weights: downloaded once from the repository's GitHub release and checked by SHA-256."""
from __future__ import annotations

import hashlib
import os
import urllib.request

RELEASE = "https://github.com/mtorreslanda/signature-detection/releases/download/v1.0/"

# local folder -> file name in that folder -> (release asset, sha256)
FILES = {
    "detector": {
        "model.safetensors": ("detector-model.safetensors", "3d723a94e66973ff28526a468518db468de8aa3b3be30541fd9d4389a4991a22"),
        "config.json": ("detector-config.json", "6776fc20bd7e4a586753ac3ac320973fbb0851c2899ba6eaf9cec95edb3f8ade"),
        "preprocessor_config.json": ("detector-preprocessor_config.json", "0363aec4e8af99cda09fc20bfb8cfc78712e1a14f927b38fd667ae9c55b0471f"),
    },
    "classifier": {
        "model.safetensors": ("classifier-model.safetensors", "f11a0d1e843a34a5976a3bf72af69543d043bb6f142f618757017e8ca73a052d"),
        "config.json": ("classifier-config.json", "ac86afece4ac4df0a8e3c4ad5d579a479756e01b672ebf8569677c2395baf142"),
        "head.safetensors": ("classifier-head.safetensors", "b125453b0ce88f724e671764207424278fd08f10240efa8196feef5e3f9e1226"),
    },
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure(models_dir: str, verbose: bool = True) -> dict:
    """Downloads whatever is missing and verifies every file. Returns {'detector': path, 'classifier': path}."""
    paths = {}
    for name, files in FILES.items():
        folder = os.path.join(models_dir, name)
        os.makedirs(folder, exist_ok=True)
        for local, (asset, digest) in files.items():
            dest = os.path.join(folder, local)
            if not os.path.exists(dest) or sha256(dest) != digest:
                if verbose:
                    print(f"Descargando {asset} …", flush=True)
                tmp = dest + ".part"
                urllib.request.urlretrieve(RELEASE + asset, tmp)
                if sha256(tmp) != digest:
                    os.remove(tmp)
                    raise RuntimeError(f"La huella SHA-256 de {asset} no coincide: descarga incompleta o alterada.")
                os.replace(tmp, dest)
        paths[name] = folder
    if verbose:
        print("Modelos listos y verificados.", flush=True)
    return paths
