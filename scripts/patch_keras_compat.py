"""Bikin `model.keras` hasil run Colab (TF 2.21) bisa dimuat di TF/Keras lebih lama.

Keras 3.6+ menulis field `quantization_config` di config layer; Keras 3.5 (TF 2.17)
menolaknya saat load. Field itu dihapus (nilai default-nya None); bobot tidak disentuh.

Pakai: python scripts/patch_keras_compat.py [file.keras ...]
Tanpa argumen: semua artifacts/S*/model.keras.
"""
import json
import sys
import zipfile
from pathlib import Path


def strip(obj):
    if isinstance(obj, dict):
        obj.pop("quantization_config", None)
        for value in obj.values():
            strip(value)
    elif isinstance(obj, list):
        for value in obj:
            strip(value)


def patch(path):
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "config.json":
                config = json.loads(data)
                strip(config)
                data = json.dumps(config).encode()
            zout.writestr(item, data)
    tmp.replace(path)
    print("patched:", path)


def main(argv):
    paths = [Path(p) for p in argv] or sorted(Path("artifacts").glob("S*/model.keras"))
    if not paths:
        sys.exit("tidak ada model.keras yang ditemukan")
    for path in paths:
        patch(path)


if __name__ == "__main__":
    main(sys.argv[1:])
