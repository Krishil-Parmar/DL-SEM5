"""Read CheXpert-v1.0-small straight from the downloaded zip, or from an extracted folder.

Reading from the zip avoids unpacking 11 GB and ~224k files when only ~32k images are needed.
CSV `Path` values look like "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg". They are
mapped onto wherever `train.csv` actually sits inside the zip or folder, so either layout works.

Run `python -m src.chexpert_io <zip-or-folder>` for a quick smoke test (prints counts and reads one image).
"""
from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

_DATASET_DIR = "CheXpert-v1.0-small/"
_PATIENT_STUDY = re.compile(r"(patient\d+)/(study\d+)/")


def parse_patient_study(csv_path: str) -> tuple[str, str]:
    m = _PATIENT_STUDY.search(csv_path)
    if not m:
        raise ValueError(f"cannot parse patient/study from {csv_path!r}")
    return m.group(1), m.group(2)


class ChexpertSource:
    """Uniform read access to CheXpert-v1.0-small (zip file or extracted directory)."""

    def __init__(self, location: str | Path):
        self.location = Path(location).expanduser()
        self._zip: zipfile.ZipFile | None = None
        if self.location.is_file() and zipfile.is_zipfile(self.location):
            self.kind = "zip"
            zf = self._zipfile()
            candidates = [n for n in zf.namelist() if n.endswith("train.csv") and "__MACOSX" not in n]
            if not candidates:
                raise FileNotFoundError(f"no train.csv inside {self.location}")
            self.prefix = min(candidates, key=len)[: -len("train.csv")]
        elif self.location.is_dir():
            self.kind = "dir"
            for root in (self.location, self.location / "CheXpert-v1.0-small"):
                if (root / "train.csv").exists():
                    self.root = root
                    break
            else:
                raise FileNotFoundError(f"no train.csv in {self.location} or its CheXpert-v1.0-small/ folder")
        else:
            raise FileNotFoundError(f"{self.location} is neither a zip file nor a folder")

    # A ZipFile handle must not be shared across processes; each worker opens its own lazily.
    def _zipfile(self) -> zipfile.ZipFile:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.location)
        return self._zip

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_zip"] = None
        return state

    def _rel(self, csv_path: str) -> str:
        i = csv_path.find(_DATASET_DIR)
        return csv_path[i + len(_DATASET_DIR):] if i >= 0 else csv_path

    def read_bytes(self, csv_path_or_name: str) -> bytes:
        rel = self._rel(csv_path_or_name)
        if self.kind == "zip":
            return self._zipfile().read(self.prefix + rel)
        return (self.root / rel).read_bytes()

    def read_csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.read_bytes(name)))


if __name__ == "__main__":
    from PIL import Image

    src = ChexpertSource(sys.argv[1])
    train = src.read_csv("train.csv")
    valid = src.read_csv("valid.csv")
    print(f"{src.kind}: train.csv {train.shape}, valid.csv {valid.shape}")
    img = Image.open(io.BytesIO(src.read_bytes(train.loc[0, "Path"])))
    print("first image:", train.loc[0, "Path"], img.size, img.mode)
