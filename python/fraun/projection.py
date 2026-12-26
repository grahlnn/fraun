import csv
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from . import DIM, SPACE


def header(magic, **metadata):
    raw = json.dumps(
        dict(dim=DIM, embedding_space=SPACE, **metadata), sort_keys=True
    ).encode()
    raw += b" " * (-(10 + len(raw)) % 8)
    return magic + struct.pack("<I", len(raw)) + raw


def publish(path, *parts):
    staged_path = path.with_suffix(".tmp")
    digest = hashlib.sha256()
    with staged_path.open("wb") as f:
        for part in parts:
            f.write(part)
            digest.update(part)
        f.write(digest.digest())
    staged_path.replace(path)
    return digest.hexdigest()


def write_projection(
    folder, weight, bias, labels, blocked_concept_ids=(), int8=False, start=0
):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    n = len(labels)
    w = np.array(weight, dtype="<f4", copy=True)
    b = np.array(bias, dtype="<f4", copy=True)
    if (
        not n
        or w.shape != (n, DIM)
        or b.shape != (n,)
        or not np.isfinite(w).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("invalid projection")
    blocked = sorted(set(i - start for i in blocked_concept_ids))
    if any(i < 0 or i >= n for i in blocked):
        raise ValueError("blocked ID outside slice")
    w[blocked] = 0
    b[blocked] = 0
    scales = b""
    if int8:
        scales = np.max(np.abs(w), axis=1) / 127
        scales[scales == 0] = 1
        w = np.rint(w / scales[:, None]).astype("i1")
    else:
        w = w.astype("<f2")
        if not np.isfinite(w).all():
            raise ValueError("FP16 overflow")
    data = json.dumps(labels, ensure_ascii=False).encode()
    head = header(
        b"FRNP01",
        num_concepts=n,
        weight_dtype=2 if int8 else 1,
        blocked_ids=blocked,
        start=start,
        labels_sha256=hashlib.sha256(data).hexdigest(),
    )
    (folder / "labels.json").write_bytes(data)
    return publish(folder / "projection.frnp", head, np.ascontiguousarray(w), scales, b)


def export_uce(
    folder, source=None, semantic_range=None, blocked_concept_ids=(), int8=False
):
    from safetensors.numpy import load_file

    if source is None:
        from huggingface_hub import snapshot_download

        source = snapshot_download(
            "klpeng/uce-gemma",
            allow_patterns=["categories.json", "labels.csv", "encoder.safetensors"],
        )
    path = Path(source)
    category = next(
        c
        for c in json.loads((path / "categories.json").read_bytes())["categories"]
        if c["category"] == "semantic"
    )
    lo, hi = category["start_id"], category["end_id_exclusive"]
    a, z = semantic_range or (lo, hi)
    with (path / "labels.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))[a:z]
    if (
        not lo <= a < z <= hi
        or len(rows) != z - a
        or any(
            int(r["concept_id"]) != i or r["category"] != "semantic"
            for i, r in enumerate(rows, a)
        )
    ):
        raise ValueError("invalid semantic range or labels")
    tensors = load_file(path / "encoder.safetensors")
    return write_projection(
        folder,
        tensors["weight"][a:z],
        tensors["bias"][a:z],
        [r["label"] for r in rows],
        blocked_concept_ids,
        int8,
        a,
    )


class Projection:
    def __init__(self, folder):
        raw = (Path(folder) / "projection.frnp").read_bytes()
        if raw[:6] != b"FRNP01" or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
            raise ValueError("projection SHA-256 or magic")
        self.digest = raw[-32:].hex()
        offset = 10 + struct.unpack_from("<I", raw, 6)[0]
        h = json.loads(raw[10:offset])
        if (
            h["dim"] != DIM
            or h["embedding_space"] != SPACE
            or h["weight_dtype"] not in (1, 2)
        ):
            raise ValueError("projection profile")
        self.n = n = h["num_concepts"]
        self.blocked = h["blocked_ids"]
        q = h["weight_dtype"] == 2
        w = np.frombuffer(raw, "i1" if q else "<f2", n * DIM, offset).reshape(n, DIM)
        offset += w.nbytes
        self.weight = w.astype("f4")
        if q:
            self.weight *= np.frombuffer(raw, "<f4", n, offset)[:, None]
            offset += 4 * n
        self.bias = np.frombuffer(raw, "<f4", n, offset)

    def project(self, vectors):
        logits = vectors @ self.weight.T + self.bias
        logits[:, self.blocked] = -np.inf
        for row in logits:
            ids = np.argsort(-row, kind="stable")[:64]
            p = 1 / (1 + np.exp(-np.clip(row[ids], -80, 80)))
            yield [
                (int(i), int(float(v) * 65535 + 0.5))
                for i, v in zip(ids, p)
                if v >= 0.05
            ]
