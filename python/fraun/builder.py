import json
import os
import re
import sqlite3
import struct
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np

from . import DIM
from .encoder import Encoder, batches
from .projection import Projection, header, publish

META = struct.Struct("<dBf")
CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+")


def grams(text):
    return " ".join(
        run[i : i + n]
        for run in CJK.findall(text)
        for n in (1, 2)
        for i in range(len(run) - n + 1)
    )


def records(source):
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        yield from source


def key(id):
    if not isinstance(id, str) or not id:
        raise ValueError("expected nonempty string id")
    data = id.encode()
    return struct.pack("<I", len(data)) + data


def encode(source, p, encoders, size):
    for docs, vectors in batches(records(source), encoders or [Encoder()], size):
        if vectors.shape != (len(docs), DIM) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("expected unit embeddings")
        for d, v, pairs in zip(docs, vectors, p.project(vectors)):
            scale = float(np.max(np.abs(v))) / 127
            sort = float(d.get("sortKey", 0))
            if not np.isfinite(sort):
                raise ValueError("invalid sort key")
            meta = META.pack(sort, bool(d.get("media")), scale)
            yield d, meta + np.rint(v / scale).astype("i1").tobytes(), pairs


def insert(db, d):
    text = d.get("text", "")
    db.execute("INSERT INTO docs VALUES(?,?,?)", (d["id"], text, grams(text)))


def build(folder, documents, encoders=None, batch_size=8):
    root = Path(folder)
    p = Projection(root)
    ids, rows = bytearray(), bytearray()
    columns = [bytearray() for _ in range(p.n)]
    seen = set()
    with closing(sqlite3.connect(root / "lexical.sqlite")) as db, db:
        db.execute("BEGIN")
        db.execute("DROP TABLE IF EXISTS docs")
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, body, grams, tokenize='unicode61')"
        )
        for d, row, pairs in encode(documents, p, encoders, batch_size):
            if d["id"] in seen:
                raise ValueError("duplicate document")
            ids.extend(key(d["id"]))
            rows.extend(row)
            for i, value in pairs:
                columns[i].extend(struct.pack("<IH", len(seen), value))
            seen.add(d["id"])
            insert(db, d)
        offsets = np.cumsum([0] + [len(c) // 6 for c in columns], dtype="<u4")
        head = header(
            b"FRNI01", projection_sha256=p.digest, num_concepts=p.n, doc_count=len(seen)
        )
        publish(root / "index.frni", head, ids, rows, offsets, *columns)
        (root / "delta.frnd").write_bytes(b"FRND01" + bytes.fromhex(p.digest))
    return len(seen)


def recover(f, digest):
    if f.read(38) != b"FRND01" + bytes.fromhex(digest):
        raise ValueError("delta profile")
    end = 38
    while raw := f.read(4):
        if len(raw) < 4:
            break
        n = struct.unpack("<I", raw)[0]
        payload = f.read(n)
        crc = f.read(4)
        if len(payload) != n or len(crc) != 4:
            break
        if struct.pack("<I", zlib.crc32(payload)) != crc:
            if f.read(1):
                raise ValueError("interior CRC32 error")
            break
        end = f.tell()
    f.seek(end)
    f.truncate()


def append(folder, documents=None, delete=(), encoders=None, batch_size=8):
    root = Path(folder)
    p = Projection(root)

    def changes():
        if documents is not None:
            for d, row, pairs in encode(documents, p, encoders, batch_size):
                yield (
                    d,
                    b"\0"
                    + key(d["id"])
                    + row
                    + bytes([len(pairs)])
                    + b"".join(struct.pack("<IH", *pair) for pair in pairs),
                )
        for id in delete:
            yield {"id": id}, b"\1" + key(id)

    with (
        closing(sqlite3.connect(root / "lexical.sqlite")) as db,
        db,
        (root / "delta.frnd").open("r+b") as f,
    ):
        recover(f, p.digest)
        start = f.tell()
        try:
            for d, payload in changes():
                db.execute("DELETE FROM docs WHERE id=?", (d["id"],))
                if not payload[0]:
                    insert(db, d)
                f.write(
                    struct.pack("<I", len(payload))
                    + payload
                    + struct.pack("<I", zlib.crc32(payload))
                )
            f.flush()
            os.fsync(f.fileno())
            db.commit()
        except BaseException:
            f.truncate(start)
            raise
