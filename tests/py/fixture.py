import json
import sys

import numpy as np
from fraun.builder import append, build
from fraun.projection import write_projection


class Fake:
    def encode(self, docs):
        v = np.zeros((len(docs), 768), dtype="f4")
        for i, d in enumerate(docs):
            v[i, :2] = d["v"]
        return v


def fixture(folder, int8=False, dense_only=False, pool=False):
    labels = [
        "cat anime sunset minimalist",
        "cats anime sunset minimalist",
        "hidden hidden",
        "hidden",
    ]
    w = np.zeros((4, 768))
    w[0, 0] = 4
    w[1, 1] = 4
    write_projection(
        folder, w, [-2, -2, 10, 10], labels, range(4) if dense_only else [2, 3], int8
    )
    enc = [Fake()]
    if pool:
        angles = [0, 0, 0.05, -0.05, 0.1, -0.1, -0.11, 0.12]
        docs = [
            dict(id=str(i), text="sample", v=[np.cos(a), np.sin(a)])
            for i, a in enumerate(angles)
        ]
        build(folder, docs, enc)
        return {}

    build(
        folder,
        [
            dict(id="α", text="JEPA paper 中文检索", v=[1, 0]),
            dict(id="β", text="JEPA note", v=[0, 1], media=[{}]),
            dict(id="old", text="obsolete", v=[0, 1]),
        ],
        enc,
    )
    append(folder, [dict(id="🟠", text="other", v=[0.6, 0.8])], ["old"], enc)

    if dense_only:
        return {}

    # Independent 2D reference for the active slice of a unit query (1,0).
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    query = np.array([sigmoid(2), sigmoid(-2)])
    docs = np.array([[1, 0], [0, 1], [0.6, 0.8]])
    sparse = np.round(sigmoid(4 * docs - 2) * 65535) / 65535
    a = sparse @ query
    scale = docs.max(axis=1) / 127
    d = np.round(docs[:, 0] / scale) * scale
    scores = (0.05 * np.sqrt(a / max(a)) + 0.92 * d) / 0.97
    return dict(zip(["α", "β", "🟠"], scores))


if __name__ == "__main__":
    print(
        json.dumps(
            fixture(sys.argv[1], sys.argv[2] == "int8", sys.argv[2] == "dense", sys.argv[2] == "pool"),
            ensure_ascii=True,
        )
    )
