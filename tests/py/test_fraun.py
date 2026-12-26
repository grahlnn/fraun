import json
import sqlite3
import threading
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from fixture import Fake, fixture
from fraun.builder import append
from fraun.projection import Projection
from fraun.serve_embed import server


class Tests(unittest.TestCase):
    def test_projection_and_recovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, True)
            p = Projection(root)
            pairs = next(p.project(Fake().encode([dict(v=[1, 0])])))
            self.assertEqual([i for i, _ in pairs], [0, 1])
            delta = root / "delta.frnd"
            size = delta.stat().st_size
            with delta.open("ab") as f:
                f.write(b"partial")
            append(root, delete=["β"])
            self.assertEqual(delta.stat().st_size, size + 15)
            with closing(sqlite3.connect(root / "lexical.sqlite")) as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM docs").fetchone()[0], 2
                )
            path = root / "projection.frnp"
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                Projection(root)

    def test_overwrite_and_rollback(self):
        with TemporaryDirectory() as tmp:
            fixture(tmp)
            doc = {"id": "α", "text": "replacement", "v": [0, 1]}
            append(tmp, [doc], encoders=[Fake()])
            delta = Path(tmp) / "delta.frnd"
            before = delta.read_bytes()
            with self.assertRaises(ValueError):
                append(tmp, [doc, {**doc, "id": ""}], encoders=[Fake()])
            self.assertEqual(delta.read_bytes(), before)
            with closing(sqlite3.connect(Path(tmp) / "lexical.sqlite")) as db:
                self.assertEqual(
                    db.execute("SELECT body FROM docs WHERE id=?", ("α",)).fetchall(),
                    [("replacement",)],
                )

    def test_server(self):
        class Queries:
            def queries(self, texts):
                return Fake().encode([dict(v=[1, 0]) for t in texts])

        with server(Queries()) as http:
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{http.server_port}"
                with urlopen(url + "/health") as r:
                    self.assertIn("embedding_space", json.load(r))
                with urlopen(Request(url + "/embed", data=b'{"texts":["cat"]}')) as r:
                    self.assertEqual(len(json.load(r)["vectors"][0]), 768)
            finally:
                http.shutdown()
                thread.join()
