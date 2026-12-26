import { test, expect } from "bun:test";
import {
  mkdtempSync,
  rmSync,
  readFileSync,
  writeFileSync,
  appendFileSync,
  statSync,
} from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { execFileSync } from "node:child_process";
import { createServer } from "node:http";
import { createFraun, LexicalFTS5, OpenAICompiler } from "../../src/index";
import { route, conceptWords } from "../../src/router";
import { continuousScore } from "../../src/scorer";

function fixture(dtype = "half") {
  const folder = mkdtempSync(join(tmpdir(), "fraun-"));
  const reference = JSON.parse(
    execFileSync(
      process.env.PYTHON ?? "python",
      ["tests/py/fixture.py", folder, dtype],
      {
        encoding: "utf8",
        env: { ...process.env, PYTHONPATH: resolve("python") },
      },
    ),
  );
  const embedder = async (texts: string[]) =>
    texts.map((t) => {
      let v = new Float32Array(768);
      v[t === "second" ? 1 : 0] = 1;
      return v;
    });
  return {
    folder,
    embedder,
    reference,
    cleanup: () => rmSync(folder, { recursive: true, force: true }),
  };
}

for (const dtype of ["half", "int8"])
  test(dtype + " Python parity, tombstone, CRC and compaction", async () => {
    const x = fixture(dtype);
    const delta = join(x.folder, "delta.frnd"),
      size = statSync(delta).size;
    appendFileSync(delta, Buffer.from([1, 0, 0, 0, 1, 0, 0, 0, 0]));
    const f = createFraun(x);
    try {
      expect(statSync(delta).size).toBe(size);
      expect(f.size).toBe(3);
      const query = { text: "cat", explain: true };
      const r = await f.search(query);
      expect(r.total).toBe(3);
      for (const h of r.hits)
        expect(Math.abs(h.score - x.reference[h.id])).toBeLessThan(0.0001);
      expect(r.hits[0].explain!.topConcepts[0].label).toContain("cat");
      expect(
        (await f.search({ ...query, suppress: ["cat"] })).hits[0].id,
      ).not.toBe("α");
      expect(await f.search("jepa")).toEqual(await f.search("JEPA"));
      expect((await f.search("jepa paper")).hits.map((h) => h.id)).toEqual([
        "α",
        "β",
      ]);
      expect((await f.search("obsolete")).total).toBe(0);
      expect(
        (await f.search({ text: "文检", mode: "keyword" })).hits[0].id,
      ).toBe("α");
      await f.compact();
      f.reload();
      expect(await f.search(query)).toEqual(r);
      expect(statSync(delta).size).toBe(38);
      appendFileSync(delta, Buffer.from([99, 0, 0, 0, 1]));
      f.reload();
      expect(statSync(delta).size).toBe(38);
    } finally {
      f.close();
      x.cleanup();
    }
  });

test("tamper rejection", () => {
  const x = fixture();
  try {
    for (const file of ["index.frni", "projection.frnp", "labels.json"]) {
      const path = join(x.folder, file),
        data = readFileSync(path);
      data[12] ^= 1;
      writeFileSync(path, data);
      expect(() => createFraun(x)).toThrow("SHA-256");
      data[12] ^= 1;
      writeFileSync(path, data);
    }
  } finally {
    x.cleanup();
  }
});

test("FTS token boundaries, CJK, updates and deletes", () => {
  const db = new LexicalFTS5(":memory:");
  try {
    db.upsert({ id: "a", text: "JEPA 检索引擎" });
    db.upsert({ id: "b", text: "jepax" });
    expect([...db.search(["jepa"]).keys()]).toEqual(["a"]);
    expect(db.search(["索引擎"]).has("a")).toBe(true);
    db.upsert({ id: "a", text: "新文档" });
    expect(db.search(["索"]).size).toBe(0);
    db.delete("a");
    expect(db.search(["新"]).size).toBe(0);
  } finally {
    db.close();
  }
});
test("label-derived routing", () => {
  const words = conceptWords(
    [
      "cat anime sunset minimalist",
      "cats anime sunset minimalism minimalist",
      "hidden",
      "hidden",
    ],
    new Set([2, 3]),
  );
  for (const text of [
    "jepa",
    "JEPA",
    "vllm",
    "duckdb",
    "pretext",
    "krak",
    "hidden",
  ])
    expect(route({ text }, words).exact).toBe(true);
  for (const text of ["cat", "anime", "sunset", "minimalist"])
    expect(route({ text }, words).exact).toBe(false);
  for (const text of ["jepa paper", "lora fine-tuning"])
    expect(
      route({ text }, new Set([...words, "paper"])).plan.lexicalTerms,
    ).toEqual([text.split(" ")[0]]);
});
test("gradient, dense tie break, suppression, lexical agreement and intent", () => {
  const s = {
    anchor: 0.6,
    gradient: 0,
    dense: 0.4,
    lexical: 0.7,
    suppress: 0,
    topConcepts: [],
  };
  const score = (over = {}, count = 2, media = false, bias = 0) =>
    continuousScore({ ...s, ...over }, true, count, bias, media);
  expect(score({ gradient: 0.5 })).toBeGreaterThan(score());
  expect(score({ anchor: 0, gradient: 1 })).toBe(score({ anchor: 0 }));
  expect(score({ suppress: 0.9 })).toBeLessThan(score());
  expect(score({ dense: 0.9, anchor: 0 })).toBeGreaterThan(
    score({ dense: 0.1, anchor: 0 }),
  );
  expect(score()).toBeGreaterThan(score({}, 0));
  expect(score({}, 2, true)).toBe(score());
  expect(score({}, 2, true, 1)).toBeGreaterThan(score());
});
test("compiler HTTP, sanitization, entity gate and timeout", async () => {
  const x = fixture();
  let slow = false,
    path = "";
  const server = createServer((req, res) => {
    path = req.url!;
    req.resume();
    if (slow) return;
    const content = JSON.stringify({
      anchors: [" Cat ", "cat", 3],
      gradients: ["second"],
      suppress: ["cat"],
      lexicalTerms: ["invented"],
      mediaBias: 12,
    });
    res.end(JSON.stringify({ choices: [{ message: { content } }] }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const compiler = new OpenAICompiler({
    baseURL: "http://127.0.0.1:" + (server.address() as any).port + "/api",
    model: "mock",
    timeoutMs: 200,
  });
  const f = createFraun({ ...x, compiler });
  try {
    const r = await f.search("cat");
    expect(path).toBe("/api/chat/completions");
    expect(r.route).toBe("compiled_spectrum");
    expect(r.plan).toEqual({
      anchors: ["cat"],
      gradients: ["second"],
      suppress: [],
      lexicalTerms: [],
      mediaBias: 1,
    });
    expect((await f.search("jepa paper")).plan.mediaBias).toBe(0);
    slow = true;
    expect((await f.search("cat")).route).toBe("fallback_direct");
  } finally {
    f.close();
    x.cleanup();
    server.closeAllConnections();
    await new Promise((done) => server.close(done));
  }
});

test("empty sparse postings fall back to dense ranking", async () => {
  const x = fixture("dense"),
    f = createFraun(x);
  try {
    const r = await f.search({
      text: "unseen",
      mode: "semantic",
      explain: true,
    });
    expect(r.total).toBe(3);
    expect(r.hits[0].id).toBe("α");
    expect(r.hits[0].score).toBeCloseTo(1);
    expect(r.hits[0].explain?.topConcepts).toEqual([]);
  } finally {
    f.close();
    x.cleanup();
  }
});

test("token coverage follows live rows, captionless keyword and literals use semantic scores", async () => {
  const x = fixture(),
    db = new LexicalFTS5(":memory:");
  db.upsert({ id: "old", text: "deleted" });
  db.upsert({ id: "α", text: "!! …" });
  const f = createFraun({
    ...x,
    lexical: db,
    compiler: {
      async compile(_, ctx) {
        expect(ctx!.manifest.hasLexicalText).toBe(false);
        expect(
          ctx!.candidates.every((c) => !c.excerpt && c.concepts.length),
        ).toBe(true);
        return {
          anchors: [],
          gradients: [],
          suppress: ["invented"],
          lexicalTerms: ["unknown"],
          mediaBias: 0,
        };
      },
    },
  });
  try {
    expect(f.manifest()).toMatchObject({
      docCount: 3,
      hasLexicalText: false,
      lexicalDocCount: 0,
      lexicalCoverageRatio: 0,
      blockedConceptIds: [2, 3],
    });
    for (const text of ["unknown", "cat", "sunset", "猫咪"]) {
      const r = await f.search({ text, mode: "keyword", forceBridge: true });
      expect(r.hits.length).toBe(3);
      expect(r.hits[0].score).toBeCloseTo(1);
      expect(r.plan.lexicalTerms).toEqual([]);
      expect(r.plan.suppress).toEqual([]);
    }
    db.upsert({ id: "β", text: "token" });
    f.reload();
    expect(f.manifest().lexicalCoverageRatio).toBe(1 / 3);
  } finally {
    f.close();
    x.cleanup();
  }
});
test("clear query skips compilation and empty literal conjunction preserves every result", async () => {
  const x = fixture();
  let calls = 0;
  const f = createFraun({
    ...x,
    compiler: {
      async compile() {
        calls++;
        return {
          anchors: [],
          gradients: [],
          suppress: ["background"],
          lexicalTerms: ["missing", "another"],
          mediaBias: 0,
        };
      },
    },
  });
  try {
    for (let limit = 1; limit <= 4; limit++) {
      const q = { text: "missing another term from this passage", limit };
      const direct = await f.search(q);
      expect(direct.bridge.triggered).toBe(false);
      const r = await f.search({ ...q, forceBridge: true });
      expect(r.plan.suppress).toEqual([]);
      expect(r.hits).toEqual(direct.hits);
      expect(r.bridge.fellBackToW1).toBe(true);
    }
    expect(calls).toBe(4);
  } finally {
    f.close();
    x.cleanup();
  }
});
test("contrastive judgments use the differing clause, bound tags and preserve the pool", async () => {
  const x = fixture(),
    db = new LexicalFTS5(":memory:");
  const prefix = "Shared prefix. ".repeat(40);
  db.upsert({ id: "α", text: prefix + "They can swim." });
  db.upsert({ id: "β", text: prefix + "They cannot swim." });
  const f = createFraun({
    ...x,
    lexical: db,
    embedder: async (texts) =>
      texts.map(() => new Float32Array([-1, -1, ...Array(766).fill(0)])),
    compiler: {
      async compile(_, ctx) {
        const candidates = ctx!.candidates;
        const good = candidates.find((c) => c.excerpt?.includes("cannot"))!,
          bad = candidates.find((c) => c.excerpt?.includes("can swim"))!;
        return {
          anchors: [],
          gradients: [],
          suppress: ["can swim", "imaginary"],
          lexicalTerms: [],
          mediaBias: 0,
          candidateJudgments: { [good.tag]: 10, [bad.tag]: -10, c7: 1 },
        };
      },
    },
  });
  try {
    const r = await f.search("Who is unable to swim?");
    expect(r.bridge.reason).toBe("polarity");
    expect(r.plan.suppress).toEqual(["can swim"]);
    expect(r.plan.candidateJudgments?.c7).toBeUndefined();
    expect(r.hits[0].id).toBe("β");
    expect(r.total).toBe(3);
  } finally {
    f.close();
    x.cleanup();
  }
});

test("local verdicts permute the six inspected slots and preserve outside scores", async () => {
  const x = fixture("pool");
  const direct = createFraun(x);
  const compiled = createFraun({
    ...x,
    compiler: {
      async compile() {
        return {
          anchors: [],
          gradients: [],
          suppress: [],
          lexicalTerms: [],
          mediaBias: 0,
          candidateJudgments: { c1: -1 },
        };
      },
    },
  });
  try {
    const text = "a long descriptive phrase";
    const base = (await direct.search(text)).hits;
    const r = await compiled.search(text);
    expect(r.bridge.reason).toBe("pool_conflict");
    expect(r.hits.map((h) => h.id)).toEqual([
      ...base.slice(1, 6).map((h) => h.id),
      base[0].id,
      base[6].id,
      base[7].id,
    ]);
    expect(r.hits.map((h) => h.score)).toEqual(base.map((h) => h.score));
  } finally {
    direct.close();
    compiled.close();
    x.cleanup();
  }
});

test("captionless near ties skip judgment while exclusions affect the entire corpus", async () => {
  const x = fixture("pool");
  const f = createFraun({
    ...x,
    lexical: new LexicalFTS5(":memory:"),
    embedder: (terms) =>
      x.embedder(terms.map((t) => (t === "people" ? "second" : t))),
    compiler: {
      async compile() {
        return {
          anchors: ["people"],
          gradients: [],
          suppress: [],
          lexicalTerms: ["sunset"],
          mediaBias: 1,
          candidateJudgments: { c1: -1, c2: 1 },
        };
      },
    },
  });
  try {
    expect(f.manifest().hasLexicalText).toBe(false);
    const base = await f.search("a long descriptive phrase");
    expect(base.bridge.triggered).toBe(false);
    expect((await f.search("sunset")).bridge.reason).toBe("short_concept");
    const r = await f.search("sunset without people");
    expect(r.bridge).toMatchObject({ triggered: true, reason: "polarity" });
    expect(r.plan.candidateJudgments).toBeUndefined();
    expect(r.plan).toMatchObject({
      anchors: [],
      suppress: ["people"],
      lexicalTerms: [],
      mediaBias: 0,
    });
    for (const hit of base.hits) {
      expect(r.hits.find((h) => h.id === hit.id)!.score).toBeLessThan(
        hit.score,
      );
    }
    expect(r.hits.slice(0, 6).map((h) => h.id)).toContain(base.hits[6].id);
  } finally {
    f.close();
    x.cleanup();
  }
});

test("global suppression moves outside hits even with local judgments", async () => {
  const x = fixture("pool");
  let judge = false;
  const f = createFraun({
    ...x,
    compiler: {
      async compile() {
        return {
          anchors: [],
          gradients: [],
          suppress: ["second"],
          lexicalTerms: [],
          mediaBias: 0,
          ...(judge ? { candidateJudgments: { c1: -1 } } : {}),
        };
      },
    },
  });
  try {
    const text = "a scene without second";
    const global = (await f.search(text)).hits;
    judge = true;
    const local = (await f.search(text)).hits;
    // Row 6 began outside the snapshot and moved in by global evidence alone.
    const position = global.findIndex((hit) => hit.id === "6");
    expect(position).toBeGreaterThanOrEqual(0);
    expect(position).toBeLessThan(6);
    expect(local[position]).toEqual(global[position]);
    expect(local.map((h) => h.score)).toEqual(global.map((h) => h.score));
    expect(local.map((h) => h.id)).not.toEqual(global.map((h) => h.id));
  } finally {
    f.close();
    x.cleanup();
  }
});
