import { join } from "node:path";
import { readFileSync } from "node:fs";
import { artifact, hash, dim, check } from "./index-format.js";
interface Header {
  dim: number;
  embedding_space: string;
  num_concepts: number;
  weight_dtype: number;
  blocked_ids: number[];
  start: number;
  labels_sha256: string;
}
function half(bits: number) {
  const sign = bits & 32768 ? -1 : 1,
    e = (bits >> 10) & 31,
    m = bits & 1023;
  return (
    sign * (e === 31 ? NaN : e ? (1 + m / 1024) * 2 ** (e - 15) : m * 2 ** -24)
  );
}
export class Projection {
  readonly labels: string[];
  readonly blocked: Set<number>;
  readonly digest: string;
  readonly start: number;
  private w: Float32Array;
  private b: Float32Array;
  constructor(folder: string) {
    const { h, r, digest } = artifact<Header>(
      join(folder, "projection.frnp"),
      "FRNP01",
    );
    const labels = readFileSync(join(folder, "labels.json"));
    check(hash(labels).toString("hex") === h.labels_sha256, "labels SHA-256");
    this.labels = JSON.parse(labels.toString());
    const n = h.num_concepts,
      q = h.weight_dtype === 2;
    check(
      (q || h.weight_dtype === 1) &&
        this.labels.length === n &&
        this.labels.every((x) => typeof x === "string"),
    );
    this.start = h.start;
    this.digest = digest;
    this.blocked = new Set(h.blocked_ids);
    const raw = r.take(n * dim * (q ? 1 : 2)),
      scales = q ? r.take(n * 4) : null;
    this.b = Float32Array.from({ length: n }, () => r.take(4).readFloatLE());
    check(!r.remaining && this.b.every(Number.isFinite));
    this.w = new Float32Array(n * dim);
    const table = Float32Array.from({ length: 65536 }, (_, i) => half(i));
    for (let i = 0; i < this.w.length; i++)
      this.w[i] = scales
        ? raw.readInt8(i) * scales.readFloatLE(Math.floor(i / dim) * 4)
        : table[raw.readUInt16LE(i * 2)];
    check(this.w.every(Number.isFinite));
  }
  project(v: ArrayLike<number>) {
    check(
      v.length === dim && Array.from(v).every(Number.isFinite),
      "query vector",
    );
    const top: { id: number; score: number }[] = [];
    for (let id = 0; id < this.labels.length; id++) {
      if (this.blocked.has(id)) continue;
      let sum = this.b[id];
      for (let i = 0; i < dim; i++) sum += v[i] * this.w[id * dim + i];
      const score = Math.fround(1 / (1 + Math.exp(-Math.fround(sum))));
      if (top.length === 32 && score <= top[31].score) continue;
      let i = top.length;
      while (i && score > top[i - 1].score) i--;
      top.splice(i, 0, { id, score });
      if (top.length > 32) top.pop();
    }
    return top;
  }
}
