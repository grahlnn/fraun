import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { crc32 } from "node:zlib";
import type { IndexProfile } from "./types.js";
export const dim = 768;
export function check(ok: unknown, msg = "invalid index"): asserts ok {
  if (!ok) throw Error(msg);
}
export const hash = (data: Buffer) =>
  createHash("sha256").update(data).digest();
export class Reader {
  pos = 0;
  constructor(readonly data: Buffer) {}
  take(n: number) {
    let start = this.pos;
    this.pos += n;
    check(this.pos <= this.data.length, "truncated data");
    return this.data.subarray(start, this.pos);
  }
  u32() {
    return this.take(4).readUInt32LE();
  }
  id() {
    let id = new TextDecoder("utf8", { fatal: true, ignoreBOM: true }).decode(
      this.take(this.u32()),
    );
    check(id);
    return id;
  }
  get remaining() {
    return this.data.length - this.pos;
  }
}
export function artifact<
  T extends { dim: number; embedding_space: string; num_concepts: number },
>(path: string, magic: string) {
  const raw = readFileSync(path),
    r = new Reader(raw.subarray(0, -32)),
    digest = raw.subarray(-32);
  check(hash(r.data).equals(digest), "SHA-256 mismatch");
  check(r.take(6).toString() === magic, "bad magic");
  const h: T = JSON.parse(r.take(r.u32()).toString());
  check(
    h.dim === dim &&
      h.embedding_space === "embeddinggemma2-mm-768" &&
      Number.isSafeInteger(h.num_concepts) &&
      h.num_concepts > 0,
    "profile mismatch",
  );
  return { h, r, digest: digest.toString("hex") };
}
export interface Row {
  id: string;
  sortKey: number;
  media: boolean;
  scale: number;
  vector: Buffer;
  raw: Buffer;
}
function row(r: Reader, id: string): Row {
  const raw = r.take(13 + dim),
    sortKey = raw.readDoubleLE(),
    scale = raw.readFloatLE(9);
  check(Number.isFinite(sortKey) && Number.isFinite(scale) && scale >= 0);
  return {
    id,
    sortKey,
    media: !!(raw[8] & 1),
    scale,
    vector: raw.subarray(13),
    raw,
  };
}
export function readBase(path: string, digest: string, n: number) {
  const { r, h } = artifact<IndexProfile>(path, "FRNI01");
  check(
    h.projection_sha256 === digest &&
      h.num_concepts === n &&
      Number.isSafeInteger(h.doc_count) &&
      h.doc_count >= 0 &&
      h.doc_count <= r.remaining / (dim + 17),
    "index profile",
  );
  const ids = Array.from({ length: h.doc_count }, () => r.id());
  check(new Set(ids).size === ids.length, "duplicate IDs");
  const rows = ids.map((id) => row(r, id));
  const ptr = Array.from({ length: n + 1 }, () => r.u32());
  check(ptr[0] === 0 && ptr[n] * 6 === r.remaining);
  const columns = ptr.slice(1).map((end, i) => {
    check(end >= ptr[i]);
    return r.take((end - ptr[i]) * 6);
  });
  return { rows, columns, h };
}
export function readDelta(data: Buffer, digest: string, n: number) {
  const r = new Reader(data);
  check(
    r.take(6).toString() === "FRND01" && r.take(32).toString("hex") === digest,
    "delta profile",
  );
  const changes = new Map<
    string,
    { doc: Row; pairs: [number, number][] } | null
  >();
  let end = r.pos;
  while (r.remaining >= 8) {
    const len = r.u32();
    if (len + 4 > r.remaining) break;
    const payload = r.take(len);
    if (crc32(payload) !== r.u32()) {
      check(!r.remaining, "interior CRC32 error");
      break;
    }
    const item = new Reader(payload),
      op = item.take(1)[0],
      id = item.id();
    check(op <= 1);
    if (op) changes.set(id, null);
    else {
      const doc = row(item, id),
        count = item.take(1)[0];
      check(count <= 64);
      const pairs: [number, number][] = [];
      for (let j = 0; j < count; j++) {
        const i = item.u32();
        check(i < n);
        pairs.push([i, item.take(2).readUInt16LE()]);
      }
      changes.set(id, { doc, pairs });
    }
    check(!item.remaining);
    end = r.pos;
  }
  return { changes, end };
}
function u32(x: number) {
  let b = Buffer.alloc(4);
  b.writeUInt32LE(x);
  return b;
}
export function writeBase(
  path: string,
  h: IndexProfile,
  rows: Row[],
  columns: Buffer[],
) {
  const header = Buffer.from(JSON.stringify({ ...h, doc_count: rows.length }));
  let offset = 0;
  const ptr = [u32(0), ...columns.map((c) => u32((offset += c.length / 6)))];
  const parts: Buffer[] = [Buffer.from("FRNI01"), u32(header.length), header];
  for (const { id } of rows) {
    const bytes = Buffer.from(id);
    parts.push(u32(bytes.length), bytes);
  }
  const chunks = parts.concat(
    rows.map((r) => r.raw),
    ptr,
    columns,
  );
  const payloadSize = chunks.reduce((size, chunk) => size + chunk.length, 0);
  const raw = Buffer.concat(chunks, payloadSize + 32);
  hash(raw.subarray(0, payloadSize)).copy(raw, payloadSize);
  writeFileSync(path, raw, { flush: true });
}
