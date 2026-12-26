import { readFileSync, renameSync, truncateSync } from "node:fs";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import {
  check,
  readBase,
  readDelta,
  writeBase,
  type Row,
} from "./index-format.js";
import type { IndexProfile } from "./types.js";
export class SpectrumIndex {
  rows: Row[] = [];
  columns: Buffer[] = [];
  profile!: IndexProfile;
  lookup = new Map<string, number>();
  private base: string;
  private delta: string;
  constructor(
    folder: string,
    private digest: string,
    private n: number,
  ) {
    this.base = join(folder, "index.frni");
    this.delta = join(folder, "delta.frnd");
    this.reload();
  }
  reload() {
    const { rows, columns, h } = readBase(this.base, this.digest, this.n);
    const data = readFileSync(this.delta);
    const { changes, end } = readDelta(data, this.digest, this.n);
    if (end < data.length) truncateSync(this.delta, end);
    const live: Row[] = [],
      remap = new Int32Array(rows.length).fill(-1);
    rows.forEach((r, i) => {
      if (!changes.has(r.id)) remap[i] = live.push(r) - 1;
    });
    const extra = new Map<number, Buffer[]>();
    for (const change of changes.values())
      if (change) {
        const i = live.push(change.doc) - 1;
        for (const [id, p] of change.pairs) {
          const pair = Buffer.alloc(6);
          pair.writeUInt32LE(i);
          pair.writeUInt16LE(p, 4);
          if (!extra.has(id)) extra.set(id, []);
          extra.get(id)!.push(pair);
        }
      }
    if (changes.size)
      columns.forEach((col, id) => {
        let out = 0;
        for (let k = 0; k < col.length; k += 6) {
          const i = remap[col.readUInt32LE(k)];
          check(i !== undefined);
          if (i < 0) continue;
          col.writeUInt32LE(i, out);
          col.writeUInt16LE(col.readUInt16LE(k + 4), out + 4);
          out += 6;
        }
        columns[id] = Buffer.concat([
          col.subarray(0, out),
          ...(extra.get(id) ?? []),
        ]);
      });
    this.rows = live;
    this.columns = columns;
    this.profile = { ...h, doc_count: live.length };
    this.lookup = new Map(live.map((r, i) => [r.id, i]));
  }
  async compact() {
    this.reload();
    const tmp = this.base + ".tmp";
    writeBase(tmp, this.profile, this.rows, this.columns);
    for (let i = 0; ; i++) {
      try {
        renameSync(tmp, this.base);
        break;
      } catch (e) {
        if (
          i >= 6 ||
          !["EBUSY", "EPERM", "EACCES"].includes(
            (e as NodeJS.ErrnoException).code ?? "",
          )
        )
          throw e;
        await sleep(10 * 2 ** i);
      }
    }
    // Replaying these same upserts after a crash is idempotent.
    truncateSync(this.delta, 38);
  }
}
