import { createRequire } from "node:module";
import type { DatabaseSync } from "node:sqlite";
import type { DocumentRecord, LexicalEngine } from "./types.js";
const load = createRequire(import.meta.url);
const Database: typeof DatabaseSync = process.versions.bun
  ? load("bun:sqlite").Database
  : load("node:sqlite").DatabaseSync;
const runs = (s: string) =>
  s.match(/[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+/gu) ?? [];
function grams(run: string, n: number) {
  return Array.from({ length: run.length - n + 1 }, (_, i) =>
    run.slice(i, i + n),
  );
}
const quote = (s: string) => '"' + s.replaceAll('"', '""') + '"';
function clause(term: string) {
  const phrases = runs(term).map(
    (run) => "grams:" + quote(grams(run, Math.min(2, run.length)).join(" ")),
  );
  return ["body:" + quote(term), ...phrases]
    .map((x) => "(" + x + ")")
    .join(" OR ");
}
export class LexicalFTS5 implements LexicalEngine {
  private db: DatabaseSync;
  constructor(path: string) {
    this.db = new Database(path);
    this.db.exec(
      "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(id UNINDEXED, body, grams, tokenize='unicode61')",
    );
  }
  private prepare(sql: string) {
    return process.versions.bun
      ? (this.db as unknown as { query: DatabaseSync["prepare"] }).query(sql)
      : this.db.prepare(sql);
  }
  // FTS5 stores one token-count varint per column, including unindexed id.
  indexedIds() {
    return this.prepare(
      "SELECT c0 FROM docs_content JOIN docs_docsize ON docs_docsize.id=docs_content.id WHERE sz != x'000000'",
    )
      .all()
      .map((row) => String(row.c0));
  }
  text(id: string) {
    return String(
      this.prepare("SELECT body FROM docs WHERE id=? LIMIT 1").get(id)?.body ??
        "",
    );
  }
  delete(id: string) {
    this.prepare("DELETE FROM docs WHERE id=?").run(id);
  }
  upsert(d: DocumentRecord) {
    const text = d.text ?? "";
    this.db.exec("BEGIN");
    try {
      this.delete(d.id);
      this.prepare("INSERT INTO docs VALUES(?,?,?)").run(
        d.id,
        text,
        runs(text)
          .flatMap((r) => [...grams(r, 1), ...grams(r, 2)])
          .join(" "),
      );
      this.db.exec("COMMIT");
    } catch (e) {
      this.db.exec("ROLLBACK");
      throw e;
    }
  }
  search(terms: string[], all = false) {
    const query = terms
      .filter((t) => t.trim())
      .map((t) => "(" + clause(t) + ")")
      .join(all ? " AND " : " OR ");
    if (!query) return new Map<string, number>();
    const rows = this.prepare(
      "SELECT id,rank FROM docs WHERE docs MATCH ? ORDER BY rank,id LIMIT 500",
    ).all(query);
    return new Map(
      rows.map((r) => [String(r.id), Number(r.rank) / Number(rows[0].rank)]),
    );
  }
  close() {
    this.db.close();
  }
}
