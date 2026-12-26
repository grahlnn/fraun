import type {
  BridgeContext,
  Hit,
  IndexManifest,
  SpectrumPlan,
} from "./types.js";
import type { SpectrumIndex } from "./spectrum-index.js";
import type { Projection } from "./projection.js";

export const polarity =
  /\b(?:not|no|never|without|unable|except|only|neither|nor|other than|instead of|excluding|exclude|non-\w+|\w+less|\w+n['’]t)\b|不要|别|不含|非|除了|没有|排除|不是|无|禁止/iu;
export function trigger(
  text: string,
  hits: Hit[],
  index: SpectrumIndex,
  words: Set<string>,
  hasLexicalText: boolean,
) {
  if (polarity.test(text)) return "polarity";
  if (/^\p{Script=Han}{2,4}$/u.test(text) || words.has(text.toLowerCase()))
    return "short_concept";
  if (!hasLexicalText) return "";
  const [a, b] = hits;
  if (a && b && a.score - b.score <= 0.05 * Math.abs(a.score)) {
    const [x, y] = [a, b].map((h) => index.rows[index.lookup.get(h.id)!]);
    let dot = 0;
    for (let j = 0; j < x.vector.length; j++)
      dot += x.vector.readInt8(j) * y.vector.readInt8(j);
    if (dot * x.scale * y.scale >= 0.85) return "pool_conflict";
  }
  return "";
}

// Keep the highest scoring labels for each live row, rebuilding only after reload.
const labels = new WeakMap<Buffer[], number[][]>();
export function concepts(index: SpectrumIndex, p: Projection, id: string) {
  let rows = labels.get(index.columns);
  if (!rows) {
    const top = index.rows.map(() => [] as { id: number; weight: number }[]);
    index.columns.forEach((col, id) => {
      if (p.blocked.has(id)) return;
      for (let off = 0; off < col.length; off += 6) {
        const list = top[col.readUInt32LE(off)],
          weight = col.readUInt16LE(off + 4);
        if (!weight || (list.length === 4 && weight <= list[3].weight))
          continue;
        list.push({ id, weight });
        list.sort((a, b) => b.weight - a.weight);
        if (list.length > 4) list.pop();
      }
    });
    rows = top.map((list) => list.map((x) => x.id));
    labels.set(index.columns, rows);
  }
  return rows[index.lookup.get(id)!].map((i) => p.labels[i].slice(0, 48));
}
function excerpt(body: string, others: string[], text: string) {
  let center = 0,
    longest = 0;
  for (const other of others) {
    let n = 0;
    while (n < body.length && body[n] === other[n]) n++;
    if (n > longest && body !== other) {
      longest = n;
      center = n;
    }
  }
  if (longest < 40) {
    const query = new Set(text.toLowerCase().match(/[\p{L}\p{N}]+/gu));
    let best = 0;
    for (const part of body.matchAll(/[^.!?。\n]+/gu)) {
      const score = (
        part[0].toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
      ).filter((t) => query.has(t)).length;
      if (score > best) {
        best = score;
        center = part.index! + Math.min(140, part[0].length / 2);
      }
    }
  }
  const start = Math.max(0, Math.min(body.length - 300, center - 145));
  return body.slice(start, start + 300);
}
export function snapshot(
  manifest: IndexManifest,
  index: SpectrumIndex,
  p: Projection,
  hits: Hit[],
  text: string,
  read?: (id: string) => string,
): BridgeContext {
  const pool = hits.slice(0, 6),
    bodies = pool.map((h) =>
      manifest.hasLexicalText ? (read?.(h.id) ?? "") : "",
    );
  return {
    manifest,
    candidates: pool.map((h, i) => ({
      tag: "c" + (i + 1),
      concepts: concepts(index, p, h.id),
      ...(bodies[i] ? { excerpt: excerpt(bodies[i], bodies, text) } : {}),
    })),
  };
}

export function ground(
  text: string,
  plan: SpectrumPlan,
  context?: BridgeContext,
): SpectrumPlan {
  const pool = context?.candidates ?? [];
  const judgments: Record<string, number> = {};
  const conceptsOnly = context?.manifest.hasLexicalText === false;
  for (const { tag } of conceptsOnly ? [] : pool) {
    const value = plan.candidateJudgments?.[tag];
    if (value && Number.isFinite(value))
      judgments[tag] = Math.sign(value) * Math.min(1, Math.abs(value));
  }
  const query = text.toLowerCase();
  const evidence = pool
    .filter((c) => judgments[c.tag] < 0)
    .flatMap((c) => [c.excerpt ?? "", ...c.concepts])
    .map((t) => t.toLowerCase());
  // An explicit trailing exclusion takes precedence over conflicting axes.
  const excluded = conceptsOnly
    ? query.match(
        /\b(?:without|excluding|except)\s+([\p{L}\p{N}-]+(?:\s+[\p{L}\p{N}-]+){0,2})[.!?]?$/u,
      )?.[1]
    : undefined;
  const positive = (terms: string[]) =>
    excluded ? terms.filter((t) => !t.toLowerCase().includes(excluded)) : terms;
  const anchors = positive(plan.anchors);
  const gradients = positive(plan.gradients);
  const suppress = plan.suppress.filter((t) => {
    const word = t.toLowerCase();
    return (
      ![...anchors, ...gradients].includes(t) &&
      ((polarity.test(query) && query.includes(word)) ||
        (!query.includes(word) && evidence.some((s) => s.includes(word))))
    );
  });
  if (excluded && !suppress.includes(excluded)) suppress.push(excluded);
  const lexicalTerms = conceptsOnly
    ? []
    : plan.lexicalTerms.filter((t) => query.includes(t.toLowerCase()));
  return {
    anchors,
    gradients,
    suppress,
    lexicalTerms,
    mediaBias:
      conceptsOnly || lexicalTerms.length || !Number.isFinite(plan.mediaBias)
        ? 0
        : Math.max(-1, Math.min(1, plan.mediaBias)),
    ...(Object.keys(judgments).length ? { candidateJudgments: judgments } : {}),
  };
}
