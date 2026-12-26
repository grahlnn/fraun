import type {
  Axis,
  BridgeContext,
  Hit,
  HitExplanation,
  SpectrumPlan,
} from "./types.js";
import type { Projection } from "./projection.js";
import type { SpectrumIndex } from "./spectrum-index.js";
import { dim } from "./index-format.js";

export function continuousScore(
  s: HitExplanation,
  gradientOn: boolean,
  entityCount: number,
  mediaBias: number,
  media: boolean,
  hasConcepts = true,
) {
  const { anchor: a, gradient: g, dense: d, suppress: n, lexical: l } = s;
  // Raw cosine retains fine margins even when the whole pool is similar.
  const concept = hasConcepts ? 0.05 : 0,
    lexical = entityCount ? 0.03 : 0;
  const base =
    (0.92 * d + concept * a + lexical * l) / (0.92 + concept + lexical);
  return (
    base -
    Math.abs(base) * n +
    (gradientOn ? 0.04 * Math.sqrt(a) * g : 0) +
    0.06 * mediaBias * (Number(media) - 0.5)
  );
}

export function spectrum(
  index: SpectrumIndex,
  p: Projection,
  plan: SpectrumPlan,
  vectors: Map<string, Float32Array>,
  explain: boolean,
) {
  const cache = new Map<string, ReturnType<Projection["project"]>>();
  const axes: Axis[] = ["anchor", "gradient", "suppress"];
  const scores = new Map<number, HitExplanation>();
  function get(i: number) {
    if (!scores.has(i))
      scores.set(i, {
        anchor: 0,
        gradient: 0,
        suppress: 0,
        dense: 0,
        lexical: 0,
        topConcepts: [],
      });
    return scores.get(i)!;
  }
  for (const [k, terms] of [
    plan.anchors,
    plan.gradients,
    plan.suppress,
  ].entries()) {
    const axis = axes[k],
      weights = new Map<number, number>();
    let sum = 0;
    terms.forEach((t, j) => {
      if (!cache.has(t)) cache.set(t, p.project(vectors.get(t)!));
      for (const { id, score } of cache.get(t)!) {
        const w = score * ([1, 0.75, 0.55][j] ?? 0.55);
        if (!w) continue;
        weights.set(id, (weights.get(id) ?? 0) + w);
        sum += w;
      }
    });

    for (const [id, w] of weights) {
      const col = index.columns[id];
      for (let off = 0; off < col.length; off += 6) {
        const i = col.readUInt32LE(off);

        const s = get(i),
          docScore = col.readUInt16LE(off + 4) / 65535,
          contribution = (w / sum) * docScore;
        s[axis] += contribution;
        if (explain)
          s.topConcepts.push({
            axis,
            id: id + p.start,
            label: p.labels[id],
            docScore,
            contribution,
          });
      }
    }
  }
  for (const axis of axes) {
    const values = [...scores.values()].map((s) => s[axis]).filter(Boolean);
    if (!values.length) continue;
    values.sort((a, b) => a - b);
    const scale = Math.max(
      axis === "suppress" ? 0.08 : 0.05,
      values[Math.ceil(values.length * 0.95) - 1],
    );
    for (const s of scores.values()) {
      const raw = s[axis];
      if (!raw) continue;
      const x = Math.min(1, raw / scale);
      s[axis] = axis === "suppress" ? x : Math.sqrt(x);
      if (explain)
        for (const item of s.topConcepts)
          if (item.axis === axis) item.contribution *= s[axis] / raw;
    }
  }
  return { get, active: scores.size > 0 };
}

export function rank(
  index: SpectrumIndex,
  p: Projection,
  plan: SpectrumPlan,
  vectors: Map<string, Float32Array>,
  text: string,
  lex: Map<string, number>,
  explain: boolean,
) {
  const { get, active } = spectrum(index, p, plan, vectors, explain),
    q = vectors.get(text)!;
  const hits: Hit[] = [];
  for (const [i, r] of index.rows.entries()) {
    if (plan.lexicalTerms.length && !lex.has(r.id)) continue;
    const s = get(i),
      v = new Int8Array(r.vector.buffer, r.vector.byteOffset, dim);
    let dot = 0;
    for (let j = 0; j < dim; j++) dot += v[j] * q[j];
    s.dense = dot * r.scale;
    s.lexical = lex.get(r.id) ?? 0;
    hits.push({
      id: r.id,
      sortKey: r.sortKey,
      score: continuousScore(s, false, lex.size, 0, r.media, active),
      ...(explain ? { explain: s } : {}),
    });
  }
  return hits.sort(compare);
}

export function refine(
  index: SpectrumIndex,
  p: Projection,
  base: Hit[],
  plan: SpectrumPlan,
  candidates: BridgeContext["candidates"],
  vectors: Map<string, Float32Array>,
  literal: Map<string, number>,
  explain: boolean,
) {
  const { get } = spectrum(index, p, plan, vectors, explain);
  const hits = base.map((hit) => {
    const i = index.lookup.get(hit.id)!,
      s = get(i);
    const adjustment =
      0.025 * s.anchor +
      0.015 * s.gradient -
      0.06 * s.suppress +
      0.04 * (literal.get(hit.id) ?? 0) +
      0.03 * plan.mediaBias * (index.rows[i].media ? 1 : -1);
    const score = hit.score + Math.max(-0.15, Math.min(0.15, adjustment));
    if (!hit.explain) return { ...hit, score };
    return {
      ...hit,
      score,
      explain: {
        ...hit.explain,
        gradient: s.gradient,
        suppress: Math.max(s.suppress, hit.explain.suppress),
        topConcepts: hit.explain.topConcepts.concat(s.topConcepts),
      },
    };
  });
  const judgments = plan.candidateJudgments;
  if (!judgments) return hits.sort(compare);

  // Tags refer to the original snapshot, before global scores change order.
  const pool = hits.slice(0, candidates.length);
  const local = pool
    .map((hit, i) => ({
      ...hit,
      score: hit.score + 0.1 * (judgments[candidates[i].tag] ?? 0),
    }))
    .sort(compare);
  if (pool.length === hits.length) return local;

  // Permute only the pool's globally earned slots, including tied slots.
  const inspected = new Set(pool);
  let next = 0;
  hits.sort(compare);
  for (const [i, hit] of hits.entries()) {
    if (inspected.has(hit)) hits[i] = { ...local[next++], score: hit.score };
  }
  return hits;
}
export function page(hits: Hit[], limit: number) {
  const page = hits.slice(0, limit);
  for (const h of page)
    if (h.explain)
      h.explain.topConcepts = h.explain.topConcepts
        .sort((a, b) => b.contribution - a.contribution || a.id - b.id)
        .slice(0, 12);
  return { hits: page, total: hits.length };
}
export function compare(a: Hit, b: Hit) {
  return b.score - a.score || b.sortKey - a.sortKey || a.id.localeCompare(b.id);
}
