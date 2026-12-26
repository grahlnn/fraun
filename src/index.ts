import { ground, snapshot, trigger, polarity } from "./bridge.js";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { Projection } from "./projection.js";
import { SpectrumIndex } from "./spectrum-index.js";
import { LexicalFTS5 } from "./lexical-fts5.js";
import { conceptWords, route } from "./router.js";
import { rank, compare, refine, page } from "./scorer.js";
import { check, dim } from "./index-format.js";
import type {
  LexicalEngine,
  QueryCompiler,
  QueryEmbedder,
  IndexManifest,
  Hit,
  SpectrumPlan,
  SearchQuery,
  SearchResult,
} from "./types.js";
export * from "./types.js";
export { LexicalFTS5, Projection, SpectrumIndex };
export { HttpQueryEmbedder } from "./embedder.js";
export { OpenAICompiler } from "./compiler.js";

export function createFraun({
  folder,
  embedder,
  compiler,
  lexical,
}: {
  folder: string;
  embedder: QueryEmbedder;
  compiler?: QueryCompiler;
  lexical?: LexicalEngine;
}) {
  const p = new Projection(folder),
    words = conceptWords(p.labels, p.blocked);
  const index = new SpectrumIndex(folder, p.digest, p.labels.length);
  const path = join(folder, "lexical.sqlite");
  check(lexical || existsSync(path), "missing lexical index");
  const engine = lexical ?? new LexicalFTS5(path);
  function manifest(): IndexManifest {
    const docCount = index.rows.length;
    const ids = engine.indexedIds?.();
    const lexicalDocCount = ids
      ? new Set([...ids].filter((id) => index.lookup.has(id))).size
      : docCount;
    return {
      docCount,
      hasDense: !!docCount,
      denseDim: dim,
      hasUce: index.columns.some((c) => c.length > 0),
      conceptCount: p.labels.length,
      blockedConceptIds: [...p.blocked]
        .map((i) => i + p.start)
        .sort((a, b) => a - b),
      hasLexicalText: lexicalDocCount > 0,
      lexicalDocCount,
      lexicalCoverageRatio: docCount ? lexicalDocCount / docCount : 0,
    };
  }
  let info = manifest();
  return {
    get size() {
      return index.rows.length;
    },
    manifest: () => ({
      ...info,
      blockedConceptIds: [...info.blockedConceptIds],
    }),
    reload() {
      index.reload();
      info = manifest();
    },
    async compact() {
      await index.compact();
      info = manifest();
    },
    close: () => engine.close?.(),
    async search(input: SearchQuery | string): Promise<SearchResult> {
      const q = typeof input === "string" ? { text: input } : input,
        text = q.text.trim(),
        limit = q.limit ?? 10;
      check(text && Number.isInteger(limit) && limit > 0, "query or limit");
      const lexicalOn = info.hasLexicalText && q.mode !== "semantic";
      const {
        exact,
        plan: direct,
        tokens,
      } = route(
        lexicalOn && (q.mode === "keyword" || !polarity.test(text))
          ? q
          : { ...q, mode: "semantic" },
        words,
      );
      const vectors = new Map<string, Float32Array>();
      async function encode(terms: string[]) {
        const missing = [...new Set(terms)].filter((t) => !vectors.has(t));
        if (!missing.length) return;
        const batch = await embedder(missing);
        check(batch.length === missing.length, "embedding count");
        missing.forEach((t, i) => {
          const v = batch[i],
            norm = Math.hypot(...v);
          check(
            v.length === dim && Number.isFinite(norm) && norm > 0,
            "invalid embedding",
          );
          vectors.set(
            t,
            Float32Array.from(v, (x) => x / norm),
          );
        });
      }
      let lex = new Map<string, number>();
      if (lexicalOn) {
        const entity = direct.lexicalTerms.length > 0;
        lex = await engine.search(
          entity ? direct.lexicalTerms : tokens,
          entity,
        );
        if (
          !exact &&
          entity &&
          ![...lex.keys()].some((id) => index.lookup.has(id))
        ) {
          direct.lexicalTerms = [];
          lex = await engine.search(tokens, false);
        }
      }
      let base: Hit[];
      if (exact) {
        base = [...lex]
          .filter(([id]) => index.lookup.has(id))
          .map(([id, score]) => ({
            id,
            score,
            sortKey: index.rows[index.lookup.get(id)!].sortKey,
          }))
          .sort(compare);
      } else {
        await encode([text, ...direct.suppress]);
        base = rank(index, p, direct, vectors, text, lex, !!q.explain);
      }
      const reason = q.forceBridge
        ? "forced"
        : exact
          ? ""
          : trigger(text, base, index, words, info.hasLexicalText);
      const bridge = {
        triggered: false,
        reason: !compiler
          ? "no_compiler"
          : !base.length
            ? "empty"
            : reason || (exact ? "exact_lexical" : "clear"),
        fellBackToW1: false,
      };
      if (!compiler || !reason || !base.length)
        return {
          route: exact ? "exact_lexical" : "direct_spectrum",
          plan: direct,
          bridge,
          ...page(base, limit),
        };
      try {
        const context = snapshot(
          { ...info, hasLexicalText: lexicalOn },
          index,
          p,
          base,
          text,
          engine.text?.bind(engine),
        );
        bridge.triggered = true;
        const overlay = ground(
          text,
          await compiler.compile(text, context),
          context,
        );
        const plan: SpectrumPlan = {
          ...overlay,
          suppress: [...new Set([...direct.suppress, ...overlay.suppress])],
        };
        if (direct.lexicalTerms.length) {
          plan.lexicalTerms = direct.lexicalTerms;
          plan.mediaBias = overlay.mediaBias = 0;
        }
        const literal = overlay.lexicalTerms.length
          ? await engine.search(overlay.lexicalTerms, true)
          : new Map<string, number>();
        await encode([
          ...overlay.anchors,
          ...overlay.gradients,
          ...overlay.suppress,
        ]);
        const hits = refine(
          index,
          p,
          base,
          overlay,
          context.candidates,
          vectors,
          literal,
          !!q.explain,
        );
        bridge.fellBackToW1 = hits.every(
          (h, i) => h.score === base[i].score && h.id === base[i].id,
        );
        return {
          route: "compiled_spectrum",
          plan,
          bridge,
          ...page(hits, limit),
        };
      } catch {
        bridge.fellBackToW1 = true;
        return {
          route: "fallback_direct",
          plan: direct,
          bridge,
          ...page(base, limit),
        };
      }
    },
  };
}
