import type { SearchQuery, SpectrumPlan } from "./types.js";
export function conceptWords(labels: string[], blocked = new Set<number>()) {
  const common = new Set<string>(),
    shared = new Set<string>(),
    seen = new Set<string>(),
    forms = new Map<string, string>();
  labels.forEach((label, id) => {
    if (blocked.has(id)) return;
    const words = new Set<string>();
    for (const token of label.match(
      /(?<![\p{L}\p{N}])[A-Z]?[a-z]+(?![\p{L}\p{N}])/gu,
    ) ?? []) {
      const word = token.toLowerCase(),
        stem = word.replace(/s$/, "");
      forms.set(word, stem);
      words.add(word);
      if (word === token) common.add(stem);
    }
    for (const word of words) {
      const stem = forms.get(word)!;
      if (
        seen.has(stem) ||
        (word.length > 5 &&
          [...words].some(
            (other) => other !== word && other.startsWith(word.slice(0, -1)),
          ))
      )
        shared.add(stem);
      seen.add(stem);
    }
  });
  return new Set(
    [...forms]
      .filter(([, s]) => common.has(s) && shared.has(s))
      .map(([w]) => w),
  );
}
export function route(q: SearchQuery, words: Set<string>) {
  const text = q.text.trim().toLowerCase(),
    tokens = text.split(/\s+/);
  const unknown = (t: string) => /^[a-z]+$/.test(t) && !words.has(t);
  const exact =
    q.mode === "keyword" ||
    (q.mode !== "semantic" &&
      (unknown(text) ||
        /^(?:[@#]\S+|[a-z]*\d+\w*|[a-z]+(?:-[\w]+)+|[a-z]+(?:\+\+|#)|\S+[_.:]\S+|".+"|「.+」|“.+”|[0-9a-f]{7,64})$/u.test(
          text,
        )));
  const mixed =
    (tokens.length > 1 && tokens.length <= 3) || /\p{Script=Han}/u.test(text);
  const entities =
    !exact && mixed && q.mode !== "semantic"
      ? tokens.filter((t) => t.length > 1 && unknown(t)).slice(0, 1)
      : [];
  const plan: SpectrumPlan = {
    anchors: exact ? [] : [q.text.trim()],
    gradients: [],
    suppress: q.suppress ?? [],
    lexicalTerms: exact ? [text.replace(/^["“「]|["”」]$/g, "")] : entities,
    mediaBias: 0,
  };
  return { exact, plan, tokens };
}
