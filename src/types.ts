export interface MediaRef {
  kind: "image" | "video";
  path: string;
}
export interface DocumentRecord {
  id: string;
  text?: string;
  media?: MediaRef[];
  sortKey?: number;
}
export interface IndexProfile {
  dim: number;
  embedding_space: string;
  num_concepts: number;
  projection_sha256: string;
  doc_count: number;
}
export interface SearchQuery {
  text: string;
  limit?: number;
  explain?: boolean;
  forceBridge?: boolean;
  mode?: "keyword" | "semantic";
  suppress?: string[];
}
export interface SpectrumPlan {
  anchors: string[];
  gradients: string[];
  suppress: string[];
  lexicalTerms: string[];
  mediaBias: number;
  candidateJudgments?: Record<string, number>;
}
export type Route =
  "exact_lexical" | "direct_spectrum" | "compiled_spectrum" | "fallback_direct";
export type Axis = "anchor" | "gradient" | "suppress";
export interface HitExplanation {
  anchor: number;
  gradient: number;
  suppress: number;
  dense: number;
  lexical: number;
  topConcepts: {
    axis: Axis;
    id: number;
    label: string;
    docScore: number;
    contribution: number;
  }[];
}
export interface Hit {
  id: string;
  score: number;
  sortKey: number;
  explain?: HitExplanation;
}
export interface IndexManifest {
  docCount: number;
  hasDense: boolean;
  denseDim: number;
  hasUce: boolean;
  conceptCount: number;
  blockedConceptIds: number[];
  hasLexicalText: boolean;
  lexicalDocCount: number;
  lexicalCoverageRatio: number;
}
export interface BridgeContext {
  manifest: IndexManifest;
  candidates: { tag: string; concepts: string[]; excerpt?: string }[];
}
export interface SearchResult {
  bridge: { triggered: boolean; reason: string; fellBackToW1: boolean };
  route: Route;
  plan: SpectrumPlan;
  hits: Hit[];
  total: number;
}
export interface LexicalEngine {
  search(
    terms: string[],
    all: boolean,
  ): Map<string, number> | Promise<Map<string, number>>;
  indexedIds?(): Iterable<string>;
  text?(id: string): string;
  close?(): void;
}
export type QueryEmbedder = (
  texts: string[],
) => Promise<Array<number[] | Float32Array>>;
export interface QueryCompiler {
  compile(text: string, context?: BridgeContext): Promise<SpectrumPlan>;
}
