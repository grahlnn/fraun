# fraun

Search text, images, and video with results you can explain, concepts you can exclude, and identifiers you can match exactly.

- **Opaque scores → named concepts.** Set `explain: true` to see which concepts contributed to a match alongside its similarity score.
- **Negation blindness → real suppression.** With the optional compiler, “sunset without people” can penalize matches that contain people. Compiled reached **3.6×** FP32 Dense's strict pair accuracy on NevIR.
- **Rare terms drift → exact entity matching.** Look up identifiers such as `JEPA` or `DuckDB` in indexed text to keep matches grounded in the term you asked for.
- **Bulky FP32 vectors → about 2.5× smaller base indexes.** One compact file stores 8-bit vectors and a sparse concept index. Direct matched FP32 Dense at recall@10 on SciFact and edged ahead on captionless Flickr30k.

![Side-by-side comparison: Standard dense vector search vs fraun](assets/comparison.png)

## Benchmarks

Direct ranks without a language model. Compiled starts from Direct and can call a local model when the query or its top results warrant a second look.

### BEIR SciFact · 5,183 abstracts, 300 test queries

| System | NDCG@10 | Recall@10 | Base index | p50 |
| --- | ---: | ---: | ---: | ---: |
| BM25 (FTS5) | 0.657 | 79.2% | — | 15.8 ms |
| Hybrid RRF | 0.758 | 87.1% | — | 72.5 ms |
| FP32 Dense | 0.862 | 94.4% | 15.9 MB | 55.8 ms |
| **fraun Direct** | **0.874** | **94.4%** | **6.2 MB** | 92.6 ms |
| fraun Compiled | 0.848 | 93.4% | 6.2 MB | 96.7 ms (includes embedding · 72% skip the compiler · end-to-end p95 below) |

The fraun base index occupies **39%** of the FP32 matrix size. Compiled skipped the model on **72%** of queries.

### NevIR · 300 matched passage pairs

Strict pair accuracy requires the system to rank the right passage first for both queries in a pair.

| System | Strict pair accuracy | NDCG@2 |
| --- | ---: | ---: |
| BM25 (FTS5) | 4.7% | 0.811 |
| Hybrid RRF | 0.3% | 0.820 |
| FP32 Dense | 13.0% | 0.829 |
| fraun Direct | 12.7% | 0.827 |
| **fraun Compiled** | **47.3%** | **0.890** |

Compiled returned zero empty results and made one local 4B model call per trigger.

### Captionless Flickr30k · 300 matched queries / full 1,000 test queries

The index contains images and zero searchable text. Captions serve as queries.

| System | Matched R@1 / R@5 / R@10 | Full R@1 / R@5 / R@10 | Base index | Matched p50 |
| --- | --- | --- | ---: | ---: |
| BM25 (FTS5) | 0.0% / 0.0% / 0.0% | 0.0% / 0.0% / 0.0% | — | 0.2 ms |
| Hybrid RRF | 81.3% / 94.3% / 97.7% | 82.7% / 95.4% / 97.6% | — | 54.5 ms |
| FP32 Dense | 81.3% / 94.3% / 97.7% | 82.7% / 95.4% / 97.6% | 3.1 MB | 54.1 ms |
| **fraun Direct** | **79.0% / 94.7% / 98.0%** | **80.9% / 95.3% / 97.7%** | **1.3 MB** | 59.1 ms |
| **fraun Compiled** | **79.0% / 94.7% / 98.0%** | — | 1.3 MB | 59.4 ms |

The fraun base index occupies **42%** of the FP32 matrix size. Compiled detected the absence of searchable text and skipped the model on **97.7%** of matched queries. FP32 Dense led at rank one.

The vector systems shared EmbeddingGemma-2 (`unsloth/embeddinggemma-2`) on one RTX 4090. Both fraun modes used `klpeng/uce-gemma`. Compiled used a local 4B Qwen3 on a second RTX 4090.

Direct is the faster fraun mode and led on SciFact. The compiler adds roughly **600–1,000 ms** when triggered, with the clearest gain on negation. Sizes cover the FP32 vector matrix or fraun base file. The shared projection and SQLite text database add to the on-disk footprint.

## Five-minute quickstart

Run the commands from a clone of this repository in a POSIX shell. Use Python 3.11+ and Bun. Allow extra time for the first run to download model weights. The encoder uses CUDA when available and can run on CPU.

### 1. Install the Python encoder and build the TypeScript package

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
bun install
bun run build
```

To install the TypeScript package in another app, run `npm pack` here, then run `bun add` with the path to the generated archive in your app.

### 2. Build an index

```sh
cat > docs.jsonl <<'EOF'
{"id":"coast","text":"A quiet sunset over the ocean beside a rocky coastline."}
{"id":"boardwalk","text":"Tourists crowd the boardwalk to watch the sunset."}
EOF
fraun export-uce ./index
fraun build ./index docs.jsonl
```

Each line has a unique string `id`. To index an image, add `"media":[{"kind":"image","path":"sunset.png"}]` to a record and put the file in the working directory. Omit `text` for captionless search. Use `"kind":"video"` for video files and install FFmpeg and ffprobe first.

### 3. Start the query embedding server

```sh
fraun embed-server
```

Leave it running. It prints the loopback URL for the next step.

### 4. Search from TypeScript

Save this as `search.ts` in the checkout. In a second terminal, run `bun search.ts` followed by the URL printed in step 3.

```ts
import { createFraun, HttpQueryEmbedder } from "fraun";

const url = process.argv[2];
if (!url) throw new Error("Pass the URL printed by fraun embed-server");

const search = createFraun({ folder: "./index", embedder: HttpQueryEmbedder(url) });
try {
  const result = await search.search({
    text: "sunset over the ocean",
    suppress: ["crowds"],
    explain: true,
  });
  const hit = result.hits[0];
  if (hit) {
    console.log("id", hit.id);
    console.log("score", hit.score.toFixed(3));
    console.log("concepts");
    for (const { label } of hit.explain?.topConcepts.slice(0, 2) ?? []) {
      console.log(" ", label);
    }
  }
} finally {
  search.close();
}
```

Example output from the two sample records.

```text
id coast
score 0.827
concepts
  Sea and maritime-related content
  Geographic mentions or questions about oceans
```

## How search works

| Term | What it means |
| --- | --- |
| **Concept lines (UCE)** | The Universal Concept Encoder reads an embedding and picks out a small set of named features that can explain or penalize a match. |
| **Anchors, gradients, and exclusions** | Anchors are the core ideas to match, gradients add nuance, and exclusions lower scores through `suppress`. |
| **Compiler** | An optional small OpenAI-compatible model translates tricky queries into those three signals and can return soft `literalTerms` boosts for exact terms. |
| **IndexManifest** | The index describes its own contents, including searchable text coverage, so a captionless index skips text filters and candidate-by-candidate text judgments. |
| **Closed-loop bridge** | The compiler can inspect up to six leading candidates when it detects negation, a short ambiguous concept, or a close race between similar text results. |

```text
Query + IndexManifest
  -> Fast Path (Direct)
  -> [Optional] Closed-Loop Bridge on up to six candidates
  -> Ranked Hits
  -> Explain when requested
```

### Search modes

- **Direct.** The default for general queries. It ranks quantized vector matches using named concepts and available text evidence. Set `suppress: ["people"]` to apply an explicit penalty without a compiler.
- **Compiled.** Starts with Direct and can turn phrasing such as `without people` or `exclude people` into a penalty. Grounded signals can adjust scores across the corpus. Candidate-specific judgments reorder only the slots earned by the inspected results. The Direct ranking is available as a fallback.
- **Exact entity isolation.** With searchable text, standalone unknown terms and identifier patterns can route to case-insensitive exact lookup. Short mixed queries can keep a matching entity as a filter. Use `mode: "keyword"` to request exact lookup or `mode: "semantic"` to bypass it.

## Development and licenses

Run `bun run typecheck`, `bun test`, `bun run build`, and `python -m pytest` after installing the package and pytest. The tests use synthetic vectors and require no model downloads.

Fraun uses the [MIT + No Capture License (MITNC-1.1)](LICENSE). The model weights are distributed separately. [MITNC upstream](https://github.com/the-shop/mitnc) · [EmbeddingGemma-2](https://huggingface.co/unsloth/embeddinggemma-2) · [UCE-Gemma](https://huggingface.co/klpeng/uce-gemma)

<details>
<summary>Connecting an Optional Local LLM Compiler (OpenAI-compatible / llama.cpp)</summary>

Set `COMPILER_URL` to the server's OpenAI-compatible API base and `COMPILER_MODEL` to the served model name. The endpoint must accept structured JSON-schema responses to chat completions. The llama.cpp benchmark setup used `--flash-attn off`.

```ts
import { createFraun, HttpQueryEmbedder, OpenAICompiler } from "fraun";

const search = createFraun({
  folder: "./index",
  embedder: HttpQueryEmbedder(process.env.FRAUN_URL!),
  compiler: new OpenAICompiler({
    baseURL: process.env.COMPILER_URL!,
    model: process.env.COMPILER_MODEL!,
  }),
});
```

Set `FRAUN_URL` to the encoder's printed URL. Use `forceBridge: true` on a query to exercise the compiler. Inspect `result.bridge` for the trigger and fallback status. Timeouts and invalid replies return the Direct ranking.

For a text index, the compiler receives the query and temporary candidate tags, concept labels, and short excerpts. Use an endpoint you trust with those excerpts. With a captionless index, the built-in compiler sends only the query and accepts corpus-wide concept signals.

</details>

<details>
<summary>Advanced Indexing Options (Blocked Concepts, Semantic Interval, Incremental Updates &amp; Compaction)</summary>

If a broad feature adds noise to explanations, use `--blocked-concept-ids ID [ID ...]` with `fraun export-uce` to mask selected concept IDs. fraun masks only the IDs you supply. In `klpeng/uce-gemma`, the zero-based concepts #2222 (“Intuition and intuitive explanations, especially in mathematics”) and #3760 (“Requests for mathematical explanations and problem solving”) are text-trained linear probes that act as false-positive hubs on non-math multimodal inputs, distorting concept scores and `explain` labels. Masking them removes projection noise without filtering content.

The semantic interval selects which slice of the projection's labeled features is available. The model metadata supplies the default. Narrow it with `--semantic-range START END` using an inclusive start and exclusive end. Set `--int8` to quantize the projection weights instead of using their default FP16 storage. Rebuild after changing the projection.

For offline weights, pass a local projection snapshot with `--source` to `export-uce` and an encoder snapshot with `--model` to `build`, `append`, or `embed-server`. Use the same encoder for building and querying. To select CPU explicitly, use `--devices cpu` for indexing and `--device cpu` for serving.

```sh
fraun append ./index changes.jsonl
fraun append ./index --delete boardwalk
```

Append inserts or replaces records by ID. Python callers can pass iterables to `fraun.builder.build(folder, documents)` and `fraun.builder.append(folder, documents, delete=ids)`.

Keep a single writer and serialize updates, reloads, and compaction. Call `search.reload()` after updating on disk and `await search.compact()` to fold the delta log into the base file. Keep the index directory together.

</details>

<details>
<summary>Customizing Embedder &amp; LexicalEngine Adapters</summary>

- **`QueryEmbedder`** is an async function that takes `string[]` and returns one `number[]` or `Float32Array` per string. Use 768-dimensional vectors in the index's embedding space.
- **`LexicalEngine`** implements `search(terms, all)` and returns a map of document IDs to scores, directly or via a promise. `all` requests every term. Implement `indexedIds()` for text coverage and `text(id)` for excerpts. When `indexedIds()` is omitted, the adapter is treated as covering every document. An optional `close()` releases resources.

Pass the adapters as `embedder` and `lexical` to `createFraun`. Call `search.manifest()` to inspect document count, vector dimensions, available concepts, and text coverage.

</details>

<details>
<summary>Binary Index Format &amp; On-Disk Layout (FRNP01 / FRNI01 / FRND01)</summary>

| Magic header | File layout |
| --- | --- |
| `FRNP01` | Projection metadata and weights, with a SHA-256 checksum and a digest for the companion labels. |
| `FRNI01` | IDs, row metadata, Int8 dense vectors with per-row scales, and sparse concept weights grouped by concept in compressed sparse column (CSC) form. The file has a SHA-256 checksum. |
| `FRND01` | Append-only updates and deletions tied to the projection digest, with a CRC32 per delta record. Reload can trim a torn tail. |

SQLite FTS5 stores searchable text and commits separately. If a crash interrupts an update across the two stores, rebuild from the source records.

</details>

<details>
<summary>Benchmark Setup &amp; Reproducibility Notes</summary>

- **SciFact.** Index titles and abstracts from `BeIR/scifact` at `b3b5335604bf5ee3c4447671af975ea25143d4f5`. Select and score claims using test judgments from `BeIR/scifact-qrels` at `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029`. [Corpus and claims](https://huggingface.co/datasets/BeIR/scifact) · [Test judgments](https://huggingface.co/datasets/BeIR/scifact-qrels)
- **NevIR.** Use the first 300 pairs in the test file from `orionweller/NevIR` at `6263585072ce3b435ed09658613553fbf4e74184`. Both queries see the same two passages. Ties fail strict pair accuracy and receive average rank utility for NDCG. [Dataset](https://huggingface.co/datasets/orionweller/NevIR)
- **Flickr30k.** Use the 1,000 Karpathy test rows in file order from `nlphuji/flickr30k` at `2b239befc81b6e3f035ce6bd52f5f4d60f5625f7`. Index only the images and query with each first human caption. The matched comparison uses the first 300 queries against that same index. [Dataset](https://huggingface.co/datasets/nlphuji/flickr30k)

NDCG rewards placing relevant items higher. SciFact recall counts the share of judged relevant documents retrieved in the top ten. Flickr30k recall counts how often the paired image appears in the top *k*. Hybrid RRF combines BM25 and dense ranks using reciprocal rank fusion with a rank constant of 60.

The encoder snapshot was `c8f89cc7ecb4ba5122cd15fdd487422b2b487daf`. The UCE snapshot was `250b1e7efac4fc1ff47532fa998bb753738daa73`, using the FP16 semantic projection from `klpeng/uce-gemma` with zero-based concept IDs 2222 and 3760 masked via `--blocked-concept-ids`. These text-trained linear probes act as false-positive hubs on non-math multimodal inputs, so masking them reduces noise in concept scores and `explain` labels. The compiler used Huihui-Qwen3-4B-Instruct-2507-abliterated Q4_K_M.

Latency includes per-query work and excludes setup, model loading, and per-pair index preparation. Each cell is p50 / p95 in milliseconds. The middle column includes ranking and embedding. The last column also includes compiler time where applicable.

| Slice and mode | Ranking | With embedding | End to end |
| --- | ---: | ---: | ---: |
| SciFact Direct | 39.27 / 47.34 | 92.60 / 108.29 | 92.60 / 108.29 |
| SciFact Compiled | 40.83 / 171.28 | 96.67 / 276.54 | 96.67 / 1,222.71 |
| NevIR Direct | 19.45 / 21.20 | 72.38 / 90.85 | 72.38 / 90.85 |
| NevIR Compiled | 95.35 / 101.64 | 197.52 / 232.32 | 785.93 / 927.36 |
| Flickr30k Direct | 20.15 / 22.94 | 59.09 / 95.07 | 59.09 / 95.07 |
| Flickr30k Compiled | 20.27 / 23.28 | 59.40 / 96.22 | 59.40 / 96.22 |

</details>
