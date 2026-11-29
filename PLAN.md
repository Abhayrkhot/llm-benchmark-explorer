# LLM Benchmark Explorer: plan

Resume entry "Interactive LLM Research Benchmark Explorer" (React, TypeScript, vLLM, SGLang, PyTorch,
Plotly). The goal is a production-grade system whose bullets are written from what it measures.

## 1. Targets

| Original bullet | Target | How it is measured |
|---|---|---|
| Explorer renders 100K metric records within 200 ms | 1M real per-request records loaded in the browser; 100K-record views render in under 200 ms | Playwright reads `performance.measure` marks (fetch, decode, query, plot) in CI on every push; the same suite runs in a GPU-backed browser for the reported number |
| Inference harness across vLLM and SGLang, baseline latency down 38% | median E2E latency reduction of at least 38% across serving scenarios, with confidence intervals | baseline is engine defaults (BF16, TP=1); tuned is the best configuration from a recorded search at the same offered load; every searched configuration is kept |
| Distributed PyTorch training metrics, 4 A100s, scaling efficiency, 133K tokens/s | import the measured distributed-llm-training records (1-2 H200s, Qwen2.5 0.5B to 72B, DDP / FSDP2 / FSDP1) | user decision 2026-11-28: reuse existing results, no new training runs; the bullet is reworded to the measured numbers (for example 144K tokens/s, 0.5B DDP on 2 H200s, 96.7-97.3% scaling) |
| Interactive reports, executable configurations, 20 serving scenarios | 20 serving scenarios (model x workload x hardware x engine); every published configuration is executed in CI against a fake engine | report figures query the same dataset as the explorer; each has a Reproduce block with the scenario file, its hash and the command |

## 2. Results reused, not rerun

- **llmbench H200 campaign** (repo LLM-inference-benchmark-suite, branch prod-grade): 140 runs with
  per-request records. vLLM 0.34.0 and SGLang 0.5.23, Qwen2.5-7B-Instruct, BF16 and FP8, rate sweeps,
  capacity searches, a 2,000-request burst, Mooncake prefix-cache replay, 5 repeats, cross-validation
  against `vllm bench serve`. The raw files were copied from Explorer /scratch (purged monthly) to the
  box at `~/bexdata/llmbench-explorer/results` on 2026-11-28.
- **distributed-llm-training**: `results/{train,sweep,smoke_train,bench,profile,nccl_bw,eval}` in the
  box repo (schema_version 1 JSON with config, environment, hardware, per-step metrics).

New GPU time goes only to serving scenarios and tuning configurations that have not been measured.

## 3. Architecture

```mermaid
flowchart LR
  subgraph sources[Sources]
    S1[scenario YAML] --> H[benchx run]
    H -->|launch, health, warmup| E[(vLLM / SGLang / fake engine)]
    H -->|load| L[llmbench pinned]
    L --> R1[results/serving]
    D1[llmbench H200 records] --> I[benchx import]
    D2[distributed-llm-training records] --> I
    I --> R1
    I --> R2[results/training]
  end
  R1 --> B[benchx build]
  R2 --> B
  B --> A[dataset: manifest.json + Arrow IPC partitions + facts.json]
  A --> W[web worker: decode + columnar queries]
  W --> UI[React + Plotly explorer]
  A --> RP[MDX reports]
  A --> MD[README numbers]
```

- `src/benchx` (Python 3.12): data contracts, scenario specs, engine adapters, run targets
  (fake, docker, apptainer on Slurm), environment fingerprinting, importers, dataset builder, statistics,
  README and facts generation.
- `web/` (Vite, React, TypeScript, Plotly): explorer, reports, worker query engine, perf instrumentation,
  Playwright tests.
- `scenarios/`: one YAML per serving scenario with named variants (baseline, tuned candidates).
- `results/`: immutable raw results. Summaries are JSON; per-request records are compact Parquet.
- `schema/`: JSON Schema generated from the Pydantic models, and the TypeScript types generated from it.

## 4. Engineering decisions

Each gets a short ADR in `docs/adr/`.

1. **Reuse llmbench as the load generator.** It already has open-loop arrivals, coordinated-omission
   handling, multi-process clients with measured client overhead, and bootstrap comparisons. benchx owns
   orchestration: engine lifecycle, configuration, provenance and data. It is pinned by commit SHA.
2. **One data contract.** Pydantic v2 models are the source; `schema/*.json` and `web/src/gen/*.ts` are
   generated from them, and CI fails on drift. Every record carries `schema_version`.
3. **Raw and derived data are separate.** `results/` is append-only and reviewed. The browser dataset is
   a deterministic build product (`benchx build`), never committed, rebuilt in CI and deployed.
4. **Arrow IPC in a Web Worker.** Columns arrive as gzip-compressed Arrow IPC, are decompressed with the
   browser's DecompressionStream and decoded zero-copy in a worker, then queried with typed arrays.
   Results return as transferable buffers. Rejected: JSON (parse time and memory), DuckDB-WASM (several
   MB of WASM and a cold start that alone exceeds the render budget), Parquet in the browser (WASM size
   or slow pure-JS decode).
5. **Plotly partial bundle with WebGL.** Only the trace types used are registered (`plotly.js/lib/core`
   plus scatter, scattergl, bar, heatmap, box). Point clouds above 10K points use `scattergl`;
   distributions are aggregated in the worker and sent as small series. Plotly is driven with
   `Plotly.react` from a small hook instead of the unmaintained `react-plotly.js` wrapper.
6. **The URL is the state.** Every view is a validated (zod) set of search params, so links in reports,
   the README and the browser history all reproduce a view exactly.
7. **Performance is a tested contract.** The app records `performance.measure` spans for fetch, decode,
   query and plot. Playwright asserts budgets in CI; headless software-WebGL numbers are reported
   separately from GPU-browser numbers.
8. **Executable configurations are tested.** CI runs every scenario variant end to end against the
   llmbench fake engine at a tiny scale, so a published configuration cannot silently rot.
9. **No hand-typed numbers.** README tables and report prose come from `facts.json`, generated from
   results; CI runs the generator with `--check`.
10. **Dependency hygiene.** Exact pins and lockfiles (`uv.lock`, `package-lock.json`), chosen with a
    14-day minimum release age; Dependabot configured with the same cooldown.
11. **Statistics.** Percentiles carry distribution-free 95% intervals; comparisons use bootstrap
    intervals on the difference; the headline cross-scenario reduction reports its interval and the
    per-scenario values.

## 5. Phases

Each phase ends with a commit and push (box git is canonical; `~/bin/bex` syncs the Mac mirror).

- **P0 Scaffold.** Repo, dev container, CI (Python lint/type/test, web lint/type/test/build), contracts
  and codegen with a drift check, ADRs 1-11, wrapper scripts.
- **P1 Importers and dataset.** llmbench and distributed-llm-training importers into canonical records;
  compact per-request Parquet; `benchx build` producing manifest + Arrow partitions + facts; golden tests
  that recompute llmbench's own summary percentiles from imported records.
- **P2 Harness.** Scenario spec with variants, resolution and hashing; vLLM, SGLang and fake engine
  adapters; fake, docker and apptainer/Slurm targets; environment fingerprint; `benchx run` end to end on
  the fake engine in CI for every scenario.
- **P3 GPU campaign.** New serving scenarios on Explorer (H200 and A100) to reach 20, each with a
  baseline and a recorded tuning search (FP8, speculative decoding, chunked prefill and batching
  budgets, prefix caching where the workload shares prefixes). Runs in the background while P4 proceeds.
- **P4 Explorer.** Runs table (virtualized), serving views (latency vs load with intervals, latency
  distributions, per-request scatter, telemetry, A/B compare), training views (scaling efficiency,
  tokens/s, step-time breakdown, memory, loss), URL state, perf HUD, Playwright perf gate.
- **P5 Reports and publishing.** MDX reports with live figures and Reproduce blocks, generated README,
  GitHub Pages deployment.
- **P6 Hardening.** Independent code review, accessibility pass, limitations section, final bullet text,
  memory update.

## 6. Definition of done

- [ ] CI green: lint, types, unit and integration tests, contract drift, scenario execution on the fake
      engine, README `--check`, Playwright functional and performance tests, Pages deploy.
- [ ] Explorer live on GitHub Pages with at least 1M per-request records and both serving and training
      views; perf numbers in the README come from the CI and GPU-browser measurements.
- [ ] 20 serving scenarios with baseline and tuned results, interval-backed latency reduction.
- [ ] Training views built from the imported distributed-llm-training records.
- [ ] Every README and report number traceable to a file in `results/`.
- [ ] Final bullets written from the measured numbers.

## 7. Risks

- Explorer GPU queues (H200 and A100 are shared with the user's other projects; never cancel their jobs).
- Engine versions differ in flag names and speculative-decoding support; adapters are tested per version.
- Headless CI uses software WebGL, so CI budgets are looser than the GPU-browser numbers.
- `/scratch` is purged monthly; raw imports are copied to the box before processing.
