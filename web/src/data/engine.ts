/**
 * The dataset query engine. It runs inside a Web Worker (see worker.ts) but is plain TypeScript,
 * so tests drive it directly in Node.
 *
 * Every table's rows are clustered by run and each run carries its [start, end) row range, so a
 * run's values are a zero-copy `subarray` of a column. Columns load lazily, once, on first use;
 * a view only downloads the columns it draws. Results are freshly allocated typed arrays the
 * worker can transfer to the main thread without copying.
 */
import type { CapacitySearch } from "../gen/capacity";
import type { RunRecord } from "../gen/run";
import type { RequestsColumn, StepsColumn, TableName } from "../gen/tables";
import {
  decodeColumn,
  fetchBytes,
  fetchJson,
  httpFetcher,
  type Fetcher,
  type TypedArray,
} from "./decode";
import {
  bootstrapChange,
  ecdf,
  finiteSlice,
  histogram2d,
  sortInPlace,
  summarize,
  type BootstrapDiff,
  type Summary,
} from "./stats";

export interface FileEntry {
  path: string;
  bytes: number;
  sha256: string;
}

export interface Manifest {
  format: number;
  schema_version: number;
  version: string;
  studies: string[];
  counts: Record<string, number>;
  files: { runs: FileEntry; capacity: FileEntry; scaling: FileEntry; scenarios: FileEntry };
  tables: Partial<
    Record<TableName, { study: string; rows: number; columns: Record<string, FileEntry> }[]>
  >;
}

export type RunDoc = RunRecord & { rows: Partial<Record<TableName, [number, number]>> };

export interface ScalingPair {
  experiment: string;
  model: string;
  entry: string;
  backend: string;
  gpus: number;
  tokens_per_s: number;
  base_entry: string | null;
  base_tokens_per_s: number | null;
  efficiency: number | null;
  base_backend: string | null;
  repeats: number;
  base_repeats: number;
  run_ids: string[];
  base_run_ids: string[];
  mfu: number | null;
}

/** Wall time spent by one query, split by phase (milliseconds). */
export interface Timing {
  fetchMs: number;
  decodeMs: number;
  queryMs: number;
  bytes: number;
}

export interface ScenarioDoc {
  id: string;
  title: string;
  description: string;
  hardware: { gpu: string; count: number };
  model: { id: string; revision: string };
  engine: { name: string; version: string; args: Record<string, unknown> };
  workload: Record<string, unknown> & { dataset: string; backend: string };
  load: { rates: (number | null)[]; time_scales: number[] } & Record<string, unknown>;
  protocol: { slo: string; slo_constraints: string[]; metric: string; headline: boolean };
  variants: Record<
    string,
    { description: string; engine_args: Record<string, unknown>; gpus: number | null }
  >;
  results: string | null;
  yaml: string;
  hashes: Record<string, string>;
}

export interface InitResult {
  manifest: Manifest;
  runs: RunDoc[];
  capacity: CapacitySearch[];
  scaling: ScalingPair[];
  scenarios: ScenarioDoc[];
  timing: Timing;
}

export interface ScatterResult {
  x: Float32Array;
  y: Float32Array;
  /** index into the query's runIds for each point */
  series: Uint16Array;
  counts: number[];
  timing: Timing;
}

export interface DistributionResult {
  runs: { runId: string; summary: Summary; ecdf: { x: Float32Array; y: Float32Array } }[];
  timing: Timing;
}

export interface Histogram2dResult {
  counts: Uint32Array;
  nx: number;
  ny: number;
  xRange: [number, number];
  yRange: [number, number];
  total: number;
  timing: Timing;
}

export interface StepSeries {
  runId: string;
  step: Float32Array;
  y: Float32Array;
}

export interface TelemetryResult {
  engine: Record<string, Float32Array> | null;
  gpu: Record<string, Float32Array> | null;
  timing: Timing;
}

const now = () => performance.now();
const zero = (): Timing => ({ fetchMs: 0, decodeMs: 0, queryMs: 0, bytes: 0 });

export class DataEngine {
  private manifest: Manifest | null = null;
  private runs = new Map<string, RunDoc>();
  private columns = new Map<string, Promise<TypedArray>>();
  private readonly base: string;
  private readonly fetcher: Fetcher;

  constructor(base: string, fetcher: Fetcher = httpFetcher) {
    this.base = base.endsWith("/") ? base : `${base}/`;
    this.fetcher = fetcher;
  }

  async init(): Promise<InitResult> {
    const t = zero();
    const t0 = now();
    const manifest = await fetchJson<Manifest>(this.fetcher, `${this.base}manifest.json`);
    const [runs, capacity, scaling, scenarios] = await Promise.all([
      fetchJson<RunDoc[]>(this.fetcher, this.base + manifest.files.runs.path),
      fetchJson<CapacitySearch[]>(this.fetcher, this.base + manifest.files.capacity.path),
      fetchJson<ScalingPair[]>(this.fetcher, this.base + manifest.files.scaling.path),
      fetchJson<ScenarioDoc[]>(this.fetcher, this.base + manifest.files.scenarios.path),
    ]);
    this.manifest = manifest;
    this.runs = new Map(runs.map((r) => [r.run_id, r]));
    t.fetchMs = now() - t0;
    t.bytes = Object.values(manifest.files).reduce((a, f) => a + f.bytes, 0);
    return { manifest, runs, capacity, scaling, scenarios, timing: t };
  }

  private run(runId: string): RunDoc {
    const r = this.runs.get(runId);
    if (!r) throw new Error(`unknown run ${runId}`);
    return r;
  }

  /** A whole column of one study's table, loaded once. */
  private column(table: TableName, study: string, name: string, t: Timing): Promise<TypedArray> {
    const key = `${study}/${table}/${name}`;
    let p = this.columns.get(key);
    if (!p) {
      const part = this.manifest?.tables[table]?.find((x) => x.study === study);
      const file = part?.columns[name];
      if (!file) return Promise.reject(new Error(`no column ${key}`));
      p = (async () => {
        const t0 = now();
        const bytes = await fetchBytes(this.fetcher, this.base + file.path);
        const t1 = now();
        const col = decodeColumn(bytes);
        t.fetchMs += t1 - t0;
        t.decodeMs += now() - t1;
        t.bytes += file.bytes;
        return col;
      })();
      p.catch(() => this.columns.delete(key));
      this.columns.set(key, p);
    }
    return p;
  }

  /** The rows of `runId` in `table`: a column and the run's [start, end) range in it. */
  private async slice(
    runId: string,
    table: TableName,
    name: string,
    t: Timing,
  ): Promise<{ col: TypedArray; a: number; b: number } | null> {
    const r = this.run(runId);
    const rows = r.rows[table];
    if (!rows) return null;
    const col = await this.column(table, r.study, name, t);
    return { col, a: rows[0], b: rows[1] };
  }

  /** Every successful request of the runs as (x, y) points, for a WebGL scatter. */
  async scatter(runIds: string[], x: RequestsColumn, y: RequestsColumn): Promise<ScatterResult> {
    const t = zero();
    const parts = await Promise.all(
      runIds.map(async (id) => ({
        x: await this.slice(id, "requests", x, t),
        y: await this.slice(id, "requests", y, t),
        err: await this.slice(id, "requests", "error", t),
      })),
    );
    const t0 = now();
    let total = 0;
    for (const p of parts) if (p.x) total += p.x.b - p.x.a;
    const ox = new Float32Array(total);
    const oy = new Float32Array(total);
    const os = new Uint16Array(total);
    const counts: number[] = [];
    let n = 0;
    parts.forEach((p, s) => {
      const start = n;
      if (p.x && p.y && p.err) {
        const cx = p.x.col;
        const cy = p.y.col;
        const ce = p.err.col;
        for (let i = p.x.a; i < p.x.b; i++) {
          const vx = cx[i]!;
          const vy = cy[i]!;
          if (ce[i] === 0 && vx === vx && vy === vy) {
            ox[n] = vx;
            oy[n] = vy;
            os[n] = s;
            n++;
          }
        }
      }
      counts.push(n - start);
    });
    t.queryMs = now() - t0;
    return { x: ox.slice(0, n), y: oy.slice(0, n), series: os.slice(0, n), counts, timing: t };
  }

  /** Per-run summary (percentiles with CIs) and downsampled ECDF of a request metric. */
  async distributions(
    runIds: string[],
    metric: RequestsColumn,
    points = 256,
  ): Promise<DistributionResult> {
    const t = zero();
    const parts = await Promise.all(
      runIds.map(async (id) => ({
        id,
        v: await this.slice(id, "requests", metric, t),
        err: await this.slice(id, "requests", "error", t),
      })),
    );
    const t0 = now();
    const runs = parts.map(({ id, v, err }) => {
      const s =
        v && err
          ? sortInPlace(finiteSlice(v.col as Float32Array, v.a, v.b, err.col as Uint8Array))
          : new Float64Array(0);
      return { runId: id, summary: summarize(s), ecdf: ecdf(s, points) };
    });
    t.queryMs = now() - t0;
    return { runs, timing: t };
  }

  /** 2-D histogram of (x, y) over the runs' successful requests. */
  async histogram(
    runIds: string[],
    x: RequestsColumn,
    y: RequestsColumn,
    nx = 120,
    ny = 80,
    yQuantileCap = 0.995,
  ): Promise<Histogram2dResult> {
    const sc = await this.scatter(runIds, x, y);
    const t0 = now();
    const [x0, x1] = range(sc.x);
    const sorted = Float32Array.from(sc.y).sort();
    const y0 = sorted.length ? sorted[0]! : 0;
    const y1 = sorted.length ? sorted[Math.floor((sorted.length - 1) * yQuantileCap)]! : 1;
    const counts = histogram2d(sc.x, sc.y, nx, ny, [x0, x1], [y0, y1]);
    sc.timing.queryMs += now() - t0;
    return {
      counts,
      nx,
      ny,
      xRange: [x0, x1],
      yRange: [y0, y1],
      total: sc.x.length,
      timing: sc.timing,
    };
  }

  /** Bootstrap CIs of the relative change in percentiles of a metric between two runs. */
  async compare(
    baseline: string,
    candidate: string,
    metric: RequestsColumn,
    percentiles: number[],
    iterations = 2000,
  ): Promise<{ rows: (BootstrapDiff & { p: number })[]; timing: Timing }> {
    const t = zero();
    const get = async (id: string) => {
      const v = await this.slice(id, "requests", metric, t);
      const err = await this.slice(id, "requests", "error", t);
      return v && err
        ? finiteSlice(v.col as Float32Array, v.a, v.b, err.col as Uint8Array)
        : new Float64Array(0);
    };
    const [b, c] = await Promise.all([get(baseline), get(candidate)]);
    const t0 = now();
    const rows = percentiles.map((p, i) => ({ p, ...bootstrapChange(b, c, p, iterations, i + 1) }));
    t.queryMs = now() - t0;
    return { rows, timing: t };
  }

  /** Per-step series of a training metric for each run. */
  async steps(runIds: string[], y: StepsColumn): Promise<{ series: StepSeries[]; timing: Timing }> {
    const t = zero();
    const series: StepSeries[] = [];
    for (const id of runIds) {
      const s = await this.slice(id, "steps", "step", t);
      const v = await this.slice(id, "steps", y, t);
      if (!s || !v) continue;
      series.push({
        runId: id,
        step: Float32Array.from(s.col.subarray(s.a, s.b)),
        y: Float32Array.from(v.col.subarray(v.a, v.b)),
      });
    }
    return { series, timing: t };
  }

  /** Engine and GPU telemetry time series of one serving run. */
  async telemetry(runId: string): Promise<TelemetryResult> {
    const t = zero();
    const load = async (table: "engine_ts" | "gpu_ts", cols: string[]) => {
      const out: Record<string, Float32Array> = {};
      for (const c of cols) {
        const s = await this.slice(runId, table, c, t);
        if (!s) return null;
        out[c] = Float32Array.from(s.col.subarray(s.a, s.b));
      }
      return out;
    };
    const engine = await load("engine_ts", ["t_s", "running", "waiting", "kv_usage", "gen_tok_s"]);
    const gpu = await load("gpu_ts", ["t_s", "power_w", "util_pct"]);
    return { engine, gpu, timing: t };
  }
}

function range(x: Float32Array): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo <= hi ? [lo, hi === lo ? lo + 1 : hi] : [0, 1];
}
