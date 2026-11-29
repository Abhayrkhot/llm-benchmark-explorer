import type { Data } from "plotly.js";
import { useMemo, useState } from "react";
import { z } from "zod";
import { Plot } from "../charts/Plot";
import { dataWorker, useQuery } from "../data/client";
import { useDataset } from "../data/context";
import type { RunDoc, ScenarioDoc } from "../data/engine";
import { ENGINE_NAMES, METRICS, ms, num, pct, type Metric } from "../fmt";
import { span, type PerfEntry } from "../perf";
import { list, useUrlState } from "../state/url";
import { seriesColors, themeColors } from "../theme";
import { useThemeKey } from "../charts/Plot";
import { Reproduce } from "../components/Reproduce";

const Schema = z.object({
  s: z.string().optional(),
  m: z.enum(["ttft_ms", "tpot_ms", "e2e_ms"]).catch("e2e_ms").default("e2e_ms"),
  p: z.enum(["p50", "p90", "p99"]).catch("p50").default("p50"),
  rate: z.string().optional(),
  v: list(),
  rep: z.string().optional(),
  log: z.enum(["0", "1"]).catch("1").default("1"),
});

type Pctl = "p50" | "p90" | "p99";

/** Load-ladder runs of a scenario: sweep points (llmbench) or campaign points (benchx). */
function ladderRuns(runs: RunDoc[], scenario: string, repeat: string | undefined): RunDoc[] {
  return runs.filter(
    (r) =>
      r.scenario === scenario &&
      r.serving &&
      (r.experiment === "sweep" || r.experiment === "campaign" || r.experiment === "prefix") &&
      (r.experiment !== "campaign" || r.labels.repeat === repeat),
  );
}

function pointKey(r: RunDoc): string {
  return r.labels.speed ?? r.labels.rate ?? "?";
}

function pointOrder(k: string): number {
  if (k.endsWith("x")) return Number.parseFloat(k);
  return k === "inf" ? Infinity : Number.parseFloat(k);
}

export function ServingView() {
  const data = useDataset();
  const [st, set] = useUrlState(Schema);
  const scenarios = useMemo(
    () => [...data.scenarios.values()].filter((sc) => data.runs.some((r) => r.scenario === sc.id)),
    [data],
  );
  const sc: ScenarioDoc | undefined =
    data.scenarios.get(st.s ?? "") ?? scenarios.find((s) => s.protocol.headline) ?? scenarios[0];
  const repeats = useMemo(() => {
    const reps = new Set(
      data.runs
        .filter((r) => r.scenario === sc?.id && r.experiment === "campaign")
        .map((r) => r.labels.repeat ?? ""),
    );
    return [...reps].sort();
  }, [data, sc]);
  const rep = st.rep && repeats.includes(st.rep) ? st.rep : repeats[0];
  const runs = useMemo(() => (sc ? ladderRuns(data.runs, sc.id, rep) : []), [data, sc, rep]);
  const allVariants = useMemo(
    () => (sc ? Object.keys(sc.variants).filter((v) => runs.some((r) => r.variant === v)) : []),
    [sc, runs],
  );
  const shown = st.v.length ? allVariants.filter((v) => st.v.includes(v)) : allVariants;
  const colorOf = (v: string) => seriesColors()[allVariants.indexOf(v) % 8]!;
  const points = useMemo(
    () =>
      [...new Set(runs.map(pointKey))]
        .filter((k) => k !== "inf")
        .sort((a, b) => pointOrder(a) - pointOrder(b)),
    [runs],
  );
  const point =
    st.rate && points.includes(st.rate) ? st.rate : points[Math.floor((points.length - 1) / 2)];
  const atPoint = shown
    .map((v) => runs.find((r) => r.variant === v && pointKey(r) === point))
    .filter((r): r is RunDoc => !!r);

  if (!sc)
    return (
      <main>
        <p>No serving scenarios in this dataset.</p>
      </main>
    );
  const metric = st.m as Metric;
  const p = st.p as Pctl;

  return (
    <main>
      <div className="layout-side">
        <ScenarioList
          scenarios={scenarios}
          current={sc.id}
          onPick={(id) => set({ s: id, rate: undefined, v: [], rep: undefined }, { push: true })}
        />
        <div className="grid">
          <div>
            <h1>{sc.title}</h1>
            <p className="lede">{sc.description}</p>
            <div className="controls">
              <label>
                Metric
                <select value={st.m} onChange={(e) => set({ m: e.target.value as Metric })}>
                  {Object.entries(METRICS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Percentile
                <select value={st.p} onChange={(e) => set({ p: e.target.value as Pctl })}>
                  <option value="p50">p50</option>
                  <option value="p90">p90</option>
                  <option value="p99">p99</option>
                </select>
              </label>
              {repeats.length > 1 && (
                <label>
                  Repeat
                  <select value={rep} onChange={(e) => set({ rep: e.target.value })}>
                    {repeats.map((r) => (
                      <option key={r} value={r}>
                        {r === "1" ? "1 (selection)" : `${r} (held out)`}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label>
                <input
                  type="checkbox"
                  checked={st.log === "1"}
                  onChange={(e) => set({ log: e.target.checked ? "1" : "0" })}
                />
                Log scale
              </label>
            </div>
            <div className="chips" role="group" aria-label="Variants">
              {allVariants.map((v) => {
                const on = shown.includes(v);
                return (
                  <button
                    key={v}
                    className="chip"
                    aria-pressed={on}
                    title={sc.variants[v]?.description}
                    onClick={() => {
                      const next = on ? shown.filter((x) => x !== v) : [...shown, v];
                      set({ v: next.length === allVariants.length ? [] : next });
                    }}
                  >
                    <span
                      className="swatch"
                      style={{
                        background: on ? colorOf(v) : "transparent",
                        border: `1px solid ${colorOf(v)}`,
                      }}
                    />
                    {v}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <h2>
                {METRICS[metric]} {p} vs offered load
              </h2>
              <span className="sub">
                error bars: distribution-free 95% CI; click a point to inspect it
              </span>
            </div>
            <LoadCurve
              runs={runs}
              variants={shown}
              colorOf={colorOf}
              metric={metric}
              p={p}
              log={st.log === "1"}
              onPick={(k) => set({ rate: k })}
            />
          </div>

          <div className="controls">
            <label>
              Load point
              <select value={point} onChange={(e) => set({ rate: e.target.value })}>
                {points.map((k) => (
                  <option key={k} value={k}>
                    {k.endsWith("x") ? `${k} replay` : `${k} req/s`}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="grid cols-2">
            <div className="card">
              <div className="card-head">
                <h2>
                  Distribution at {point}
                  {point?.endsWith("x") ? "" : " req/s"}
                </h2>
              </div>
              <Distributions
                runs={atPoint}
                colorOf={colorOf}
                metric={metric}
                log={st.log === "1"}
              />
            </div>
            <div className="card">
              <div className="card-head">
                <h2>
                  Every request at {point}
                  {point?.endsWith("x") ? "" : " req/s"}
                </h2>
              </div>
              <RequestScatter
                runs={atPoint.slice(0, 3)}
                colorOf={colorOf}
                metric={metric}
                log={st.log === "1"}
                more={atPoint.length > 3}
              />
            </div>
          </div>
          <div className="card">
            <div className="card-head">
              <h2>
                Variants at {point}
                {point?.endsWith("x") ? "" : " req/s"}
              </h2>
              <span className="sub">
                change vs baseline: bootstrap 95% CI over requests (2,000 resamples)
              </span>
            </div>
            <VariantTable runs={atPoint} metric={metric} p={p} />
          </div>
          <Reproduce scenario={sc} />
        </div>
      </div>
    </main>
  );
}

function ScenarioList({
  scenarios,
  current,
  onPick,
}: {
  scenarios: ScenarioDoc[];
  current: string;
  onPick: (id: string) => void;
}) {
  const groups = new Map<string, ScenarioDoc[]>();
  for (const s of scenarios) {
    const g = `${s.model.id.split("/")[1]} · ${s.hardware.gpu}`;
    groups.set(g, [...(groups.get(g) ?? []), s]);
  }
  return (
    <nav className="sidelist card" aria-label="Scenarios">
      {[...groups.entries()].map(([g, items]) => (
        <div key={g}>
          <div className="group">{g}</div>
          {items.map((s) => (
            <button key={s.id} aria-current={s.id === current} onClick={() => onPick(s.id)}>
              {s.workload.dataset} · {ENGINE_NAMES[s.engine.name]}
            </button>
          ))}
        </div>
      ))}
    </nav>
  );
}

function LoadCurve(props: {
  runs: RunDoc[];
  variants: string[];
  colorOf: (v: string) => string;
  metric: Metric;
  p: Pctl;
  log: boolean;
  onPick: (k: string) => void;
}) {
  const { runs, variants, colorOf, metric, p, log, onPick } = props;
  const theme = useThemeKey();
  const traces = useMemo<Data[]>(() => {
    const ci = `ci95_${p}` as "ci95_p50" | "ci95_p90" | "ci95_p99";
    return variants.map((v) => {
      const pts = runs
        .filter((r) => r.variant === v && r.serving && pointKey(r) !== "inf")
        .sort((a, b) => pointOrder(pointKey(a)) - pointOrder(pointKey(b)));
      const dist = (r: RunDoc) => r.serving![metric];
      const y = pts.map((r) => dist(r)[p] ?? null);
      return {
        type: "scattergl",
        mode: "lines+markers",
        name: v,
        x: pts.map((r) => r.serving!.offered_rps ?? pointOrder(pointKey(r))),
        y,
        customdata: pts.map((r) => [pointKey(r), r.serving!.achieved_rps, r.serving!.ok]),
        error_y: {
          type: "data",
          symmetric: false,
          array: pts.map((r, i) => {
            const c = dist(r)[ci] as [number, number] | null | undefined;
            return c && y[i] != null ? c[1] - y[i]! : 0;
          }),
          arrayminus: pts.map((r, i) => {
            const c = dist(r)[ci] as [number, number] | null | undefined;
            return c && y[i] != null ? y[i]! - c[0] : 0;
          }),
          thickness: 1,
          width: 3,
          color: colorOf(v),
        },
        line: { width: 2, color: colorOf(v) },
        marker: { size: 8, color: colorOf(v), line: { width: 2, color: themeColors().surface } },
        hovertemplate: `${v}<br>offered %{customdata[0]} req/s (achieved %{customdata[1]:.1f})<br>${p} %{y:.1f} ms<br>%{customdata[2]} requests<extra></extra>`,
      } as Data;
    });
    // theme is a dependency so colors refresh on theme change
  }, [runs, variants, colorOf, metric, p, theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const layout = useMemo(
    () => ({
      xaxis: { title: { text: "offered load (req/s)" }, type: "log" as const },
      yaxis: {
        title: { text: `${metric.replace("_ms", "").toUpperCase()} ${p} (ms)` },
        type: log ? ("log" as const) : ("linear" as const),
      },
    }),
    [metric, p, log],
  );
  return (
    <Plot
      data={traces}
      layout={layout}
      onPointClick={(cd) => Array.isArray(cd) && typeof cd[0] === "string" && onPick(cd[0])}
      label={`${METRICS[metric]} ${p} against offered load per variant`}
    />
  );
}

function Distributions(props: {
  runs: RunDoc[];
  colorOf: (v: string) => string;
  metric: Metric;
  log: boolean;
}) {
  const { runs, colorOf, metric, log } = props;
  const ids = runs.map((r) => r.run_id);
  const key = `${ids.join("|")}:${metric}`;
  const q = useQuery(ids.length ? key : null, async () => {
    const start = performance.now();
    const res = await dataWorker().distributions(ids, metric, 256);
    return {
      ...res,
      variants: runs.map((r) => r.variant ?? ""),
      span: span(
        "serving:distributions",
        start,
        res.timing,
        res.runs.reduce((a, r) => a + r.summary.n, 0),
      ),
    };
  });
  const theme = useThemeKey();
  const traces = useMemo<Data[]>(() => {
    const res = q.data;
    if (!res) return [];
    return res.runs.map((d, i) => {
      const v = res.variants[i] ?? "";
      return {
        type: "scatter",
        mode: "lines",
        name: v,
        x: Array.from(d.ecdf.x),
        y: Array.from(d.ecdf.y),
        line: { width: 2, color: colorOf(v), shape: "hv" },
        hovertemplate: `${v}<br>%{x:.1f} ms<br>quantile %{y:.3f}<extra></extra>`,
      } as Data;
    });
  }, [q.data, colorOf, theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const layout = useMemo(
    () => ({
      xaxis: {
        title: { text: `${METRICS[metric]} (ms)` },
        type: log ? ("log" as const) : ("linear" as const),
      },
      yaxis: { title: { text: "fraction of requests" }, range: [0, 1.02] as [number, number] },
    }),
    [metric, log],
  );
  if (q.error) return <p className="error">{q.error.message}</p>;
  return (
    <Plot
      data={traces}
      layout={layout}
      span={q.data?.span ?? null}
      label="Empirical CDF of the metric per variant"
    />
  );
}

function RequestScatter(props: {
  runs: RunDoc[];
  colorOf: (v: string) => string;
  metric: Metric;
  log: boolean;
  more: boolean;
}) {
  const { runs, colorOf, metric, log, more } = props;
  const ids = runs.map((r) => r.run_id);
  const [perf, setPerf] = useState<PerfEntry | null>(null);
  const q = useQuery(ids.length ? `${ids.join("|")}:${metric}` : null, async () => {
    const start = performance.now();
    const res = await dataWorker().scatter(ids, "t_s", metric);
    return { ...res, runs, span: span("serving:scatter", start, res.timing, res.x.length) };
  });
  const theme = useThemeKey();
  const traces = useMemo<Data[]>(() => {
    const d = q.data;
    if (!d) return [];
    let off = 0;
    return d.runs.map((r, i) => {
      const n = d.counts[i] ?? 0;
      const tr = {
        type: "scattergl",
        mode: "markers",
        name: r.variant ?? r.run_id,
        x: d.x.subarray(off, off + n),
        y: d.y.subarray(off, off + n),
        marker: { size: 4, color: colorOf(r.variant ?? ""), opacity: 0.55 },
        hovertemplate: `${r.variant}<br>arrival %{x:.2f} s<br>%{y:.1f} ms<extra></extra>`,
      } as unknown as Data;
      off += n;
      return tr;
    });
  }, [q.data, colorOf, theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const layout = useMemo(
    () => ({
      xaxis: { title: { text: "scheduled arrival (s)" } },
      yaxis: {
        title: { text: `${METRICS[metric]} (ms)` },
        type: log ? ("log" as const) : ("linear" as const),
      },
    }),
    [metric, log],
  );
  return (
    <>
      <Plot
        data={traces}
        layout={layout}
        span={q.data?.span ?? null}
        onDone={setPerf}
        label="Every request's latency against its arrival time"
      />
      <div className="perf">
        {perf &&
          `${num(perf.points)} requests drawn in ${perf.totalMs.toFixed(0)} ms (query ${perf.queryMs.toFixed(1)} ms, render ${perf.renderMs.toFixed(0)} ms)`}
        {more && " · scatter shows the first 3 selected variants"}
      </div>
    </>
  );
}

function VariantTable({ runs, metric, p }: { runs: RunDoc[]; metric: Metric; p: Pctl }) {
  const base = runs.find((r) => r.variant === "baseline");
  const others = runs.filter((r) => r !== base);
  const q = useQuery(
    base && others.length
      ? `${base.run_id}:${others.map((r) => r.run_id).join("|")}:${metric}:${p}`
      : null,
    async () => {
      const pv = Number(p.slice(1));
      const res = await Promise.all(
        others.map((r) => dataWorker().compare(base!.run_id, r.run_id, metric, [pv], 2000)),
      );
      return new Map(others.map((r, i) => [r.run_id, res[i]!.rows[0]!]));
    },
  );
  return (
    <div className="table-scroll">
      <table className="data">
        <thead>
          <tr>
            <th>variant</th>
            <th className="num">requests</th>
            <th className="num">achieved req/s</th>
            <th className="num">output tok/s</th>
            <th className="num">TTFT p50 / p99</th>
            <th className="num">TPOT p50 / p99</th>
            <th className="num">E2E p50 / p99</th>
            <th className="num">
              {metric.replace("_ms", "").toUpperCase()} {p} vs baseline
            </th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => {
            const s = r.serving!;
            const c = q.data?.get(r.run_id);
            return (
              <tr key={r.run_id}>
                <td>{r.variant}</td>
                <td className="num">
                  {num(s.ok)}
                  {s.failed ? ` (+${s.failed} failed)` : ""}
                </td>
                <td className="num">{num(s.achieved_rps, 1)}</td>
                <td className="num">{num(s.output_tok_s)}</td>
                <td className="num">
                  {ms(s.ttft_ms.p50)} / {ms(s.ttft_ms.p99)}
                </td>
                <td className="num">
                  {ms(s.tpot_ms.p50)} / {ms(s.tpot_ms.p99)}
                </td>
                <td className="num">
                  {ms(s.e2e_ms.p50)} / {ms(s.e2e_ms.p99)}
                </td>
                <td
                  className={`num ${c?.significant ? (c.change < 0 ? "delta-good" : "delta-bad") : ""}`}
                >
                  {r === base
                    ? "baseline"
                    : c
                      ? `${pct(c.change, 1, true)} [${pct(c.ci[0], 1, true)}, ${pct(c.ci[1], 1, true)}]`
                      : q.loading
                        ? "…"
                        : "-"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
