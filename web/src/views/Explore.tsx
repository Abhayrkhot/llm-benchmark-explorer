import type { Data } from "plotly.js";
import { useMemo, useState } from "react";
import { z } from "zod";
import { Plot, useThemeKey } from "../charts/Plot";
import { dataWorker, useQuery } from "../data/client";
import { useDataset } from "../data/context";
import type { RunDoc } from "../data/engine";
import { REQUESTS_COLUMNS, type RequestsColumn } from "../gen/tables";
import { bytes, compact, num } from "../fmt";
import { span, type PerfEntry } from "../perf";
import { list, useUrlState } from "../state/url";
import { seriesColors, themeColors } from "../theme";

const COLUMNS = Object.keys(REQUESTS_COLUMNS).filter(
  (c) => !["idx", "error", "http_status"].includes(c),
) as RequestsColumn[];
const FACETS = [
  "study",
  "engine",
  "model",
  "precision",
  "variant",
  "workload",
  "gpu",
  "scenario",
] as const;
type Facet = (typeof FACETS)[number];
const MAX_GROUPS = 3; // scatter: only the first three palette slots are distinguishable all-pairs

const col = z.enum(COLUMNS as [RequestsColumn, ...RequestsColumn[]]);
const Schema = z.object({
  x: col.catch("out_tok").default("out_tok"),
  y: col.catch("e2e_ms").default("e2e_ms"),
  color: z.enum(FACETS).catch("engine").default("engine"),
  mode: z.enum(["scatter", "heatmap"]).catch("scatter").default("scatter"),
  logy: z.enum(["0", "1"]).catch("1").default("1"),
  study: list(),
  engine: list(),
  model: list(),
  precision: list(),
  variant: list(),
  workload: list(),
  gpu: list(),
  scenario: list(),
});

function facet(r: RunDoc, f: Facet): string {
  if (f === "study") return r.study;
  if (f === "variant") return r.variant ?? "none";
  if (f === "scenario") return r.scenario ?? "none";
  return r.labels[f] ?? "none";
}

let coldDone = false;

export function ExploreView() {
  const data = useDataset();
  const [st, set] = useUrlState(Schema);
  const serving = useMemo(() => data.runs.filter((r) => r.serving && r.rows.requests), [data]);
  const options = useMemo(() => {
    const o = {} as Record<Facet, string[]>;
    for (const f of FACETS) o[f] = [...new Set(serving.map((r) => facet(r, f)))].sort();
    return o;
  }, [serving]);
  const selected = useMemo(
    () => serving.filter((r) => FACETS.every((f) => !st[f].length || st[f].includes(facet(r, f)))),
    [serving, st],
  );
  // Groups for color: the largest MAX_GROUPS facet values by request count, the rest is "Other".
  const groups = useMemo(() => {
    const size = new Map<string, number>();
    for (const r of selected)
      size.set(
        facet(r, st.color),
        (size.get(facet(r, st.color)) ?? 0) + (r.serving?.requests ?? 0),
      );
    const named = [...size.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, MAX_GROUPS)
      .map(([k]) => k)
      .sort();
    return named;
  }, [selected, st.color]);
  const groupOf = (r: RunDoc) => {
    const i = groups.indexOf(facet(r, st.color));
    return i < 0 ? groups.length : i;
  };
  // Run ids ordered by group, so each group's points are contiguous in the worker's result.
  const ordered = useMemo(
    () => [...selected].sort((a, b) => groupOf(a) - groupOf(b) || a.run_id.localeCompare(b.run_id)),
    [selected, groups], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const ids = ordered.map((r) => r.run_id);
  const key = `${st.mode}:${st.x}:${st.y}:${ids.length}:${ids[0] ?? ""}:${ids.at(-1) ?? ""}:${st.color}`;
  const [perf, setPerf] = useState<PerfEntry | null>(null);
  const q = useQuery(ids.length ? key : null, async () => {
    // The first query on a page load is measured from navigation start (cold); later ones from
    // the render that saw the new view state.
    const name = coldDone ? `explore:${st.mode}` : `explore:${st.mode}:cold`;
    const start = coldDone ? performance.now() : 0;
    coldDone = true;
    // The result carries the grouping it was computed with, so it is never drawn with another.
    const snapshot = { groups, runGroups: ordered.map(groupOf) };
    if (st.mode === "heatmap") {
      const h = await dataWorker().histogram(ids, st.x, st.y);
      return {
        kind: "heatmap" as const,
        h,
        ...snapshot,
        span: span(name, start, h.timing, h.total),
      };
    }
    const s = await dataWorker().scatter(ids, st.x, st.y);
    return {
      kind: "scatter" as const,
      s,
      ...snapshot,
      span: span(name, start, s.timing, s.x.length),
    };
  });
  const theme = useThemeKey();
  const traces = useMemo<Data[]>(() => {
    const d = q.data;
    if (!d) return [];
    const t = themeColors();
    if (d.kind === "heatmap") {
      const h = d.h;
      const z: number[][] = [];
      for (let j = 0; j < h.ny; j++) {
        const row: number[] = [];
        for (let i = 0; i < h.nx; i++) {
          const c = h.counts[j * h.nx + i]!;
          row.push(c ? Math.log10(c) : Number.NaN);
        }
        z.push(row);
      }
      const dx = (h.xRange[1] - h.xRange[0]) / h.nx;
      const dy = (h.yRange[1] - h.yRange[0]) / h.ny;
      return [
        {
          type: "heatmap",
          z,
          x0: h.xRange[0] + dx / 2,
          dx,
          y0: h.yRange[0] + dy / 2,
          dy,
          colorscale: t.sequential.map((c, i, a) => [i / (a.length - 1), c]),
          colorbar: {
            title: { text: "log10 requests" },
            outlinewidth: 0,
            tickfont: { color: t.muted },
          },
          hovertemplate: "x %{x:.3g}<br>y %{y:.3g}<br>10^%{z:.2f} requests<extra></extra>",
        } as Data,
      ];
    }
    const s = d.s;
    // per-group point ranges: runs are ordered by group, counts are per run
    const groups = d.groups;
    const counts = new Array(groups.length + 1).fill(0) as number[];
    d.runGroups.forEach((g, i) => {
      counts[g] = (counts[g] ?? 0) + (s.counts[i] ?? 0);
    });
    const colors = seriesColors();
    let off = 0;
    return counts.flatMap((n, g) => {
      const tr = {
        type: "scattergl",
        mode: "markers",
        name: g < groups.length ? groups[g] : "Other",
        x: s.x.subarray(off, off + n),
        y: s.y.subarray(off, off + n),
        marker: { size: 3, color: g < groups.length ? colors[g] : t.other, opacity: 0.45 },
        hoverinfo: "skip",
      } as unknown as Data;
      off += n;
      return n ? [tr] : [];
    });
  }, [q.data, theme]);
  const layout = useMemo(
    () => ({
      xaxis: { title: { text: `${st.x} (${REQUESTS_COLUMNS[st.x].unit || "count"})` } },
      yaxis: {
        title: { text: `${st.y} (${REQUESTS_COLUMNS[st.y].unit || "count"})` },
        type: st.logy === "1" && st.mode === "scatter" ? ("log" as const) : ("linear" as const),
      },
    }),
    [st.x, st.y, st.logy, st.mode],
  );
  const totalRequests = selected.reduce((a, r) => a + (r.serving?.requests ?? 0), 0);

  return (
    <main>
      <h1>Explore every request</h1>
      <p className="lede">
        Each point is one request from the selected serving runs. Pick any two per-request columns;
        filters narrow the runs, and color groups the largest three values of a facet (the rest is
        Other).
      </p>
      <div className="controls">
        <label>
          x
          <select value={st.x} onChange={(e) => set({ x: e.target.value as RequestsColumn })}>
            {COLUMNS.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <label>
          y
          <select value={st.y} onChange={(e) => set({ y: e.target.value as RequestsColumn })}>
            {COLUMNS.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <label>
          color by
          <select value={st.color} onChange={(e) => set({ color: e.target.value as Facet })}>
            {FACETS.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </label>
        <label>
          view
          <select
            value={st.mode}
            onChange={(e) => set({ mode: e.target.value as "scatter" | "heatmap" })}
          >
            <option value="scatter">every point (WebGL)</option>
            <option value="heatmap">density</option>
          </select>
        </label>
        <label>
          <input
            type="checkbox"
            checked={st.logy === "1"}
            onChange={(e) => set({ logy: e.target.checked ? "1" : "0" })}
          />
          log y
        </label>
      </div>
      <div className="controls">
        {FACETS.filter((f) => options[f].length > 1).map((f) => (
          <label key={f}>
            {f}
            <select
              value={st[f][0] ?? ""}
              onChange={(e) =>
                set({ [f]: e.target.value ? [e.target.value] : [] } as Partial<
                  z.infer<typeof Schema>
                >)
              }
            >
              <option value="">all ({options[f].length})</option>
              {options[f].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      <div className="card">
        <div className="card-head">
          <h2>
            {compact(totalRequests)} requests from {selected.length} runs
          </h2>
          <span className="perf" data-testid="explore-perf">
            {perf &&
              `${num(perf.points)} points in ${perf.totalMs.toFixed(0)} ms · fetch ${perf.fetchMs.toFixed(0)} · decode ${perf.decodeMs.toFixed(0)} · query ${perf.queryMs.toFixed(0)} · render ${perf.renderMs.toFixed(0)} ms · ${bytes(perf.bytes)} downloaded`}
          </span>
        </div>
        {q.error && <p className="error">{q.error.message}</p>}
        <Plot
          className="plot tall"
          data={traces}
          layout={layout}
          span={q.data?.span ?? null}
          onDone={setPerf}
          label="Scatter of every selected request"
        />
      </div>
    </main>
  );
}
