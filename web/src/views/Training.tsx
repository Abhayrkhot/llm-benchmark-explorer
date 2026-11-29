import type { Data } from "plotly.js";
import { useMemo } from "react";
import { z } from "zod";
import { Plot, useThemeKey } from "../charts/Plot";
import { dataWorker, useQuery } from "../data/client";
import { useDataset } from "../data/context";
import type { RunDoc } from "../data/engine";
import { num, pct } from "../fmt";
import { useUrlState } from "../state/url";
import { seriesColors, themeColors } from "../theme";

const BACKENDS = ["single", "ddp", "fsdp2", "fsdp1"];
const SIZES = ["0.5b", "1.5b", "3b", "7b", "14b", "72b"];

const Schema = z.object({ entry: z.string().optional() });

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2]! : (s[n / 2 - 1]! + s[n / 2]!) / 2;
}

export function TrainingView() {
  const data = useDataset();
  const [st, set] = useUrlState(Schema);
  const theme = useThemeKey();
  const colors = seriesColors();
  const colorOfBackend = (b: string) => colors[Math.max(0, BACKENDS.indexOf(b)) % 8]!;
  const training = useMemo(() => data.runs.filter((r) => r.training), [data]);
  const ok = training.filter(
    (r) => r.training!.status === "ok" && !r.labels.superseded && !r.labels.stopped_by,
  );
  const p3 = ok.filter((r) => r.experiment === "p3");
  const pairs = data.scaling.filter((p) => p.efficiency !== null);

  const scaling = useMemo<Data[]>(() => {
    const rows = [...pairs].sort(
      (a, b) => SIZES.indexOf(a.model) - SIZES.indexOf(b.model) || a.entry.localeCompare(b.entry),
    );
    const label = (p: (typeof rows)[number]) =>
      `${p.model} ${p.entry.replace(`${p.model.replace(".", "p")}-`, "")}`;
    return BACKENDS.filter((b) => rows.some((p) => p.backend === b)).map((b) => {
      const sel = rows.filter((p) => p.backend === b);
      return {
        type: "bar",
        orientation: "h",
        name: b,
        y: sel.map(label),
        x: sel.map((p) => (p.efficiency ?? 0) * 100),
        marker: { color: colorOfBackend(b) },
        width: 0.6,
        customdata: sel.map((p) => [
          num(p.base_tokens_per_s),
          num(p.tokens_per_s),
          p.base_entry,
          p.base_backend !== p.backend ? " (baseline backend differs)" : "",
        ]),
        hovertemplate:
          "%{y}<br>%{x:.1f}% of 2x the 1-GPU throughput<br>1 GPU (%{customdata[2]}): %{customdata[0]} tok/s%{customdata[3]}<br>2 GPUs: %{customdata[1]} tok/s<extra></extra>",
      } as Data;
    });
  }, [pairs, theme]); // eslint-disable-line react-hooks/exhaustive-deps

  const throughput = useMemo<Data[]>(() => {
    const byKey = new Map<string, RunDoc[]>();
    for (const r of p3) {
      const k = `${r.labels.backend}|${r.labels.gpus}|${r.labels.ac}|${r.labels.model}`;
      byKey.set(k, [...(byKey.get(k) ?? []), r]);
    }
    const series = new Map<string, { x: string[]; y: number[] }>();
    for (const [k, rs] of byKey) {
      const [backend, gpus, ac, model] = k.split("|") as [string, string, string, string];
      if (ac !== "off" || rs[0]!.labels.accum_sync === "every") continue;
      const name = `${backend}, ${gpus} GPU${gpus === "1" ? "" : "s"}`;
      const s = series.get(name) ?? { x: [], y: [] };
      s.x.push(model);
      s.y.push(median(rs.map((r) => r.training!.tokens_per_s ?? 0)) / Number(gpus));
      series.set(name, s);
    }
    return [...series.entries()].sort().map(([name, s], i) => {
      const order = s.x
        .map((m, j) => [SIZES.indexOf(m), m, s.y[j]!] as const)
        .sort((a, b) => a[0] - b[0]);
      return {
        type: "scatter",
        mode: "lines+markers",
        name,
        x: order.map((o) => o[1]),
        y: order.map((o) => o[2]),
        line: { width: 2, color: colors[i % 8] },
        marker: { size: 8, color: colors[i % 8], line: { width: 2, color: themeColors().surface } },
        hovertemplate: `${name}<br>%{x}: %{y:,.0f} tokens/s per GPU<extra></extra>`,
      } as Data;
    });
  }, [p3, theme]); // eslint-disable-line react-hooks/exhaustive-deps

  const memory = useMemo<Data[]>(() => {
    const pts = training.filter((r) => r.training!.predicted_gib && r.training!.peak_alloc_gib);
    const statuses = ["ok", "oom"];
    const t = themeColors();
    const trs = statuses.map((s, i) => {
      const sel = pts.filter((r) => r.training!.status === s);
      return {
        type: "scatter",
        mode: "markers",
        name: s === "ok" ? "completed" : "out of memory",
        x: sel.map((r) => r.training!.predicted_gib),
        y: sel.map((r) => r.training!.peak_alloc_gib),
        text: sel.map((r) => r.labels.run_name),
        marker: {
          size: 8,
          color: colors[i],
          symbol: s === "ok" ? "circle" : "x",
          line: { width: 1, color: t.surface },
        },
        hovertemplate: "%{text}<br>predicted %{x:.1f} GiB<br>measured %{y:.1f} GiB<extra></extra>",
      } as Data;
    });
    const max = Math.max(150, ...pts.map((r) => r.training!.predicted_gib ?? 0));
    trs.push({
      type: "scatter",
      mode: "lines",
      name: "prediction = measurement",
      x: [0, max],
      y: [0, max],
      line: { width: 1, color: t.muted, dash: "solid" },
      hoverinfo: "skip",
    } as Data);
    return trs;
  }, [training, theme]); // eslint-disable-line react-hooks/exhaustive-deps

  const breakdown = useMemo<Data[]>(() => {
    const entries = new Map<string, RunDoc[]>();
    for (const r of p3) entries.set(r.labels.entry!, [...(entries.get(r.labels.entry!) ?? []), r]);
    const rows = [...entries.entries()]
      .filter(
        ([, rs]) =>
          rs[0]!.training!.fwd_s_median !== null && rs[0]!.training!.fwd_s_median !== undefined,
      )
      .sort(
        (a, b) =>
          SIZES.indexOf(a[1][0]!.labels.model!) - SIZES.indexOf(b[1][0]!.labels.model!) ||
          a[0].localeCompare(b[0]),
      );
    const part = (k: "fwd_s_median" | "bwd_s_median" | "opt_s_median") =>
      rows.map(([, rs]) => median(rs.map((r) => (r.training![k] as number) ?? 0)));
    const names = {
      fwd_s_median: "forward",
      bwd_s_median: "backward",
      opt_s_median: "optimizer",
    } as const;
    return (Object.keys(names) as (keyof typeof names)[]).map((k, i) => ({
      type: "bar",
      name: names[k],
      x: rows.map(([e]) => e),
      y: part(k),
      marker: { color: colors[i], line: { width: 2, color: themeColors().surface } },
      hovertemplate: `%{x}<br>${names[k]} %{y:.3f} s per step<extra></extra>`,
    })) as Data[];
  }, [p3, theme]); // eslint-disable-line react-hooks/exhaustive-deps

  const entries = [...new Set(p3.map((r) => r.labels.entry!))].sort();
  const entry =
    st.entry && entries.includes(st.entry)
      ? st.entry
      : (entries.find((e) => e.startsWith("1p5b-ddp")) ?? entries[0]);
  const lossRuns = p3.filter((r) => r.labels.entry === entry);
  const loss = useQuery(lossRuns.length ? `loss:${entry}` : null, () =>
    dataWorker().steps(
      lossRuns.map((r) => r.run_id),
      "loss",
    ),
  );
  const lossTraces = useMemo<Data[]>(
    () =>
      (loss.data?.series ?? []).map((s, i) => ({
        type: "scatter",
        mode: "lines",
        name: `repeat ${lossRuns[i]?.labels.repeat ?? i}`,
        x: Array.from(s.step),
        y: Array.from(s.y),
        line: { width: 2, color: colors[i % 8] },
      })) as Data[],
    [loss.data, theme], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const best = pairs.filter((p) => p.backend === "ddp" && p.experiment === "p3");
  const effs = best.map((p) => p.efficiency!);
  const fastest = Math.max(...ok.map((r) => r.training!.tokens_per_s ?? 0));

  return (
    <main>
      <h1>Distributed training</h1>
      <p className="lede">
        Imported from distributed-llm-training: full-parameter Qwen2.5 runs from 0.5B to 14B and a
        72B QLoRA run on 1 and 2 H200s, with DDP, FSDP2 and FSDP1. Scaling efficiency is 2-GPU
        throughput over twice the matching 1-GPU throughput (medians over repeats, same model, data,
        sequence length and precision).
      </p>
      <div className="grid cols-4">
        <Tile
          value={`${pct(Math.min(...effs))} to ${pct(Math.max(...effs))}`}
          label="DDP scaling efficiency, 1 to 2 GPUs (0.5B-3B)"
        />
        <Tile value={`${num(fastest)}`} label="peak tokens/s (0.5B, 2 H200s)" />
        <Tile value={num(ok.length)} label="completed training runs" />
        <Tile
          value={num(training.filter((r) => r.training!.status === "oom").length)}
          label="runs that hit out-of-memory"
        />
      </div>
      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <div className="card">
          <div className="card-head">
            <h2>Scaling efficiency, 1 to 2 GPUs</h2>
            <span className="sub">100% = perfect linear scaling</span>
          </div>
          <Plot
            className="plot tall"
            data={scaling}
            layout={{
              barmode: "group",
              xaxis: { title: { text: "efficiency (%)" }, range: [0, 110] },
              yaxis: { automargin: true, autorange: "reversed" },
              shapes: [
                {
                  type: "line",
                  x0: 100,
                  x1: 100,
                  yref: "paper",
                  y0: 0,
                  y1: 1,
                  line: { color: themeColors().muted, width: 1 },
                },
              ],
              margin: { l: 120, r: 16, t: 28, b: 44 },
            }}
            label="Scaling efficiency per model and backend"
          />
        </div>
        <div className="card">
          <div className="card-head">
            <h2>Throughput per GPU by model size</h2>
            <span className="sub">phase 3 sweep, no activation checkpointing</span>
          </div>
          <Plot
            className="plot tall"
            data={throughput}
            layout={{
              xaxis: {
                title: { text: "model" },
                type: "category",
                categoryorder: "array",
                categoryarray: SIZES,
              },
              yaxis: { title: { text: "tokens/s per GPU" }, type: "log" },
            }}
            label="Tokens per second per GPU by model size and backend"
          />
        </div>
        <div className="card">
          <div className="card-head">
            <h2>Where a step's time goes</h2>
            <span className="sub">median per optimizer step, phase 3 entries</span>
          </div>
          <Plot
            data={breakdown}
            layout={{
              barmode: "stack",
              bargap: 0.35,
              xaxis: { tickangle: -40 },
              yaxis: { title: { text: "seconds per step" } },
            }}
            label="Forward, backward and optimizer time per step"
          />
        </div>
        <div className="card">
          <div className="card-head">
            <h2>Peak memory: predicted vs measured</h2>
            <span className="sub">analytical predictor, every run including OOMs</span>
          </div>
          <Plot
            data={memory}
            layout={{
              xaxis: { title: { text: "predicted peak allocated (GiB)" } },
              yaxis: { title: { text: "measured peak allocated (GiB)" } },
            }}
            label="Predicted against measured peak memory"
          />
        </div>
      </div>
      <div className="card" style={{ marginTop: 16 }}>
        <div className="card-head">
          <h2>Loss per step</h2>
          <label className="sub">
            entry{" "}
            <select value={entry} onChange={(e) => set({ entry: e.target.value })}>
              {entries.map((e) => (
                <option key={e} value={e}>
                  {e}
                </option>
              ))}
            </select>
          </label>
        </div>
        <Plot
          data={lossTraces}
          layout={{
            xaxis: { title: { text: "step" } },
            yaxis: { title: { text: "training loss" } },
          }}
          label="Training loss per step for each repeat"
        />
      </div>
    </main>
  );
}

function Tile({ value, label }: { value: string; label: string }) {
  return (
    <div className="card tile">
      <div className="value">{value}</div>
      <div className="label">{label}</div>
    </div>
  );
}
