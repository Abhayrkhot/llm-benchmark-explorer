import type { Data } from "plotly.js";
import { useMemo } from "react";
import { Plot, useThemeKey } from "../charts/Plot";
import { useDataset } from "../data/context";
import { compact, ENGINE_NAMES, num } from "../fmt";
import { Link } from "../router";
import { seriesColors } from "../theme";

export function OverviewView() {
  const data = useDataset();
  const theme = useThemeKey();
  const c = data.manifest.counts;
  const scenarios = [...data.scenarios.values()].filter((s) =>
    data.runs.some((r) => r.scenario === s.id),
  );
  const engines = new Set(data.runs.filter((r) => r.serving).map((r) => r.serving!.engine));
  const capacity = useMemo<Data[]>(() => {
    const colors = seriesColors();
    const tiers = ["cap_interactive", "cap_relaxed"];
    const rows = [...data.capacity].sort((a, b) =>
      a.labels.config!.localeCompare(b.labels.config!),
    );
    const configs = [...new Set(rows.map((r) => r.labels.config!))];
    const label = (cfg: string) => {
      const r = rows.find((x) => x.labels.config === cfg)!;
      return `${ENGINE_NAMES[r.labels.engine!] ?? r.labels.engine} ${r.labels.precision!.toUpperCase()}`;
    };
    return tiers.map((t, i) => ({
      type: "bar",
      orientation: "h",
      name:
        t === "cap_interactive"
          ? "interactive SLO (TTFT p99 ≤ 500 ms, TPOT p99 ≤ 30 ms)"
          : "relaxed SLO (TTFT p99 ≤ 2 s, TPOT p99 ≤ 100 ms)",
      y: configs.map(label),
      x: configs.map(
        (cfg) =>
          rows.find((r) => r.labels.config === cfg && r.labels.search === t)?.capacity_rps ?? null,
      ),
      marker: { color: colors[i] },
      width: 0.35,
      hovertemplate: "%{y}: %{x:.1f} req/s<extra></extra>",
    })) as Data[];
  }, [data, theme]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <main>
      <h1>LLM Benchmark Explorer</h1>
      <p className="lede">
        Serving benchmarks of vLLM and SGLang and distributed PyTorch training runs, measured on
        H200 and A100 GPUs, with every per-request record queryable in the browser. Each number
        links back to a scenario file that reruns it.
      </p>
      <div className="grid cols-4">
        <Tile value={compact(c.requests_rows ?? 0)} label="per-request records" />
        <Tile
          value={num(c.serving_runs ?? 0)}
          label={`serving runs, ${[...engines].map((e) => ENGINE_NAMES[e]).join(" and ")}`}
        />
        <Tile value={num(scenarios.length)} label="serving scenarios with results" />
        <Tile value={num(c.training_runs ?? 0)} label="distributed training runs" />
      </div>
      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <div className="card">
          <div className="card-head">
            <h2>Capacity of one H200 at a latency SLO</h2>
            <span className="sub">Qwen2.5-7B, ShareGPT, Poisson arrivals</span>
          </div>
          <Plot
            data={capacity}
            layout={{
              barmode: "group",
              xaxis: { title: { text: "highest request rate meeting the SLO (req/s)" } },
              yaxis: { automargin: true },
              margin: { l: 110, r: 16, t: 48, b: 44 },
            }}
            label="Capacity at SLO per engine and precision"
          />
        </div>
        <div className="card">
          <div className="card-head">
            <h2>Where to look</h2>
          </div>
          <ul className="prose">
            <li>
              <Link to="serving">Serving</Link>: latency against load for each scenario and variant,
              distributions and every request.
            </li>
            <li>
              <Link to="explore">Explore</Link>: all {compact(c.requests_rows ?? 0)} requests as one
              interactive WebGL scatter or density map.
            </li>
            <li>
              <Link to="training">Training</Link>: DDP and FSDP scaling efficiency, throughput, step
              time and memory.
            </li>
            <li>
              <Link to="runs">Runs</Link>: every run with its configuration and where its numbers
              came from.
            </li>
          </ul>
          <p className="sub">
            Dataset {data.manifest.version} · loaded in {data.initMs.toFixed(0)} ms
          </p>
        </div>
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
