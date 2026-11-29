import { useVirtualizer } from "@tanstack/react-virtual";
import { useMemo, useRef } from "react";
import { z } from "zod";
import { useDataset } from "../data/context";
import type { RunDoc } from "../data/engine";
import { ms, num } from "../fmt";
import { useUrlState } from "../state/url";

const Schema = z.object({
  q: z.string().catch("").default(""),
  kind: z.enum(["all", "serving", "training"]).catch("all").default("all"),
  run: z.string().optional(),
});

const COLS = "minmax(320px, 2.4fr) 80px 120px 110px 110px 110px 120px";

const SOURCE: Record<string, (r: RunDoc) => string | null> = {
  llmbench: (r) =>
    `https://github.com/${r.provenance.repo}/blob/prod-grade/results/h200/${r.provenance.path}`,
  "distributed-llm-training": (r) =>
    r.provenance.commit
      ? `https://github.com/${r.provenance.repo}/blob/master/results/${r.provenance.path}`
      : null,
  benchx: () => null,
};

export function RunsView() {
  const data = useDataset();
  const [st, set] = useUrlState(Schema);
  const rows = useMemo(() => {
    const terms = st.q.toLowerCase().split(/\s+/).filter(Boolean);
    return data.runs.filter((r) => {
      if (st.kind !== "all" && r.kind !== st.kind) return false;
      if (!terms.length) return true;
      const hay = `${r.run_id} ${Object.values(r.labels).join(" ")} ${r.model.id}`.toLowerCase();
      return terms.every((t) => hay.includes(t));
    });
  }, [data, st.q, st.kind]);
  const parent = useRef<HTMLDivElement>(null);
  const v = useVirtualizer({
    count: rows.length,
    getScrollElement: () => parent.current,
    estimateSize: () => 34,
    overscan: 12,
  });
  const sel = st.run ? data.byId.get(st.run) : undefined;
  return (
    <main>
      <h1>Runs</h1>
      <p className="lede">
        Every measured run with its configuration and provenance. Search matches the run id, labels
        and model.
      </p>
      <div className="controls">
        <input
          type="search"
          placeholder="e.g. sglang fp8 sweep"
          value={st.q}
          onChange={(e) => set({ q: e.target.value })}
          aria-label="Search runs"
          style={{ width: 280 }}
        />
        <label>
          kind
          <select value={st.kind} onChange={(e) => set({ kind: e.target.value as "all" })}>
            <option value="all">all</option>
            <option value="serving">serving</option>
            <option value="training">training</option>
          </select>
        </label>
        <span className="sub">
          {num(rows.length)} of {num(data.runs.length)} runs
        </span>
      </div>
      <div
        className="grid"
        style={{ gridTemplateColumns: sel ? "minmax(0, 1.4fr) minmax(0, 1fr)" : "1fr" }}
      >
        <div ref={parent} className="vtable" role="table" aria-label="Runs">
          <div className="vrow vhead" style={{ gridTemplateColumns: COLS, height: 34 }} role="row">
            <div>run</div>
            <div>kind</div>
            <div>model</div>
            <div className="num">p50 TTFT</div>
            <div className="num">p50 TPOT</div>
            <div className="num">tokens/s</div>
            <div>hardware</div>
          </div>
          <div style={{ height: v.getTotalSize(), position: "relative" }}>
            {v.getVirtualItems().map((it) => {
              const r = rows[it.index]!;
              return (
                <div
                  key={r.run_id}
                  role="row"
                  className="vrow"
                  style={{
                    gridTemplateColumns: COLS,
                    position: "absolute",
                    top: 0,
                    left: 0,
                    right: 0,
                    height: it.size,
                    transform: `translateY(${it.start}px)`,
                  }}
                  onClick={() => set({ run: r.run_id })}
                  aria-selected={r.run_id === st.run}
                >
                  <div className="mono" title={r.run_id}>
                    {r.run_id}
                  </div>
                  <div>{r.kind}</div>
                  <div title={r.model.id}>{r.model.id.split("/").at(-1)}</div>
                  <div className="num">{r.serving ? ms(r.serving.ttft_ms.p50) : "-"}</div>
                  <div className="num">{r.serving ? ms(r.serving.tpot_ms.p50) : "-"}</div>
                  <div className="num">
                    {num(r.serving?.output_tok_s ?? r.training?.tokens_per_s)}
                  </div>
                  <div>
                    {r.hardware.gpu_count}x {r.hardware.gpu_name.replace("NVIDIA ", "")}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
        {sel && <RunDetail run={sel} onClose={() => set({ run: undefined })} />}
      </div>
    </main>
  );
}

function RunDetail({ run, onClose }: { run: RunDoc; onClose: () => void }) {
  const link = SOURCE[run.provenance.origin]?.(run);
  const { rows, ...record } = run;
  return (
    <aside className="card" aria-label="Run detail">
      <div className="card-head">
        <h2 className="mono" style={{ fontSize: 13, wordBreak: "break-all" }}>
          {run.run_id}
        </h2>
        <button className="iconbtn" onClick={onClose}>
          Close
        </button>
      </div>
      <p className="sub">
        {run.provenance.origin} via {run.provenance.importer}
        {run.provenance.job_id ? `, Slurm job ${run.provenance.job_id}` : ""}
        {link && (
          <>
            {" "}
            ·{" "}
            <a href={link} target="_blank" rel="noreferrer">
              source file
            </a>
          </>
        )}
      </p>
      <p className="sub">
        config hash <span className="mono">{run.config_hash.slice(0, 16)}</span> · rows{" "}
        {JSON.stringify(rows)}
      </p>
      <pre className="json">{JSON.stringify(record, null, 2)}</pre>
    </aside>
  );
}
