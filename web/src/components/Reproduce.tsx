import { useState } from "react";
import type { ScenarioDoc } from "../data/engine";

const REPO = "https://github.com/Abhayrkhot/llm-benchmark-explorer";

/** How to rerun a scenario: its file, the command, and the configuration hash of each variant. */
export function Reproduce({ scenario }: { scenario: ScenarioDoc }) {
  const [open, setOpen] = useState(false);
  const file = `scenarios/${scenario.id}.yaml`;
  return (
    <div className="card reproduce">
      <div className="card-head">
        <h2>Reproduce</h2>
        <a href={`${REPO}/blob/master/${file}`} target="_blank" rel="noreferrer">
          {file}
        </a>
      </div>
      <p className="sub">
        {scenario.results
          ? `Results imported from the ${scenario.results} study; the scenario file reruns its rate ladder with benchx.`
          : "Every variant of this file runs end to end in CI against a simulated engine; on GPUs:"}
      </p>
      <pre className="json">{`benchx run ${file} --site sites/<your-site>.yaml --repeats 1 --out raw/
benchx sbatch ${file} --site sites/explorer.yaml --dest jobs/ --out raw/ --logs logs/`}</pre>
      <table className="data">
        <thead>
          <tr>
            <th>variant</th>
            <th>what it changes</th>
            <th>config hash</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(scenario.variants).map(([v, spec]) => (
            <tr key={v}>
              <td>{v}</td>
              <td>{spec.description}</td>
              <td className="mono">{scenario.hashes[v]?.slice(0, 12)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <button
        className="iconbtn"
        style={{ marginTop: 10 }}
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        {open ? "Hide" : "Show"} scenario file
      </button>
      {open && <pre className="json">{scenario.yaml}</pre>}
    </div>
  );
}
