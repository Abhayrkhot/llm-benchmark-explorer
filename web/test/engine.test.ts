import { tableFromArrays, tableToIPC } from "apache-arrow";
import { describe, expect, it } from "vitest";
import { DataEngine, type Manifest, type RunDoc } from "../src/data/engine";

async function gzip(b: Uint8Array): Promise<Uint8Array> {
  const s = new Blob([b as BlobPart]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Uint8Array(await new Response(s).arrayBuffer());
}
const enc = (o: unknown) => new TextEncoder().encode(JSON.stringify(o));
const col = (name: string, values: Float32Array | Uint8Array) =>
  tableToIPC(tableFromArrays({ [name]: values }), "stream");

/** Two runs clustered in one study: run a has rows 0-3, run b rows 4-6. */
async function fixture(gz: boolean) {
  const files = new Map<string, Uint8Array>();
  const put = async (path: string, bytes: Uint8Array) =>
    files.set(path, gz ? await gzip(bytes) : bytes);
  const cols = {
    t_s: Float32Array.from([0, 1, 2, 3, 0, 1, 2]),
    e2e_ms: Float32Array.from([10, 20, Number.NaN, 40, 100, 200, 300]),
    ttft_ms: Float32Array.from([1, 2, 3, 4, 5, 6, 7]),
    error: Uint8Array.from([0, 0, 3, 0, 0, 0, 0]),
  };
  const columns: Record<string, { path: string; bytes: number; sha256: string }> = {};
  for (const [k, v] of Object.entries(cols)) {
    const path = `t/s/requests/${k}.arrow.gz`;
    await put(path, col(k, v));
    columns[k] = { path, bytes: files.get(path)!.length, sha256: "x" };
  }
  const run = (id: string, rows: [number, number]) =>
    ({ run_id: id, study: "s", kind: "serving", rows: { requests: rows } }) as unknown as RunDoc;
  await put("runs.json.gz", enc([run("a", [0, 4]), run("b", [4, 7])]));
  for (const f of ["capacity", "scaling", "scenarios"]) await put(`${f}.json.gz`, enc([]));
  const entry = (path: string) => ({ path, bytes: files.get(path)!.length, sha256: "x" });
  const manifest: Manifest = {
    format: 1,
    schema_version: 1,
    version: "test",
    studies: ["s"],
    counts: {},
    files: {
      runs: entry("runs.json.gz"),
      capacity: entry("capacity.json.gz"),
      scaling: entry("scaling.json.gz"),
      scenarios: entry("scenarios.json.gz"),
    },
    tables: { requests: [{ study: "s", rows: 7, columns }] },
  };
  files.set("manifest.json", enc(manifest));
  const fetched: string[] = [];
  const fetcher = async (url: string) => {
    const key = url.replace("http://x/data/", "");
    fetched.push(key);
    const f = files.get(key);
    if (!f) throw new Error(`404 ${key}`);
    return f;
  };
  return { engine: new DataEngine("http://x/data", fetcher), fetched };
}

describe("DataEngine", () => {
  for (const gz of [true, false]) {
    it(`slices runs out of clustered columns (${gz ? "gzip" : "already decompressed"})`, async () => {
      const { engine } = await fixture(gz);
      const init = await engine.init();
      expect(init.runs.map((r) => r.run_id)).toEqual(["a", "b"]);
      const sc = await engine.scatter(["b", "a"], "t_s", "e2e_ms");
      expect(sc.counts).toEqual([3, 3]); // a's failed request is dropped
      expect(Array.from(sc.y)).toEqual([100, 200, 300, 10, 20, 40]);
      expect(Array.from(sc.series)).toEqual([0, 0, 0, 1, 1, 1]);
    });
  }

  it("loads each column once and only the columns a query needs", async () => {
    const { engine, fetched } = await fixture(true);
    await engine.init();
    await engine.distributions(["a"], "e2e_ms");
    await engine.distributions(["a", "b"], "e2e_ms");
    const cols = fetched.filter((f) => f.startsWith("t/"));
    expect(cols.sort()).toEqual(["t/s/requests/e2e_ms.arrow.gz", "t/s/requests/error.arrow.gz"]);
  });

  it("summarises each run like numpy", async () => {
    const { engine } = await fixture(true);
    await engine.init();
    const d = await engine.distributions(["a", "b"], "e2e_ms");
    expect(d.runs[0]!.summary.n).toBe(3);
    expect(d.runs[0]!.summary.p50).toBe(20);
    expect(d.runs[1]!.summary.p90).toBeCloseTo(280, 6);
  });

  it("unknown runs and columns fail loudly", async () => {
    const { engine } = await fixture(true);
    await engine.init();
    await expect(engine.scatter(["nope"], "t_s", "e2e_ms")).rejects.toThrow("unknown run");
  });
});
