/**
 * Fetching and decoding dataset files. Every file is gzip-compressed for transfer; some servers
 * (Vite's dev server, CDNs) decompress transparently, so the gzip magic bytes decide whether to
 * decompress here. Columns are single-column Arrow IPC streams decoded without copying.
 */
import { tableFromIPC } from "apache-arrow";

export type TypedArray = Float32Array | Uint8Array | Uint16Array | Uint32Array;

export function isGzip(b: Uint8Array): boolean {
  return b.length > 2 && b[0] === 0x1f && b[1] === 0x8b;
}

export async function gunzip(b: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export type Fetcher = (url: string) => Promise<Uint8Array>;

/**
 * Content-hashed files are immutable and may come from cache; the manifest (the only unhashed
 * file) is always revalidated so a rebuilt dataset is picked up. An HTML response means a
 * single-page-app fallback answered for a missing file.
 */
export const httpFetcher: Fetcher = async (url) => {
  const res = await fetch(url, { cache: url.endsWith("manifest.json") ? "no-cache" : "default" });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  if ((res.headers.get("content-type") ?? "").includes("text/html"))
    throw new Error(`${url}: missing (the server returned a web page)`);
  return new Uint8Array(await res.arrayBuffer());
};

export async function fetchBytes(fetcher: Fetcher, url: string): Promise<Uint8Array> {
  const raw = await fetcher(url);
  return isGzip(raw) ? gunzip(raw) : raw;
}

export async function fetchJson<T>(fetcher: Fetcher, url: string): Promise<T> {
  return JSON.parse(new TextDecoder().decode(await fetchBytes(fetcher, url))) as T;
}

/** The single column of an Arrow IPC stream as a typed array (zero-copy for one batch). */
export function decodeColumn(bytes: Uint8Array): TypedArray {
  const table = tableFromIPC(bytes);
  const col = table.getChildAt(0);
  if (col === null) throw new Error("empty Arrow stream");
  return col.toArray() as TypedArray;
}
