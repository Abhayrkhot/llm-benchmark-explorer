/**
 * A minimal client-side router: the path picks the view, the query string holds view state.
 * history.pushState/replaceState plus useSyncExternalStore; links are real <a> elements.
 */
import { useSyncExternalStore, type AnchorHTMLAttributes, type MouseEvent } from "react";

const BASE = import.meta.env.BASE_URL.replace(/\/$/, "");
const listeners = new Set<() => void>();

function emit(): void {
  for (const l of listeners) l();
}
window.addEventListener("popstate", emit);

function subscribe(cb: () => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function currentPath(): string {
  const p = window.location.pathname;
  const rel = p.startsWith(BASE) ? p.slice(BASE.length) : p;
  return rel.replace(/^\/+|\/+$/g, "");
}

export function useLocation(): { path: string; search: string } {
  const path = useSyncExternalStore(subscribe, currentPath);
  const search = useSyncExternalStore(subscribe, () => window.location.search);
  return { path, search };
}

export function href(to: string): string {
  return `${BASE}/${to.replace(/^\//, "")}`;
}

export function navigate(to: string, { replace = false } = {}): void {
  const url = href(to);
  if (url === window.location.pathname + window.location.search) return;
  if (replace) window.history.replaceState(null, "", url);
  else window.history.pushState(null, "", url);
  emit();
}

export function setSearch(params: URLSearchParams, { replace = true } = {}): void {
  const qs = params.toString();
  const url = window.location.pathname + (qs ? `?${qs}` : "");
  if (url === window.location.pathname + window.location.search) return;
  if (replace) window.history.replaceState(null, "", url);
  else window.history.pushState(null, "", url);
  emit();
}

export function Link({ to, ...rest }: { to: string } & AnchorHTMLAttributes<HTMLAnchorElement>) {
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey)
      return;
    e.preventDefault();
    navigate(to);
    window.scrollTo(0, 0);
  };
  return <a href={href(to)} onClick={onClick} {...rest} />;
}
