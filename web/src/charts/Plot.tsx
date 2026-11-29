import type { Config, Data, Layout } from "plotly.js";
import { useEffect, useLayoutEffect, useRef, useSyncExternalStore } from "react";
import { complete, type PerfEntry, type Span } from "../perf";
import { seriesColors, themeColors } from "../theme";
import Plotly from "./plotly";

const CONFIG: Partial<Config> = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
};

function subscribeTheme(cb: () => void): () => void {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  window.addEventListener("bex-theme", cb);
  mq.addEventListener("change", cb);
  return () => {
    window.removeEventListener("bex-theme", cb);
    mq.removeEventListener("change", cb);
  };
}
const themeKey = () =>
  `${document.documentElement.getAttribute("data-theme") ?? ""}:${window.matchMedia("(prefers-color-scheme: dark)").matches}`;

/** Re-render charts when the theme changes. */
export function useThemeKey(): string {
  return useSyncExternalStore(subscribeTheme, themeKey, () => "ssr");
}

type AxisPatch = Partial<Layout["xaxis"]>;

function axis(t: ReturnType<typeof themeColors>, patch?: AxisPatch): AxisPatch {
  return {
    gridcolor: t.grid,
    linecolor: t.axis,
    zerolinecolor: t.axis,
    tickfont: { color: t.muted, size: 11 },
    automargin: true,
    ...patch,
    title: { font: { color: t.ink2, size: 12 }, ...(patch?.title as object) },
  };
}

export function baseLayout(layout: Partial<Layout> = {}): Partial<Layout> {
  const t = themeColors();
  return {
    paper_bgcolor: t.surface,
    plot_bgcolor: t.surface,
    font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', color: t.ink2, size: 12 },
    margin: { l: 56, r: 16, t: 28, b: 44 },
    colorway: seriesColors(),
    hovermode: "closest",
    hoverlabel: { bgcolor: t.surface, bordercolor: t.axis, font: { color: t.ink, size: 12 } },
    legend: {
      itemsizing: "constant",
      orientation: "h",
      x: 0,
      y: 1.02,
      yanchor: "bottom",
      font: { color: t.ink2, size: 12 },
    },
    ...layout,
    xaxis: axis(t, layout.xaxis),
    yaxis: axis(t, layout.yaxis),
  };
}

interface Props {
  /** Called with the clicked point's customdata. */
  onPointClick?: (customdata: unknown) => void;
  data: Data[];
  layout?: Partial<Layout>;
  /** The interaction this render completes; ended once the frame with the plot is drawn. */
  span?: Span | null;
  onDone?: (e: PerfEntry) => void;
  className?: string;
  label: string;
}

export function Plot({
  data,
  layout,
  span,
  onDone,
  onPointClick,
  className = "plot",
  label,
}: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const theme = useThemeKey();
  const onDoneRef = useRef(onDone);
  const clickRef = useRef(onPointClick);
  const attached = useRef(false);
  const completed = useRef(new WeakSet<Span>());
  useLayoutEffect(() => {
    onDoneRef.current = onDone;
    clickRef.current = onPointClick;
  });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let cancelled = false;
    const renderStart = performance.now();
    void Plotly.react(el, data, baseLayout(layout), CONFIG).then((gd: unknown) => {
      if (!attached.current) {
        attached.current = true;
        (
          gd as {
            on: (ev: string, cb: (e: { points: { customdata?: unknown }[] }) => void) => void;
          }
        ).on("plotly_click", (e) => clickRef.current?.(e.points[0]?.customdata));
      }
      // A span is completed once, by the first draw of its own data; later redraws (theme, resize,
      // layout) are not the interaction it measures.
      if (!span || cancelled || completed.current.has(span)) return;
      completed.current.add(span);
      // Two frames: by the second callback the frame containing the draw has been produced, so
      // the span covers presenting the plot, not just issuing the draw calls.
      requestAnimationFrame(() =>
        requestAnimationFrame(() => onDoneRef.current?.(complete(span, renderStart))),
      );
    });
    return () => {
      cancelled = true;
    };
  }, [data, layout, span, theme]);
  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);
  return <div ref={ref} className={className} role="img" aria-label={label} />;
}
