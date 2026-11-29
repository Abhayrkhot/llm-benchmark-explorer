/** Chart colors come from CSS custom properties so light and dark modes switch in one place. */
const css = (name: string): string =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Categorical slots in fixed order: color follows the entity, never its rank. */
export function seriesColors(): string[] {
  return [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css(`--s${i}`));
}

export function themeColors() {
  return {
    surface: css("--surface"),
    ink: css("--ink"),
    ink2: css("--ink-2"),
    muted: css("--muted"),
    grid: css("--grid"),
    axis: css("--axis"),
    other: css("--other"),
    sequential: [0, 1, 2, 3, 4].map((i) => css(`--seq-${i}`)),
  };
}

export type ThemeName = "light" | "dark" | "system";

export function applyTheme(t: ThemeName): void {
  const root = document.documentElement;
  if (t === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", t);
  try {
    localStorage.setItem("bex-theme", t);
  } catch {
    // storage unavailable (private mode): the choice lasts for this page only
  }
  window.dispatchEvent(new Event("bex-theme"));
}

export function savedTheme(): ThemeName {
  try {
    const v = localStorage.getItem("bex-theme");
    if (v === "light" || v === "dark") return v;
  } catch {
    // ignore
  }
  return "system";
}
