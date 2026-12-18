import katex from 'katex';
import 'katex/dist/katex.min.css';
import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';

export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver((e) => setW(Math.floor(e[0].contentRect.width)));
    ro.observe(el);
    setW(Math.floor(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

export function TeX({ children, block }: { children: string; block?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { displayMode: !!block, throwOnError: false }),
    [children, block],
  );
  return <span className={block ? 'tex-block' : 'tex'} dangerouslySetInnerHTML={{ __html: html }} />;
}

export function Card({ title, tag, children, className = '', right }: {
  title?: ReactNode; tag?: string; children: ReactNode; className?: string; right?: ReactNode;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || tag || right) && (
        <header className="card-head">
          <div className="card-title">
            {tag && <span className="card-tag">{tag}</span>}
            {title && <h3>{title}</h3>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Slider({ label, value, min, max, step = 0.01, onChange, format, log, hint }: {
  label: ReactNode; value: number; min: number; max: number; step?: number;
  onChange: (v: number) => void; format?: (v: number) => string; log?: boolean; hint?: string;
}) {
  const toPos = (v: number) => (log ? (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min)) : (v - min) / (max - min));
  const fromPos = (p: number) => (log ? Math.exp(Math.log(min) + p * (Math.log(max) - Math.log(min))) : min + p * (max - min));
  const pos = Math.max(0, Math.min(1, toPos(value)));
  return (
    <label className="slider" title={hint}>
      <div className="slider-top">
        <span className="slider-label">{label}</span>
        <span className="slider-value">{format ? format(value) : value}</span>
      </div>
      <input
        type="range"
        min={0}
        max={1000}
        step={log ? 1 : Math.max(1, Math.round((step / (max - min)) * 1000))}
        value={Math.round(pos * 1000)}
        style={{ ['--p' as string]: `${pos * 100}%` }}
        onChange={(e) => {
          let v = fromPos(Number(e.target.value) / 1000);
          if (!log) v = Math.round(v / step) * step;
          onChange(Number(v.toPrecision(6)));
        }}
      />
    </label>
  );
}

export function Segmented<T extends string>({ options, value, onChange, small }: {
  options: { value: T; label: ReactNode }[]; value: T; onChange: (v: T) => void; small?: boolean;
}) {
  const i = Math.max(0, options.findIndex((o) => o.value === value));
  return (
    <div className={`seg ${small ? 'seg-sm' : ''}`} style={{ ['--n' as string]: options.length, ['--i' as string]: i }}>
      <span className="seg-pill" />
      {options.map((o) => (
        <button key={o.value} className={o.value === value ? 'on' : ''} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, accent, sub }: { label: ReactNode; value: ReactNode; accent?: string; sub?: ReactNode }) {
  return (
    <div className="stat" style={accent ? { ['--accent' as string]: accent } : undefined}>
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {sub && <span className="stat-sub">{sub}</span>}
    </div>
  );
}

export function Toggle({ on, onChange, label }: { on: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button className={`toggle ${on ? 'on' : ''}`} onClick={() => onChange(!on)}>
      <span className="toggle-track"><span className="toggle-knob" /></span>
      {label}
    </button>
  );
}

export const fmt = (v: number, d = 3) => {
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '—';
  if (Math.abs(v) >= 1e4) return v.toExponential(2);
  return v.toFixed(d);
};

/* ---------- Icons ---------- */
const I = ({ d, size = 16 }: { d: string; size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.9} strokeLinecap="round" strokeLinejoin="round">
    <path d={d} />
  </svg>
);
export const Icon = {
  play: () => <svg width={16} height={16} viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15a1 1 0 0 0 1.5.86l12.5-7.5a1 1 0 0 0 0-1.72L8.5 3.64A1 1 0 0 0 7 4.5Z" /></svg>,
  pause: () => <svg width={16} height={16} viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="4" width="5" height="16" rx="1.4" /><rect x="14" y="4" width="5" height="16" rx="1.4" /></svg>,
  step: () => <I d="M5 5v14l9-7-9-7Zm13 0v14" />,
  reset: () => <I d="M3 12a9 9 0 1 0 3-6.7L3 8m0-5v5h5" />,
  shuffle: () => <I d="M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5" />,
  trash: () => <I d="M3 6h18M8 6V4h8v2m-9 0 1 14h8l1-14" />,
  end: () => <I d="M5 5v14l9-7-9-7Zm13 0v14" />,
  start: () => <I d="M19 5v14l-9-7 9-7ZM6 5v14" />,
  home: () => <I d="M3 11 12 4l9 7v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1v-9Z" />,
  line: () => <I d="M3 20 21 4M5 14h.01M9 15h.01M12 9h.01M17 8h.01M15 12h.01" />,
  tree: () => <I d="M12 3v6m0 0-6 5m6-5 6 5M6 14v3m12-3v3M4 17h4v4H4zM16 17h4v4h-4zM10 3h4" />,
  shield: () => <I d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6l-8-3Zm-3 9 2 2 4-4" />,
  arrow: () => <I d="M5 12h14m-6-6 6 6-6 6" />,
  github: () => <svg width={16} height={16} viewBox="0 0 24 24" fill="currentColor"><path d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.34-3.37-1.34-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.9 1.52 2.34 1.08 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02a9.5 9.5 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.69-4.57 4.93.36.31.68.92.68 1.85v2.74c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" /></svg>,
};
