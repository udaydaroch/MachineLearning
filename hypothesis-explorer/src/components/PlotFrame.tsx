import { useId, type MouseEvent, type ReactNode } from 'react';
import { useSize } from './ui';

export interface Scales {
  sx: (v: number) => number;
  sy: (v: number) => number;
  w: number;
  h: number;
  xDom: [number, number];
  yDom: [number, number];
}
type Handler = (x: number, y: number, e: MouseEvent<SVGSVGElement>) => void;

export function niceTicks([a, b]: [number, number], count = 5): number[] {
  const raw = (b - a) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

export function PlotFrame({
  xDom, yDom, aspect = 0.66, minHeight = 0, maxHeight = Infinity, children, onClick, onMove, onLeave, onContext,
  xTicks, yTicks, xLabel, yLabel, className = '', grid = true, tickFmt = (v: number) => `${v}`, pad = 14,
}: {
  xDom: [number, number]; yDom: [number, number]; aspect?: number; minHeight?: number; maxHeight?: number;
  children: (s: Scales) => ReactNode; onClick?: Handler; onMove?: Handler; onLeave?: () => void; onContext?: Handler;
  xTicks?: number[]; yTicks?: number[]; xLabel?: string; yLabel?: string; className?: string; grid?: boolean;
  tickFmt?: (v: number) => string; pad?: number;
}) {
  const [ref, w] = useSize<HTMLDivElement>();
  const clip = 'c' + useId().replace(/[^a-zA-Z0-9]/g, '');
  const h = Math.max(minHeight, Math.min(maxHeight, Math.round(w * aspect)));
  const sx = (v: number) => pad + ((v - xDom[0]) / (xDom[1] - xDom[0])) * (w - 2 * pad);
  const sy = (v: number) => h - pad - ((v - yDom[0]) / (yDom[1] - yDom[0])) * (h - 2 * pad);
  const inv = (e: MouseEvent<SVGSVGElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    return [
      xDom[0] + ((px - pad) / (w - 2 * pad)) * (xDom[1] - xDom[0]),
      yDom[0] + ((h - pad - py) / (h - 2 * pad)) * (yDom[1] - yDom[0]),
    ];
  };
  const xt = xTicks ?? niceTicks(xDom);
  const yt = yTicks ?? niceTicks(yDom);
  return (
    <div ref={ref} className={`plot ${className}`}>
      {w > 0 && (
        <svg
          width={w}
          height={h}
          onClick={onClick && ((e) => onClick(...inv(e), e))}
          onMouseMove={onMove && ((e) => onMove(...inv(e), e))}
          onMouseLeave={onLeave}
          onContextMenu={onContext && ((e) => { e.preventDefault(); onContext(...inv(e), e); })}
        >
          <defs>
            <clipPath id={clip}><rect x={pad} y={pad} width={w - 2 * pad} height={h - 2 * pad} rx={8} /></clipPath>
          </defs>
          {grid && (
            <g className="grid">
              {xt.map((v) => <line key={'x' + v} x1={sx(v)} x2={sx(v)} y1={pad} y2={h - pad} className={v === 0 ? 'axis' : ''} />)}
              {yt.map((v) => <line key={'y' + v} y1={sy(v)} y2={sy(v)} x1={pad} x2={w - pad} className={v === 0 ? 'axis' : ''} />)}
              {xt.map((v) => <text key={'tx' + v} x={sx(v) + 4} y={h - pad - 5}>{tickFmt(v)}</text>)}
              {yt.map((v) => <text key={'ty' + v} x={pad + 5} y={sy(v) - 5}>{tickFmt(v)}</text>)}
            </g>
          )}
          <g clipPath={`url(#${clip})`}>{children({ sx, sy, w, h, xDom, yDom })}</g>
          {xLabel && <text className="axis-label" x={w - pad - 6} y={h - pad - 20} textAnchor="end">{xLabel}</text>}
          {yLabel && <text className="axis-label" x={pad + 8} y={pad + 18}>{yLabel}</text>}
          <rect className="plot-border" x={pad} y={pad} width={w - 2 * pad} height={h - 2 * pad} rx={8} />
        </svg>
      )}
    </div>
  );
}
