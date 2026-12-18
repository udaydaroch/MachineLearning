import { useEffect, useMemo, useReducer, useRef, useState } from 'react';
import {
  batchStep, cost, costStats, gradient, lwrTheta, lwrWeights, normalEquation, normalMatrices, predict, sgdStep,
  type Pt, type Theta,
} from '../ml/linear';
import { regressionPresets, rng } from '../ml/data';
import { PlotFrame } from '../components/PlotFrame';
import { Card, fmt, Icon, Segmented, Slider, Stat, TeX, Toggle, useSize } from '../components/ui';

type Mode = 'batch' | 'sgd' | 'normal' | 'lwr';
type Status = 'idle' | 'running' | 'converged' | 'diverged' | 'paused';
interface Sim { theta: Theta; path: Theta[]; losses: number[]; iter: number; last: number; status: Status }
interface View { t0: [number, number]; t1: [number, number] }

const X_DOM: [number, number] = [-1.1, 1.1];
const Y_DOM: [number, number] = [-1.6, 1.6];
const MAX_ITERS = 20000;

const newSim = (start: Theta, pts: Pt[]): Sim =>
  ({ theta: start, path: [start], losses: [cost(pts, start)], iter: 0, last: -1, status: 'idle' });

export default function LinearPanel() {
  const [presetKey, setPresetKey] = useState('linear');
  const [seed, setSeed] = useState(7);
  const [pts, setPts] = useState<Pt[]>(() => regressionPresets.linear.make(rng(7)));
  const [mode, setMode] = useState<Mode>('batch');
  const [alpha, setAlpha] = useState(0.4);
  const [speed, setSpeed] = useState(25);
  const [tau, setTau] = useState(0.18);
  const [query, setQuery] = useState(0.3);
  const [showSq, setShowSq] = useState(false);
  const [running, setRunning] = useState(false);
  const [, force] = useReducer((x: number) => x + 1, 0);

  const star = useMemo(() => normalEquation(pts), [pts]);
  const c0 = star?.[0] ?? 0, c1 = star?.[1] ?? 0;
  const view = useMemo<View>(() => ({ t0: [c0 - 3, c0 + 3], t1: [c1 - 3.6, c1 + 3.6] }), [c0, c1]);
  const defaultStart: Theta = [c0 + 2.3, c1 - 2.9];
  const sim = useRef<Sim>(newSim(defaultStart, pts));

  const reset = (start: Theta = defaultStart) => {
    sim.current = newSim(start, pts);
    setRunning(false);
    force();
  };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => reset(), [pts, mode]);

  const step = (): boolean => {
    const s = sim.current;
    if (pts.length === 0) return false;
    if (mode === 'batch') s.theta = batchStep(pts, s.theta, alpha);
    else {
      s.last = Math.floor(Math.random() * pts.length);
      s.theta = sgdStep(pts[s.last], s.theta, alpha);
    }
    s.iter++;
    s.path.push(s.theta);
    if (s.path.length > 4000) s.path.splice(1, 1);
    const J = cost(pts, s.theta);
    s.losses.push(J);
    if (s.losses.length > 4000) s.losses.splice(1, 1);
    if (!Number.isFinite(J) || Math.abs(s.theta[0]) + Math.abs(s.theta[1]) > 1e5) { s.status = 'diverged'; return false; }
    if (mode === 'batch' && Math.hypot(...gradient(pts, s.theta)) < 1e-6) { s.status = 'converged'; return false; }
    if (s.iter >= MAX_ITERS) { s.status = 'paused'; return false; }
    s.status = 'running';
    return true;
  };

  useEffect(() => {
    if (!running) return;
    let raf = 0, acc = 0, last = performance.now();
    const loop = (now: number) => {
      acc += ((now - last) / 1000) * speed;
      last = now;
      const k = Math.min(400, Math.floor(acc));
      acc -= k;
      let ok = true;
      for (let i = 0; i < k && ok; i++) ok = step();
      force();
      if (!ok) { setRunning(false); return; }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, speed, alpha, mode, pts]);

  const loadPreset = (k: string, s = seed) => { setPresetKey(k); setPts(regressionPresets[k].make(rng(s))); };
  const s = sim.current;
  const iterative = mode === 'batch' || mode === 'sgd';
  const theta: Theta = mode === 'normal' ? (star ?? [0, 0]) : mode === 'lwr' ? (lwrTheta(pts, query, tau) ?? star ?? [0, 0]) : s.theta;
  const J = cost(pts, theta);
  const g = gradient(pts, theta);
  const status: Status = running ? 'running' : s.status === 'running' ? 'paused' : s.status;

  return (
    <div className="lab">
      <div className="lab-grid lab-grid-2">
        <Card
          tag="D ⊂ ℝ × ℝ"
          title="Data & hypothesis"
          right={<span className="hint">Click to add · click a point to remove</span>}
          className="glow-violet"
        >
          <RegressionPlot
            pts={pts}
            setPts={setPts}
            mode={mode}
            theta={theta}
            path={iterative ? s.path : []}
            lastIdx={mode === 'sgd' ? s.last : -1}
            tau={tau}
            query={query}
            setQuery={setQuery}
            showSq={showSq && mode !== 'lwr'}
            ols={star}
          />
          <div className="row wrap gap-s mt">
            {Object.entries(regressionPresets).map(([k, p]) => (
              <button key={k} className={`chip ${presetKey === k ? 'on' : ''}`} onClick={() => loadPreset(k)}>{p.label}</button>
            ))}
            <button className="chip ghost" onClick={() => { const n = seed + 1; setSeed(n); loadPreset(presetKey, n); }}><Icon.shuffle /> Resample</button>
            <button className="chip ghost" onClick={() => setPts([])}><Icon.trash /> Clear</button>
            <span className="grow" />
            {mode !== 'lwr' && <Toggle on={showSq} onChange={setShowSq} label="Squared errors" />}
          </div>
        </Card>

        {mode === 'lwr' ? (
          <Card tag="Gaussian kernel · bandwidth τ" title="Kernel weights at query" className="glow-cyan">
            <KernelView pts={pts} query={query} tau={tau} />
          </Card>
        ) : (
          <Card tag="J(theta0, theta1)" title="Loss landscape" right={<span className="hint">Click to set the start point</span>} className="glow-cyan">
            <LossLandscape
              pts={pts}
              view={view}
              path={mode === 'normal' ? [s.path[0], theta] : s.path}
              theta={theta}
              star={star}
              jump={mode === 'normal'}
              onPick={(t) => reset(t)}
            />
          </Card>
        )}
      </div>

      <div className="lab-grid lab-grid-3">
        <Card tag="Algorithm A : D → H" title="Learner">
          <Segmented<Mode>
            value={mode}
            onChange={setMode}
            options={[
              { value: 'batch', label: 'Batch GD' },
              { value: 'sgd', label: 'SGD' },
              { value: 'normal', label: 'Normal eq.' },
              { value: 'lwr', label: 'Local (LWR)' },
            ]}
          />
          <div className="controls">
            {iterative && (
              <>
                <Slider label={<>Learning rate <TeX>{'\\alpha'}</TeX></>} value={alpha} min={0.005} max={2.6} log onChange={setAlpha} format={(v) => v.toFixed(3)} />
                <Slider label="Speed (steps / s)" value={speed} min={1} max={600} log onChange={setSpeed} format={(v) => `${Math.round(v)}`} />
                <div className="row gap-s">
                  <button className="btn btn-primary" onClick={() => { if (s.status === 'converged' || s.status === 'diverged') reset(); setRunning((r) => !r); }}>
                    {running ? <><Icon.pause /> Pause</> : <><Icon.play /> {s.iter ? 'Resume' : 'Run'}</>}
                  </button>
                  <button className="btn" onClick={() => { setRunning(false); step(); force(); }} title="Single step"><Icon.step /></button>
                  <button className="btn" onClick={() => reset()} title="Reset"><Icon.reset /></button>
                  <span className={`status status-${status}`}>{status}</span>
                </div>
                {alpha > 1.9 && mode === 'batch' && <p className="note warn">α is large; with the curvature of this J(θ), updates may overshoot and diverge.</p>}
              </>
            )}
            {mode === 'normal' && (
              <div className="normal-eq">
                <TeX block>{`X^\\top X = ${mat(normalMatrices(pts).XtX)}\\quad X^\\top y = ${vec(normalMatrices(pts).Xty)}`}</TeX>
                <TeX block>{`\\theta^\\star = (X^\\top X)^{-1}X^\\top y = ${vec(star ?? [NaN, NaN])}`}</TeX>
                <p className="note">One linear solve, with no learning rate and no iterations. The dashed arrow shows the jump from the start point straight to the minimum.</p>
              </div>
            )}
            {mode === 'lwr' && (
              <>
                <Slider label={<>Bandwidth <TeX>{'\\tau'}</TeX></>} value={tau} min={0.03} max={3} log onChange={setTau} format={(v) => v.toFixed(3)} />
                <Slider label="Query point x" value={query} min={-1} max={1} onChange={setQuery} format={(v) => v.toFixed(2)} />
                <p className="note">Hover the plot to move the query. A small τ gives a very local, wiggly fit; a large τ makes the weights uniform and gives back ordinary least squares (the dashed line).</p>
              </>
            )}
          </div>
        </Card>

        <Card tag="Live" title="State">
          <div className="stats">
            <Stat label={<TeX>{'J(\\theta)'}</TeX>} value={fmt(J, 4)} accent="var(--violet)" />
            <Stat label={<TeX>{'\\theta_0'}</TeX>} value={fmt(theta[0])} accent="var(--cyan)" />
            <Stat label={<TeX>{'\\theta_1'}</TeX>} value={fmt(theta[1])} accent="var(--cyan)" />
            <Stat label={<TeX>{'\\lVert\\nabla J\\rVert'}</TeX>} value={fmt(Math.hypot(...g), 5)} accent="var(--pink)" />
            <Stat label="Iteration" value={iterative ? s.iter.toLocaleString() : '—'} accent="var(--amber)" />
            <Stat label={<TeX>{'J(\\theta^\\star)'}</TeX>} value={star ? fmt(cost(pts, star), 4) : '—'} accent="var(--green)" />
          </div>
          {iterative && <LossCurve losses={s.losses} floor={star ? cost(pts, star) : 0} />}
        </Card>

        <Card tag="Hypothesis" title="Model & update rule">
          <TeX block>{`${mode === 'lwr' ? `\\text{local at } x=${fmt(query, 2)}:\\;` : ''}h_\\theta(x) = ${fmt(theta[0], 3)} ${theta[1] < 0 ? '-' : '+'} ${fmt(Math.abs(theta[1]), 3)}\\,x`}</TeX>
          <div className="rule">
            {mode === 'batch' && <TeX block>{'\\theta_j := \\theta_j + \\alpha\\,\\frac{1}{n}\\sum_{i=1}^{n}\\big(y^{(i)} - h_\\theta(x^{(i)})\\big)\\,x_j^{(i)}'}</TeX>}
            {mode === 'sgd' && <TeX block>{'\\theta_j := \\theta_j + \\alpha\\,\\big(y^{(i)} - h_\\theta(x^{(i)})\\big)\\,x_j^{(i)}'}</TeX>}
            {mode === 'normal' && <TeX block>{'\\nabla_\\theta J = \\tfrac{1}{n}(X^\\top X\\theta - X^\\top y) = 0'}</TeX>}
            {mode === 'lwr' && <TeX block>{'\\theta(x) = (X^\\top W X)^{-1} X^\\top W y'}</TeX>}
          </div>
          <p className="note">
            {mode === 'batch' && 'Every step uses all n examples, so the path follows the true gradient smoothly toward the minimum.'}
            {mode === 'sgd' && 'Each step uses one random example (shown with a ring). It makes fast early progress, but with a fixed α it keeps jittering around θ* instead of settling.'}
            {mode === 'normal' && 'J is a convex quadratic, so setting the gradient to zero gives the unique global minimum in closed form.'}
            {mode === 'lwr' && 'A separate weighted least-squares problem is solved for every query x. This is non-parametric: the model is the whole dataset.'}
          </p>
        </Card>
      </div>
    </div>
  );
}

const mat = (m: number[][]) => `\\begin{bmatrix}${m.map((r) => r.map((v) => fmt(v, 2)).join('&')).join('\\\\')}\\end{bmatrix}`;
const vec = (v: number[]) => `\\begin{bmatrix}${v.map((x) => fmt(x, 3)).join('\\\\')}\\end{bmatrix}`;

/* ------------------------------------------------------------------ */

function RegressionPlot({ pts, setPts, mode, theta, path, lastIdx, tau, query, setQuery, showSq, ols }: {
  pts: Pt[]; setPts: (p: Pt[]) => void; mode: Mode; theta: Theta; path: Theta[]; lastIdx: number;
  tau: number; query: number; setQuery: (x: number) => void; showSq: boolean; ols: Theta | null;
}) {
  const lwr = mode === 'lwr';
  const curve = useMemo(() => {
    if (!lwr) return [];
    const out: [number, number][] = [];
    for (let i = 0; i <= 180; i++) {
      const x = X_DOM[0] + (i / 180) * (X_DOM[1] - X_DOM[0]);
      const t = lwrTheta(pts, x, tau);
      if (t) out.push([x, predict(t, x)]);
    }
    return out;
  }, [pts, tau, lwr]);
  const weights = useMemo(() => (lwr ? lwrWeights(pts, query, tau) : []), [pts, query, tau, lwr]);
  const local = lwr ? lwrTheta(pts, query, tau) : null;

  // ghost lines: up to 10 evenly spaced samples of the path
  const ghosts = path.length > 2 ? Array.from({ length: 10 }, (_, i) => path[Math.floor((i / 10) * (path.length - 1))]) : [];

  return (
    <PlotFrame
      xDom={X_DOM}
      yDom={Y_DOM}
      aspect={0.62}
      minHeight={300}
      xLabel="x"
      yLabel="y"
      className="clickable"
      onMove={(x) => lwr && setQuery(Math.max(-1, Math.min(1, x)))}
      onClick={(x, y, e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const w = r.width, h = r.height;
        const hit = pts.findIndex((p) =>
          Math.hypot(((p.x - x) / (X_DOM[1] - X_DOM[0])) * w, ((p.y - y) / (Y_DOM[1] - Y_DOM[0])) * h) < 10);
        if (hit >= 0) setPts(pts.filter((_, i) => i !== hit));
        else setPts([...pts, { x, y }]);
      }}
    >
      {({ sx, sy }) => {
        const L = (t: Theta) => ({ x1: sx(X_DOM[0]), y1: sy(predict(t, X_DOM[0])), x2: sx(X_DOM[1]), y2: sy(predict(t, X_DOM[1])) });
        return (
          <>
            <defs>
              <linearGradient id="lineGrad" x1="0" x2="1">
                <stop offset="0" stopColor="#a78bfa" />
                <stop offset="0.5" stopColor="#22d3ee" />
                <stop offset="1" stopColor="#f472b6" />
              </linearGradient>
              <linearGradient id="kernGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="#22d3ee" stopOpacity="0.35" />
                <stop offset="1" stopColor="#22d3ee" stopOpacity="0" />
              </linearGradient>
            </defs>

            {lwr && (
              <>
                <path
                  d={'M' + Array.from({ length: 121 }, (_, i) => {
                    const x = X_DOM[0] + (i / 120) * (X_DOM[1] - X_DOM[0]);
                    const w = Math.exp(-((x - query) ** 2) / (2 * tau * tau));
                    return `${sx(x)},${sy(Y_DOM[0] + w * 1.1)}`;
                  }).join('L') + `L${sx(X_DOM[1])},${sy(Y_DOM[0])}L${sx(X_DOM[0])},${sy(Y_DOM[0])}Z`}
                  fill="url(#kernGrad)"
                />
                <line x1={sx(query)} x2={sx(query)} y1={sy(Y_DOM[0])} y2={sy(Y_DOM[1])} className="query-line" />
                {ols && <line {...L(ols)} className="ols-line" />}
                <path d={'M' + curve.map(([x, y]) => `${sx(x)},${sy(y)}`).join('L')} className="fit-line glow" stroke="url(#lineGrad)" />
                {local && (
                  <line
                    x1={sx(query - 0.38)} y1={sy(predict(local, query - 0.38))}
                    x2={sx(query + 0.38)} y2={sy(predict(local, query + 0.38))}
                    className="local-line"
                  />
                )}
                {local && <circle cx={sx(query)} cy={sy(predict(local, query))} r={6} className="query-dot" />}
              </>
            )}

            {!lwr && (
              <>
                {showSq && pts.map((p, i) => {
                  const yh = predict(theta, p.x);
                  const side = Math.abs(sy(yh) - sy(p.y));
                  if (side > 400) return null;
                  return (
                    <rect key={'sq' + i} x={sx(p.x)} y={Math.min(sy(yh), sy(p.y))} width={side} height={side} className="sq-err" />
                  );
                })}
                {pts.map((p, i) => (
                  <line key={'r' + i} x1={sx(p.x)} x2={sx(p.x)} y1={sy(p.y)} y2={sy(predict(theta, p.x))} className="residual" />
                ))}
                {ghosts.map((t, i) => <line key={'g' + i} {...L(t)} className="ghost-line" style={{ opacity: 0.05 + (i / ghosts.length) * 0.18 }} />)}
                <line {...L(theta)} className="fit-line glow" stroke="url(#lineGrad)" />
              </>
            )}

            {pts.map((p, i) => {
              const w = lwr ? weights[i] : 1;
              return (
                <circle
                  key={i}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={lwr ? 2.5 + 4 * w : 4.5}
                  className="pt"
                  style={{ opacity: lwr ? 0.25 + 0.75 * w : 1 }}
                />
              );
            })}
            {lastIdx >= 0 && pts[lastIdx] && (
              <circle key={'pulse' + lastIdx + Math.random()} cx={sx(pts[lastIdx].x)} cy={sy(pts[lastIdx].y)} r={11} className="pulse" />
            )}
          </>
        );
      }}
    </PlotFrame>
  );
}

/* ------------------------------------------------------------------ */

const STOPS: [number, [number, number, number]][] = [
  [0, [8, 9, 28]], [0.18, [28, 22, 74]], [0.4, [76, 29, 149]], [0.62, [168, 40, 160]],
  [0.8, [236, 92, 140]], [0.92, [251, 160, 110]], [1, [253, 230, 160]],
];
function cmap(t: number): [number, number, number] {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i];
      const u = (t - a) / (b - a);
      return [0, 1, 2].map((k) => ca[k] + (cb[k] - ca[k]) * u) as [number, number, number];
    }
  }
  return STOPS[STOPS.length - 1][1];
}

function LossLandscape({ pts, view, path, theta, star, onPick, jump }: {
  pts: Pt[]; view: View; path: Theta[]; theta: Theta; star: Theta | null; onPick: (t: Theta) => void; jump: boolean;
}) {
  const [ref, w] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const h = Math.round(w * 0.9);
  const R = 220;

  useEffect(() => {
    const cv = canvas.current;
    if (!cv) return;
    const ctx = cv.getContext('2d')!;
    const J = costStats(pts);
    const img = ctx.createImageData(R, R);
    const vals = new Float32Array(R * R);
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < R; j++) {
      for (let i = 0; i < R; i++) {
        const a = view.t0[0] + ((i + 0.5) / R) * (view.t0[1] - view.t0[0]);
        const b = view.t1[1] - ((j + 0.5) / R) * (view.t1[1] - view.t1[0]);
        const v = Math.log(J(a, b) + 1e-3);
        vals[j * R + i] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    const BANDS = 16;
    const band = (k: number) => Math.floor(((vals[k] - lo) / (hi - lo + 1e-9)) * BANDS);
    for (let j = 0; j < R; j++) {
      for (let i = 0; i < R; i++) {
        const k = j * R + i;
        const t = (vals[k] - lo) / (hi - lo + 1e-9);
        let [r, g, b] = cmap(Math.pow(t, 0.9));
        const edge = (i < R - 1 && band(k) !== band(k + 1)) || (j < R - 1 && band(k) !== band(k + R));
        if (edge) { r = r * 0.55 + 255 * 0.45; g = g * 0.55 + 255 * 0.45; b = b * 0.55 + 255 * 0.45; }
        img.data[k * 4] = r; img.data[k * 4 + 1] = g; img.data[k * 4 + 2] = b; img.data[k * 4 + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [pts, view, w]);

  const sx = (a: number) => ((a - view.t0[0]) / (view.t0[1] - view.t0[0])) * w;
  const sy = (b: number) => ((view.t1[1] - b) / (view.t1[1] - view.t1[0])) * h;
  const clampPt = (t: Theta): Theta => [Math.max(-1e4, Math.min(1e4, t[0])), Math.max(-1e4, Math.min(1e4, t[1]))];
  const d = path.map((t) => clampPt(t)).map((t, i) => `${i ? 'L' : 'M'}${sx(t[0]).toFixed(1)},${sy(t[1]).toFixed(1)}`).join('');

  return (
    <div ref={ref} className="landscape" style={{ height: h || undefined }}>
      <canvas ref={canvas} width={R} height={R} style={{ width: w, height: h }} />
      {w > 0 && (
        <svg
          width={w}
          height={h}
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const a = view.t0[0] + ((e.clientX - r.left) / w) * (view.t0[1] - view.t0[0]);
            const b = view.t1[1] - ((e.clientY - r.top) / h) * (view.t1[1] - view.t1[0]);
            onPick([a, b]);
          }}
        >
          <defs>
            <linearGradient id="pathGrad" x1="0" x2="1" y1="0" y2="1">
              <stop offset="0" stopColor="#fff" stopOpacity="0.5" />
              <stop offset="1" stopColor="#22d3ee" />
            </linearGradient>
            <filter id="glow"><feGaussianBlur stdDeviation="3" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
          </defs>
          <path d={d} className={`gd-path ${jump ? 'jump' : ''}`} />
          {path.length < 300 && !jump && path.map((t, i) => <circle key={i} cx={sx(t[0])} cy={sy(t[1])} r={2} className="gd-dot" />)}
          {path[0] && <circle cx={sx(path[0][0])} cy={sy(path[0][1])} r={5} className="start-dot" />}
          {star && (
            <g transform={`translate(${sx(star[0])},${sy(star[1])})`} className="star">
              <path d="M0,-9 L2.6,-2.6 L9,0 L2.6,2.6 L0,9 L-2.6,2.6 L-9,0 L-2.6,-2.6Z" />
            </g>
          )}
          <circle cx={sx(clampPt(theta)[0])} cy={sy(clampPt(theta)[1])} r={7} className="theta-dot" filter="url(#glow)" />
          <text x={w - 10} y={h - 10} textAnchor="end" className="ls-label">θ0 →</text>
          <text x={10} y={20} className="ls-label">↑ θ1</text>
          <text x={10} y={h - 10} className="ls-legend">◆ minimum   ● start</text>
        </svg>
      )}
    </div>
  );
}

function LossCurve({ losses, floor }: { losses: number[]; floor: number }) {
  const [ref, w] = useSize<HTMLDivElement>();
  const h = 96;
  if (losses.length < 2) return <div ref={ref} className="loss-curve empty">Press Run to watch J(θ) fall</div>;
  const N = losses.length;
  const stride = Math.max(1, Math.floor(N / 300));
  const vals = losses.filter((_, i) => i % stride === 0 || i === N - 1).map((v) => Math.log10(Math.max(1e-8, Math.min(1e8, v - floor + 1e-6))));
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const X = (i: number) => (i / (vals.length - 1)) * (w - 4) + 2;
  const Y = (v: number) => h - 6 - ((v - lo) / (hi - lo + 1e-9)) * (h - 12);
  const d = vals.map((v, i) => `${i ? 'L' : 'M'}${X(i)},${Y(v)}`).join('');
  return (
    <div ref={ref} className="loss-curve">
      <span className="lc-label">log(J − J*) vs. iteration</span>
      {w > 0 && (
        <svg width={w} height={h}>
          <defs>
            <linearGradient id="lcFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="#a78bfa" stopOpacity="0.35" />
              <stop offset="1" stopColor="#a78bfa" stopOpacity="0" />
            </linearGradient>
          </defs>
          <path d={`${d}L${X(vals.length - 1)},${h}L${X(0)},${h}Z`} fill="url(#lcFill)" />
          <path d={d} fill="none" stroke="#c4b5fd" strokeWidth={1.8} />
        </svg>
      )}
    </div>
  );
}

function KernelView({ pts, query, tau }: { pts: Pt[]; query: number; tau: number }) {
  const w = lwrWeights(pts, query, tau);
  const local = lwrTheta(pts, query, tau);
  const ess = w.reduce((a, b) => a + b, 0);
  return (
    <>
      <PlotFrame xDom={X_DOM} yDom={[-0.08, 1.12]} aspect={0.62} minHeight={240} yTicks={[0, 0.5, 1]} xLabel="x" yLabel="w">
        {({ sx, sy }) => (
          <>
            <path
              d={'M' + Array.from({ length: 161 }, (_, i) => {
                const x = X_DOM[0] + (i / 160) * (X_DOM[1] - X_DOM[0]);
                return `${sx(x)},${sy(Math.exp(-((x - query) ** 2) / (2 * tau * tau)))}`;
              }).join('L')}
              className="kernel-curve"
            />
            {pts.map((p, i) => (
              <g key={i}>
                <line x1={sx(p.x)} x2={sx(p.x)} y1={sy(0)} y2={sy(w[i])} className="stem" style={{ opacity: 0.25 + 0.75 * w[i] }} />
                <circle cx={sx(p.x)} cy={sy(w[i])} r={3.5} className="stem-dot" style={{ opacity: 0.3 + 0.7 * w[i] }} />
              </g>
            ))}
            <line x1={sx(query)} x2={sx(query)} y1={sy(-0.1)} y2={sy(1.2)} className="query-line" />
          </>
        )}
      </PlotFrame>
      <div className="stats mt">
        <Stat label="Query x" value={fmt(query, 2)} accent="var(--cyan)" />
        <Stat label="Σ w (effective n)" value={fmt(ess, 1)} accent="var(--violet)" />
        <Stat label="Local θ" value={local ? `${fmt(local[0], 2)}, ${fmt(local[1], 2)}` : 'singular'} accent="var(--pink)" />
      </div>
    </>
  );
}
