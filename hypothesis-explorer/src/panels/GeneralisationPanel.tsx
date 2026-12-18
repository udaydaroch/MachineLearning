import { useMemo, useState } from 'react';
import { buildTree, predictTree } from '../ml/tree';
import { lwrPredict, type Pt } from '../ml/linear';
import { noisySample, truth } from '../ml/data';
import { linearBits, log10Bound, samplesNeeded, treeBits } from '../ml/bounds';
import { PlotFrame } from '../components/PlotFrame';
import { Card, fmt, Icon, Segmented, Slider, Stat, TeX } from '../components/ui';

type Lab = 'overfit' | 'bound' | 'bias';

export default function GeneralisationPanel() {
  const [lab, setLab] = useState<Lab>('overfit');
  return (
    <div className="lab">
      <div className="sublab-switch">
        <Segmented<Lab>
          value={lab}
          onChange={setLab}
          options={[
            { value: 'overfit', label: '① Over- vs underfitting' },
            { value: 'bound', label: '② Capacity & Hoeffding' },
            { value: 'bias', label: '③ Why inductive bias' },
          ]}
        />
      </div>
      <div key={lab} className="fade-in">
        {lab === 'overfit' && <OverfitLab />}
        {lab === 'bound' && <BoundLab />}
        {lab === 'bias' && <BiasLab />}
      </div>
    </div>
  );
}

/* ================================================================== */

const TAUS = Array.from({ length: 13 }, (_, i) => 2 * Math.pow(0.012 / 2, i / 12));
const mse = (pts: Pt[], f: (x: number) => number) => pts.reduce((s, p) => s + (f(p.x) - p.y) ** 2, 0) / Math.max(1, pts.length);

function OverfitLab() {
  const [model, setModel] = useState<'tree' | 'lwr'>('tree');
  const [n, setN] = useState(70);
  const [noise, setNoise] = useState(0.25);
  const [seed, setSeed] = useState(11);
  const [k, setK] = useState(3);

  const { train, test } = useMemo(() => noisySample(n, noise, seed), [n, noise, seed]);
  const predictors = useMemo(() => {
    return Array.from({ length: 13 }, (_, i) => {
      if (model === 'tree') {
        const t = buildTree(train.map((p) => ({ x: [p.x], y: p.y })), { criterion: 'variance', maxDepth: i, minLeaf: 1, K: 1, box: [[-1, 1]] });
        return (x: number) => predictTree(t.root, [x]);
      }
      const mean = train.reduce((s, p) => s + p.y, 0) / Math.max(1, train.length);
      return (x: number) => lwrPredict(train, x, TAUS[i]) ?? mean;
    });
  }, [train, model]);
  const curves = useMemo(
    () => predictors.map((f) => ({ train: mse(train, f), test: mse(test, f) })),
    [predictors, train, test],
  );
  const best = curves.reduce((b, c, i) => (c.test < curves[b].test ? i : b), 0);
  const f = predictors[k];
  const label = (i: number) => (model === 'tree' ? `depth ${i}` : `τ = ${TAUS[i].toFixed(3)}`);

  const yMax = Math.min(1.2, Math.max(noise * noise * 2.5, ...curves.map((c) => c.test)) * 1.1);

  return (
    <>
      <div className="lab-grid lab-grid-2">
        <Card tag="D_train ∪ D_test" title="Fit on training data, judged on test data" className="glow-violet">
          <PlotFrame xDom={[-1.05, 1.05]} yDom={[-1.7, 1.7]} aspect={0.6} minHeight={300} xLabel="x" yLabel="y">
            {({ sx, sy }) => {
              const xs = Array.from({ length: 401 }, (_, i) => -1.05 + (i / 400) * 2.1);
              return (
                <>
                  <path d={'M' + xs.map((x) => `${sx(x)},${sy(truth(x))}`).join('L')} className="truth-line" />
                  <path d={'M' + xs.map((x) => `${sx(x)},${sy(f(x))}`).join('L')} className="fit-line glow" stroke="url(#ofGrad)" />
                  <defs>
                    <linearGradient id="ofGrad" x1="0" x2="1">
                      <stop offset="0" stopColor="#a78bfa" /><stop offset="0.5" stopColor="#22d3ee" /><stop offset="1" stopColor="#f472b6" />
                    </linearGradient>
                  </defs>
                  {test.map((p, i) => <circle key={'te' + i} cx={sx(p.x)} cy={sy(p.y)} r={4.5} className="test-pt" />)}
                  {train.map((p, i) => <circle key={'tr' + i} cx={sx(p.x)} cy={sy(p.y)} r={4} className="pt" />)}
                </>
              );
            }}
          </PlotFrame>
          <div className="legend mt">
            <span><i className="dot-train" />train (70%)</span>
            <span><i className="dot-test" />test (30%)</span>
            <span><i className="dash-truth" />true function</span>
            <span><i style={{ background: 'linear-gradient(90deg,#a78bfa,#22d3ee,#f472b6)' }} />h* ({label(k)})</span>
          </div>
        </Card>

        <Card tag="E_D(h) vs. complexity" title="The generalisation gap" className="glow-cyan" right={<span className="hint">Click the chart to choose a model</span>}>
          <PlotFrame
            xDom={[-0.5, 12.5]}
            yDom={[0, yMax]}
            aspect={0.6}
            minHeight={300}
            xTicks={[0, 2, 4, 6, 8, 10, 12]}
            xLabel={model === 'tree' ? 'max depth →' : 'smaller τ →'}
            yLabel="MSE"
            className="clickable"
            onClick={(x) => setK(Math.max(0, Math.min(12, Math.round(x))))}
          >
            {({ sx, sy, h }) => {
              const line = (key: 'train' | 'test') => curves.map((c, i) => `${i ? 'L' : 'M'}${sx(i)},${sy(Math.min(yMax, c[key]))}`).join('');
              return (
                <>
                  <rect x={sx(best + 0.5)} y={0} width={sx(12.5) - sx(best + 0.5)} height={h} className="zone-over" />
                  <rect x={sx(-0.5)} y={0} width={sx(best - 0.5) - sx(-0.5)} height={h} className="zone-under" />
                  <text x={sx(best + 0.5) + 8} y={34} className="zone-label over">overfitting →</text>
                  {best > 0 && <text x={sx(best - 0.5) - 8} y={34} textAnchor="end" className="zone-label under">← underfitting</text>}
                  <line x1={sx(-0.5)} x2={sx(12.5)} y1={sy(noise * noise)} y2={sy(noise * noise)} className="noise-floor" />
                  <text x={sx(12.5) - 6} y={sy(noise * noise) - 6} textAnchor="end" className="noise-label">noise floor σ²</text>
                  <line x1={sx(k)} x2={sx(k)} y1={0} y2={h} className="k-line" />
                  <path d={line('train')} className="curve-train" />
                  <path d={line('test')} className="curve-test" />
                  {curves.map((c, i) => (
                    <g key={i}>
                      <circle cx={sx(i)} cy={sy(Math.min(yMax, c.train))} r={i === k ? 6 : 3.5} className="cdot-train" />
                      <circle cx={sx(i)} cy={sy(Math.min(yMax, c.test))} r={i === k ? 6 : 3.5} className="cdot-test" />
                    </g>
                  ))}
                </>
              );
            }}
          </PlotFrame>
          <div className="legend mt">
            <span><i style={{ background: 'var(--violet)' }} />training error E_D(h)</span>
            <span><i style={{ background: 'var(--pink)' }} />test error ≈ E(h)</span>
          </div>
        </Card>
      </div>

      <div className="lab-grid lab-grid-3">
        <Card tag="Hypothesis class" title="Model">
          <Segmented value={model} onChange={(v) => { setModel(v); setK(3); }} options={[{ value: 'tree', label: 'Regression tree' }, { value: 'lwr', label: 'Locally weighted' }]} />
          <div className="controls">
            <Slider label={model === 'tree' ? 'Max depth' : 'Complexity (smaller τ)'} value={k} min={0} max={12} step={1} onChange={setK} format={(v) => label(v)} />
          </div>
        </Card>
        <Card tag="Sampling" title="Data">
          <div className="controls">
            <Slider label="Sample size n" value={n} min={15} max={300} step={1} onChange={setN} />
            <Slider label="Noise σ" value={noise} min={0} max={0.6} step={0.01} onChange={setNoise} format={(v) => v.toFixed(2)} />
            <button className="btn" onClick={() => setSeed(seed + 1)}><Icon.shuffle /> Draw a new sample</button>
          </div>
        </Card>
        <Card tag="Readout" title="Errors">
          <div className="stats">
            <Stat label="Train MSE" value={fmt(curves[k].train, 4)} accent="var(--violet)" />
            <Stat label="Test MSE" value={fmt(curves[k].test, 4)} accent="var(--pink)" />
            <Stat label="Gap" value={fmt(curves[k].test - curves[k].train, 4)} accent="var(--amber)" />
            <Stat label="Best on test" value={label(best)} accent="var(--green)" />
          </div>
          <p className="note">Training error keeps falling as H grows, but test error turns back up once the model starts fitting noise. Increase n and the gap shrinks.</p>
        </Card>
      </div>
    </>
  );
}

/* ================================================================== */

type HKind = 'fixed' | 'linear' | 'tree' | 'bits';

function BoundLab() {
  const [eps, setEps] = useState(0.05);
  const [delta, setDelta] = useState(0.05);
  const [kind, setKind] = useState<HKind>('tree');
  const [d, setD] = useState(10);
  const [depth, setDepth] = useState(4);
  const [rawBits, setRawBits] = useState(100);

  const bits = kind === 'fixed' ? 0 : kind === 'linear' ? linearBits(d) : kind === 'tree' ? treeBits(depth, d) : rawBits;
  const need = samplesNeeded(eps, delta, bits);
  const needSingle = samplesNeeded(eps, delta, 0);
  const nMax = Math.max(need * 1.5, 100);
  const refs = [0, 16, 64, 256, 1024].filter((b) => b !== bits);

  const curve = (b: number, sx: (v: number) => number, sy: (v: number) => number) => {
    const pts: string[] = [];
    for (let i = 0; i <= 200; i++) {
      const n = (i / 200) * nMax;
      const lg = Math.max(-8.2, Math.min(0, log10Bound(eps, n, b)));
      pts.push(`${i ? 'L' : 'M'}${sx(n)},${sy(lg)}`);
    }
    return pts.join('');
  };

  return (
    <>
      <div className="lab-grid lab-grid-2">
        <Card tag="P[|E(h*) − E_D(h*)| > ε] ≤ 2|H|e^(−2ε²n)" title="How many samples does generalisation need?" className="glow-violet">
          <PlotFrame
            xDom={[0, nMax]}
            yDom={[-8.2, 0.3]}
            aspect={0.58}
            minHeight={300}
            yTicks={[-2, -4, -6, -8]}
            tickFmt={(v) => (v < 0 ? `1e${v}` : v >= 1000 ? `${+(v / 1000).toFixed(1)}k` : `${v}`)}
            xLabel="sample size n →"
            yLabel="bound on failure probability"
          >
            {({ sx, sy }) => (
              <>
                {refs.map((b) => (
                  <g key={b}>
                    <path d={curve(b, sx, sy)} className="ref-curve" />
                  </g>
                ))}
                <line x1={sx(0)} x2={sx(nMax)} y1={sy(Math.log10(delta))} y2={sy(Math.log10(delta))} className="delta-line" />
                <text x={sx(nMax) - 8} y={sy(Math.log10(delta)) - 7} textAnchor="end" className="delta-label">δ = {delta}</text>
                <path d={curve(bits, sx, sy)} className="main-curve glow" />
                <line x1={sx(need)} x2={sx(need)} y1={sy(0.3)} y2={sy(-8.2)} className="need-line" />
                <circle cx={sx(need)} cy={sy(Math.log10(delta))} r={6} className="need-dot" />
                <text x={sx(need) + 8} y={sy(-7.6)} className="need-label">n = {need.toLocaleString()}</text>
              </>
            )}
          </PlotFrame>
          <div className="legend mt">
            <span><i style={{ background: 'linear-gradient(90deg,#a78bfa,#f472b6)' }} />your H (b = {bits.toLocaleString()} bits)</span>
            <span><i style={{ background: 'rgba(255,255,255,.25)' }} />reference: b ∈ {'{'}0, 16, 64, 256, 1024{'}'}</span>
          </div>
        </Card>

        <Card tag="|H| ≤ |C| ≤ 2^b" title="Capacity from description length" className="glow-cyan">
          <Segmented<HKind>
            small
            value={kind}
            onChange={setKind}
            options={[
              { value: 'fixed', label: 'Fixed h' },
              { value: 'linear', label: 'Linear' },
              { value: 'tree', label: 'Tree' },
              { value: 'bits', label: 'Custom b' },
            ]}
          />
          <div className="controls">
            {(kind === 'linear' || kind === 'tree') && <Slider label="Features d" value={d} min={1} max={200} step={1} onChange={setD} />}
            {kind === 'tree' && <Slider label="Tree depth D" value={depth} min={1} max={12} step={1} onChange={setDepth} />}
            {kind === 'bits' && <Slider label="Bits b" value={rawBits} min={1} max={10000} log onChange={(v) => setRawBits(Math.round(v))} format={(v) => `${Math.round(v)}`} />}
            <Slider label={<>Tolerance <TeX>{'\\epsilon'}</TeX></>} value={eps} min={0.005} max={0.3} log onChange={setEps} format={(v) => v.toFixed(3)} />
            <Slider label={<>Confidence <TeX>{'\\delta'}</TeX></>} value={delta} min={0.0001} max={0.3} log onChange={setDelta} format={(v) => v.toPrecision(2)} />
          </div>
          <div className="bits-explain">
            {kind === 'fixed' && <TeX>{'|\\mathcal H| = 1 \\Rightarrow b = 0'}</TeX>}
            {kind === 'linear' && <TeX>{`b = (d+1)\\times 32 = ${bits}`}</TeX>}
            {kind === 'tree' && <TeX>{`b = \\underbrace{(2^D-1)}_{\\text{internal}}(\\lceil\\log_2 d\\rceil + 8) + \\underbrace{2^D}_{\\text{leaves}} = ${bits.toLocaleString()}`}</TeX>}
            {kind === 'bits' && <TeX>{`|\\mathcal H| \\le 2^{${bits}}`}</TeX>}
          </div>
        </Card>
      </div>

      <div className="lab-grid lab-grid-3">
        <Card className="hero-number">
          <span className="eyebrow">Samples needed</span>
          <div className="big-number">{need.toLocaleString()}</div>
          <TeX block>{'n \\;\\ge\\; \\frac{b\\ln 2 + \\ln(2/\\delta)}{2\\epsilon^2}'}</TeX>
        </Card>
        <Card className="hero-number">
          <span className="eyebrow">Cost of choosing from H</span>
          <div className="big-number small">×{(need / needSingle).toFixed(1)}</div>
          <p className="note">compared with evaluating one fixed hypothesis ({needSingle.toLocaleString()} samples). That extra factor is the price of the union bound over |H|.</p>
        </Card>
        <Card className="hero-number">
          <span className="eyebrow">Interpretation</span>
          <p className="note big">
            With probability at least <b>{((1 - delta) * 100).toPrecision(4)}%</b>, the hypothesis selected by ERM has a true error within <b>±{eps}</b> of its training error, provided you have at least {need.toLocaleString()} samples.
          </p>
        </Card>
      </div>
    </>
  );
}

/* ================================================================== */

const N = 8;
type HSpace = 'all' | 'threshold' | 'interval';
const H_FUNCS: Record<HSpace, number[]> = {
  all: Array.from({ length: 256 }, (_, i) => i),
  threshold: Array.from({ length: N + 1 }, (_, t) => { let m = 0; for (let i = t; i < N; i++) m |= 1 << i; return m; }),
  interval: [0, ...Array.from({ length: N }, (_, a) => Array.from({ length: N - a }, (_, j) => {
    let m = 0; for (let i = a; i <= a + j; i++) m |= 1 << i; return m;
  })).flat()],
};

function BiasLab() {
  const [labels, setLabels] = useState<(-1 | 0 | 1)[]>([0, 0, -1, -1, -1, 1, -1, 1]);
  const [space, setSpace] = useState<HSpace>('all');

  const inH = useMemo(() => new Set(H_FUNCS[space]), [space]);
  const consistent = (f: number) => labels.every((l, i) => l === -1 || ((f >> i) & 1) === l);
  const V = H_FUNCS[space].filter(consistent);
  const observed = labels.filter((l) => l !== -1).length;
  const votes = labels.map((_, i) => (V.length ? V.filter((f) => (f >> i) & 1).length / V.length : NaN));
  const cycle = (i: number) => setLabels(labels.map((l, j) => (j === i ? (l === -1 ? 0 : l === 0 ? 1 : -1) : l)) as (-1 | 0 | 1)[]);

  return (
    <>
      <div className="lab-grid lab-grid-2">
        <Card tag={`|X| = ${N}, Y = {0,1}`} title="Label some inputs, then predict the rest" className="glow-violet">
          <div className="bias-inputs">
            {labels.map((l, i) => {
              const v = votes[i];
              return (
                <div key={i} className="bias-col">
                  <button className={`bias-x state-${l}`} onClick={() => cycle(i)}>
                    <span className="bx-name">x{i + 1}</span>
                    <span className="bx-val">{l === -1 ? '?' : l}</span>
                  </button>
                  <div className="vote">
                    <div className="vote-fill" style={{ height: `${(Number.isNaN(v) ? 0 : v) * 100}%` }} />
                    <span>{Number.isNaN(v) ? '—' : `${Math.round(v * 100)}%`}</span>
                  </div>
                  <span className="vote-cap">{l === -1 ? 'P(h=1)' : 'observed'}</span>
                </div>
              );
            })}
          </div>
          <p className="note">
            Click an input to cycle it through <b>?</b> → <b>0</b> → <b>1</b>. Each bar shows the fraction of hypotheses in the version space <TeX>{'\\mathcal V'}</TeX> that predict 1 for that input.
            {space === 'all' && observed < N && <> With <TeX>{'\\mathcal H = \\mathcal F'}</TeX>, every unseen input sits at exactly <b className="pink">50%</b>: the data says nothing about it.</>}
            {space !== 'all' && V.length > 0 && <> Restricting H makes the version space commit to answers for unseen inputs. That is inductive bias.</>}
            {V.length === 0 && <> <b className="pink">The version space is empty:</b> no hypothesis in H fits these labels (the realisability assumption fails).</>}
          </p>
        </Card>

        <Card tag="F = {f : X → Y}" title={`All ${2 ** N} functions`} className="glow-cyan">
          <Segmented<HSpace>
            small
            value={space}
            onChange={setSpace}
            options={[
              { value: 'all', label: 'H = F' },
              { value: 'threshold', label: 'Thresholds' },
              { value: 'interval', label: 'Intervals' },
            ]}
          />
          <FunctionGrid inH={inH} consistent={consistent} />
          <div className="legend mt">
            <span><i style={{ background: 'rgba(255,255,255,.08)' }} />not in H</span>
            <span><i style={{ background: 'rgba(167,139,250,.35)' }} />in H, inconsistent</span>
            <span><i style={{ background: 'linear-gradient(90deg,#22d3ee,#a78bfa)' }} />in version space V</span>
          </div>
        </Card>
      </div>
      <div className="lab-grid lab-grid-3">
        <Card className="hero-number">
          <span className="eyebrow">|H|</span>
          <div className="big-number small">{H_FUNCS[space].length}</div>
          <p className="note">{space === 'all' ? 'every possible labelling: 2^N' : space === 'threshold' ? 'h(x) = [x ≥ t]' : 'h(x) = [a ≤ x ≤ b]'}</p>
        </Card>
        <Card className="hero-number">
          <span className="eyebrow">|V| consistent with D</span>
          <div className="big-number small">{V.length}</div>
          {space === 'all' && <TeX block>{`|\\mathcal V| = 2^{N-n} = 2^{${N}-${observed}} = ${2 ** (N - observed)}`}</TeX>}
        </Card>
        <Card className="hero-number">
          <span className="eyebrow">Takeaway</span>
          <p className="note big">Without restricting H, consistency with the data alone cannot do better than random guessing on unseen inputs. Learning needs an assumption.</p>
        </Card>
      </div>
    </>
  );
}

function FunctionGrid({ inH, consistent }: { inH: Set<number>; consistent: (f: number) => boolean }) {
  const cell = 5, gap = 1, fw = N * (cell + gap) + 6, fh = cell + 8;
  const cols = 16;
  return (
    <div className="fgrid-wrap">
      <svg viewBox={`0 0 ${cols * fw} ${16 * fh}`} className="fgrid">
        {Array.from({ length: 256 }, (_, f) => {
          const h = inH.has(f);
          const v = h && consistent(f);
          const gx = (f % cols) * fw, gy = Math.floor(f / cols) * fh;
          return (
            <g key={f} transform={`translate(${gx},${gy})`} className={v ? 'fv' : h ? 'fh' : 'fo'}>
              {v && <rect x={-1.5} y={-1.5} width={N * (cell + gap) + 2} height={cell + 3} rx={2} className="fv-glow" />}
              {Array.from({ length: N }, (_, i) => (
                <rect key={i} x={i * (cell + gap)} y={0} width={cell} height={cell} rx={1} className={(f >> i) & 1 ? 'b1' : 'b0'} />
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
