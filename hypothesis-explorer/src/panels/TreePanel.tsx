import { useEffect, useMemo, useState } from 'react';
import { buildTree, internalOf, isExpanded, leavesOf, predictTree, type Criterion, type Sample, type TreeNode } from '../ml/tree';
import { classPresets, rng } from '../ml/data';
import { PlotFrame } from '../components/PlotFrame';
import { Card, fmt, Icon, Segmented, Slider, Stat, TeX, useSize } from '../components/ui';

export const CLASS_COLORS = ['#a78bfa', '#22d3ee', '#f472b6'];
const DOM: [number, number] = [-1, 1];
const FEAT = ['x₁', 'x₂'];

const STOP_TEXT: Record<string, string> = {
  pure: 'all examples share one label',
  'max-depth': 'maximum depth reached',
  'min-leaf': 'too few examples to split',
  'no-gain': 'no split gives positive impurity reduction',
};

export default function TreePanel() {
  const [presetKey, setPresetKey] = useState('blobs');
  const [seed, setSeed] = useState(3);
  const [data, setData] = useState<Sample[]>(() => classPresets.blobs.make(rng(3)));
  const [cls, setCls] = useState(0);
  const [criterion, setCriterion] = useState<Criterion>('gini');
  const [maxDepth, setMaxDepth] = useState(6);
  const [minLeaf, setMinLeaf] = useState(1);
  const [step, setStep] = useState(Infinity);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<number | null>(null);

  const tree = useMemo(
    () => buildTree(data, { criterion, maxDepth, minLeaf, K: 3, box: [DOM, DOM] }),
    [data, criterion, maxDepth, minLeaf],
  );
  const s = Math.min(step, tree.expansions);

  useEffect(() => { setStep(Infinity); setPlaying(false); setHover(null); }, [tree]);
  useEffect(() => {
    if (!playing) return;
    if (s >= tree.expansions) { setPlaying(false); return; }
    const id = setTimeout(() => setStep(s + 1), 520);
    return () => clearTimeout(id);
  }, [playing, s, tree.expansions]);

  const leaves = leavesOf(tree.root, s);
  const internal = internalOf(tree.root, s);
  const acc = data.length ? data.filter((d) => predictTree(tree.root, d.x, s) === d.y).length / data.length : 0;
  const depth = leaves.reduce((m, l) => Math.max(m, l.depth), 0);
  const nextNode = tree.nodes.find((n) => n.expandOrder === s);
  const hovered = hover !== null ? tree.nodes.find((n) => n.id === hover) : undefined;
  const focus = hovered ?? nextNode ?? tree.root;

  const loadPreset = (k: string, sd = seed) => { setPresetKey(k); setData(classPresets[k].make(rng(sd))); };

  return (
    <div className="lab">
      <div className="lab-grid lab-grid-2">
        <Card
          tag="h_T : ℝ² → {0,1,2}"
          title="Input space partition"
          className="glow-violet"
          right={
            <div className="row gap-s">
              <span className="hint">Click to add</span>
              <div className="class-pick">
                {CLASS_COLORS.map((c, k) => (
                  <button key={k} className={cls === k ? 'on' : ''} style={{ ['--c' as string]: c }} onClick={() => setCls(k)} aria-label={`class ${k}`} />
                ))}
              </div>
            </div>
          }
        >
          <PartitionPlot
            data={data}
            setData={setData}
            cls={cls}
            leaves={leaves}
            internal={internal}
            focus={focus}
            preview={nextNode && !hovered ? nextNode : undefined}
            newest={s - 1}
          />
          <div className="row wrap gap-s mt">
            {Object.entries(classPresets).map(([k, p]) => (
              <button key={k} className={`chip ${presetKey === k ? 'on' : ''}`} onClick={() => loadPreset(k)}>{p.label}</button>
            ))}
            <button className="chip ghost" onClick={() => { const n = seed + 1; setSeed(n); loadPreset(presetKey, n); }}><Icon.shuffle /> Resample</button>
            <button className="chip ghost" onClick={() => setData([])}><Icon.trash /> Clear</button>
          </div>
        </Card>

        <Card tag="Greedy step" title={focus === tree.root && !nextNode && !hovered ? 'Root split inspector' : `Node #${focus.id} inspector`} className="glow-cyan">
          <NodeInspector node={focus} limit={s} criterion={criterion} />
        </Card>
      </div>

      <div className="lab-grid lab-grid-tree">
        <Card tag="Construction" title="Grow the tree">
          <Segmented<Criterion>
            value={criterion}
            onChange={setCriterion}
            options={[
              { value: 'gini', label: 'Gini' },
              { value: 'entropy', label: 'Entropy' },
              { value: 'misclass', label: 'Misclass.' },
            ]}
          />
          <div className="controls">
            <Slider label="Max depth" value={maxDepth} min={1} max={14} step={1} onChange={setMaxDepth} />
            <Slider label="Min examples per leaf" value={minLeaf} min={1} max={25} step={1} onChange={setMinLeaf} />
            <Slider
              label="Splits made"
              value={s}
              min={0}
              max={Math.max(1, tree.expansions)}
              step={1}
              onChange={(v) => { setPlaying(false); setStep(v); }}
              format={(v) => `${v} / ${tree.expansions}`}
            />
            <div className="row gap-s">
              <button className="btn" onClick={() => { setPlaying(false); setStep(0); }} title="Back to root"><Icon.start /></button>
              <button className="btn btn-primary" onClick={() => { if (s >= tree.expansions) setStep(0); setPlaying((p) => !p); }}>
                {playing ? <><Icon.pause /> Pause</> : <><Icon.play /> Replay greedy</>}
              </button>
              <button className="btn" onClick={() => { setPlaying(false); setStep(Math.min(tree.expansions, s + 1)); }} title="Next split"><Icon.step /></button>
            </div>
          </div>
          <div className="stats mt">
            <Stat label="Train accuracy" value={`${(acc * 100).toFixed(1)}%`} accent="var(--green)" />
            <Stat label="Leaves L" value={leaves.length} accent="var(--violet)" />
            <Stat label="Depth" value={depth} accent="var(--cyan)" />
            <Stat label="n" value={data.length} accent="var(--amber)" />
          </div>
          {criterion === 'misclass' && (
            <p className="note warn">Misclassification error only looks at the majority class, so many useful splits score zero gain and growth stops early. Try XOR to see it.</p>
          )}
        </Card>

        <Card tag="T = (j, (A_r), (T_r))" title="Tree" right={<span className="hint">Hover nodes</span>}>
          <TreeDiagram root={tree.root} limit={s} hover={hover} setHover={setHover} />
        </Card>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */

function PartitionPlot({ data, setData, cls, leaves, internal, focus, preview, newest }: {
  data: Sample[]; setData: (d: Sample[]) => void; cls: number; leaves: TreeNode[]; internal: TreeNode[];
  focus: TreeNode; preview?: TreeNode; newest: number;
}) {
  return (
    <PlotFrame
      xDom={DOM}
      yDom={DOM}
      aspect={0.78}
      minHeight={320}
      maxHeight={560}
      grid={false}
      pad={10}
      className="clickable"
      onClick={(x, y) => setData([...data, { x: [x, y], y: cls }])}
      onContext={(x, y) => {
        let best = -1, bd = 0.05;
        data.forEach((d, i) => { const dd = Math.hypot(d.x[0] - x, d.x[1] - y); if (dd < bd) { bd = dd; best = i; } });
        if (best >= 0) setData(data.filter((_, i) => i !== best));
      }}
    >
      {({ sx, sy }) => {
        const rect = (n: TreeNode) => ({
          x: sx(n.box[0][0]), y: sy(n.box[1][1]),
          width: sx(n.box[0][1]) - sx(n.box[0][0]), height: sy(n.box[1][0]) - sy(n.box[1][1]),
        });
        const splitLine = (n: TreeNode) => {
          const { feature: f, threshold: t } = n.split!;
          return f === 0
            ? { x1: sx(t), x2: sx(t), y1: sy(n.box[1][0]), y2: sy(n.box[1][1]) }
            : { y1: sy(t), y2: sy(t), x1: sx(n.box[0][0]), x2: sx(n.box[0][1]) };
        };
        return (
          <>
            {leaves.map((l) => {
              const purity = l.n ? Math.max(...l.counts) / l.n : 0;
              return (
                <rect
                  key={'l' + l.id}
                  {...rect(l)}
                  className="region"
                  fill={CLASS_COLORS[l.value]}
                  style={{ fillOpacity: l.n ? 0.07 + 0.2 * purity : 0.03 }}
                />
              );
            })}
            {internal.map((n) => (
              <line key={'s' + n.id} {...splitLine(n)} className={`split-line ${n.expandOrder === newest ? 'fresh' : ''}`} />
            ))}
            {preview?.split && <line {...splitLine(preview)} className="split-preview" />}
            <rect {...rect(focus)} className="focus-box" />
            {data.map((d, i) => (
              <circle key={i} cx={sx(d.x[0])} cy={sy(d.x[1])} r={4} className="cpt" fill={CLASS_COLORS[d.y]} />
            ))}
          </>
        );
      }}
    </PlotFrame>
  );
}

/* ------------------------------------------------------------------ */

function NodeInspector({ node, limit, criterion }: { node: TreeNode; limit: number; criterion: Criterion }) {
  const total = node.counts.reduce((a, b) => a + b, 0);
  const expanded = isExpanded(node, limit);
  const willSplit = !!node.split;
  const impName = { gini: 'Gini', entropy: 'Entropy', misclass: 'Misclass.', variance: 'Variance' }[criterion];
  return (
    <div className="inspector">
      <div className="row gap-m wrap">
        <Stat label="|Q|" value={node.n} accent="var(--amber)" />
        <Stat label={`I(Q) · ${impName}`} value={fmt(node.impurity, 3)} accent="var(--violet)" />
        <Stat label="Depth" value={node.depth} accent="var(--cyan)" />
        <Stat
          label="Status"
          value={expanded ? 'split' : willSplit ? 'next' : 'leaf'}
          accent={expanded ? 'var(--green)' : willSplit ? 'var(--amber)' : 'var(--pink)'}
        />
      </div>
      <div className="class-bar">
        {node.counts.map((c, k) => c > 0 && (
          <span key={k} style={{ flex: c, background: CLASS_COLORS[k] }} title={`class ${k}: ${c}`}>{c}</span>
        ))}
        {total === 0 && <span className="empty">empty</span>}
      </div>

      {node.candidates.length > 0 ? (
        <>
          <GainChart node={node} />
          {node.split && (
            <TeX block>{`\\Delta I = ${fmt(node.impurity, 3)} - \\textstyle\\sum_r \\frac{|Q_r|}{|Q|} I(Q_r) = \\mathbf{${fmt(node.split.gain, 4)}}\\;\\text{at}\\; x_{${node.split.feature + 1}} \\le ${fmt(node.split.threshold, 3)}`}</TeX>
          )}
          {!node.split && <p className="note">Becomes a leaf: {STOP_TEXT[node.stop ?? 'no-gain']}.</p>}
        </>
      ) : (
        <p className="note">
          Leaf predicting <b style={{ color: CLASS_COLORS[node.value] }}>class {node.value}</b>
          {node.stop ? `: ${STOP_TEXT[node.stop]}.` : '.'}
        </p>
      )}
    </div>
  );
}

function GainChart({ node }: { node: TreeNode }) {
  const all = node.candidates.flat();
  const maxG = Math.max(1e-6, ...all.map((c) => c.gain));
  const colors = ['#a78bfa', '#22d3ee'];
  return (
    <div className="gain-chart">
      <div className="legend">
        {FEAT.map((f, i) => <span key={f}><i style={{ background: colors[i] }} />ΔI for thresholds on {f}</span>)}
      </div>
      <PlotFrame xDom={DOM} yDom={[0, maxG * 1.18]} aspect={0.42} minHeight={150} yTicks={[]} xTicks={[-1, -0.5, 0, 0.5, 1]}>
        {({ sx, sy }) => (
          <>
            {node.candidates.map((cs, f) => {
              if (!cs?.length) return null;
              const d = cs.map((c, i) => `${i ? 'L' : 'M'}${sx(c.t)},${sy(Math.max(0, c.gain))}`).join('');
              return (
                <g key={f}>
                  <path d={`${d}L${sx(cs[cs.length - 1].t)},${sy(0)}L${sx(cs[0].t)},${sy(0)}Z`} fill={colors[f]} fillOpacity={0.12} />
                  <path d={d} stroke={colors[f]} strokeWidth={1.8} fill="none" />
                </g>
              );
            })}
            {node.split && (
              <g>
                <line x1={sx(node.split.threshold)} x2={sx(node.split.threshold)} y1={sy(0)} y2={sy(node.split.gain)} className="best-stem" />
                <circle cx={sx(node.split.threshold)} cy={sy(node.split.gain)} r={5.5} fill={colors[node.split.feature]} className="best-dot" />
              </g>
            )}
          </>
        )}
      </PlotFrame>
    </div>
  );
}

/* ------------------------------------------------------------------ */

function TreeDiagram({ root, limit, hover, setHover }: {
  root: TreeNode; limit: number; hover: number | null; setHover: (id: number | null) => void;
}) {
  const [ref, cw] = useSize<HTMLDivElement>();
  const items: { n: TreeNode; x: number; px?: number; pd?: number }[] = [];
  let leafIdx = 0;
  const rec = (n: TreeNode): number => {
    let x: number;
    if (isExpanded(n, limit)) {
      const a = rec(n.left!), b = rec(n.right!);
      x = (a + b) / 2;
      items.push({ n, x });
      items.forEach((it) => { if (it.n === n.left || it.n === n.right) { it.px = x; it.pd = n.depth; } });
    } else {
      x = leafIdx++;
      items.push({ n, x });
    }
    return x;
  };
  rec(root);
  const maxDepth = items.reduce((m, it) => Math.max(m, it.n.depth), 0);
  const DX = 46, DY = 70;
  const width = Math.max(cw, leafIdx * DX + 40);
  const height = (maxDepth + 1) * DY + 20;
  const offset = (width - (leafIdx - 1) * DX) / 2;
  const X = (x: number) => offset + x * DX;
  const Y = (d: number) => 28 + d * DY;

  return (
    <div ref={ref} className="tree-wrap">
      {cw > 0 && (
        <svg width={width} height={height}>
          {items.filter((it) => it.px !== undefined).map((it) => {
            const x1 = X(it.px!), y1 = Y(it.pd!) + 12, x2 = X(it.x), y2 = Y(it.n.depth) - 10;
            const left = it.x < it.px!;
            return (
              <g key={'e' + it.n.id}>
                <path d={`M${x1},${y1} C${x1},${(y1 + y2) / 2} ${x2},${(y1 + y2) / 2} ${x2},${y2}`} className="edge" />
                <text x={(x1 + x2) / 2 + (left ? -6 : 6)} y={(y1 + y2) / 2} textAnchor={left ? 'end' : 'start'} className="edge-label">
                  {left ? 'yes' : 'no'}
                </text>
              </g>
            );
          })}
          {items.map(({ n, x }) => {
            const inner = isExpanded(n, limit);
            const on = hover === n.id;
            const fresh = n.expandOrder === limit - 1 || (n.depth > 0 && items.find((p) => p.n.left === n || p.n.right === n)?.n.expandOrder === limit - 1);
            return (
              <g
                key={n.id}
                transform={`translate(${X(x)},${Y(n.depth)})`}
                className={`tnode ${on ? 'on' : ''} ${fresh ? 'pop' : ''}`}
                onMouseEnter={() => setHover(n.id)}
                onMouseLeave={() => setHover(null)}
              >
                {inner ? (
                  <>
                    <rect x={-38} y={-13} width={76} height={26} rx={9} className="tnode-inner" />
                    <text y={4} textAnchor="middle" className="tnode-text">{FEAT[n.split!.feature]} ≤ {n.split!.threshold.toFixed(2)}</text>
                  </>
                ) : (
                  <>
                    <circle r={11} fill={CLASS_COLORS[n.value]} fillOpacity={n.n ? 0.9 : 0.2} className="tnode-leaf" />
                    <text y={26} textAnchor="middle" className="tnode-count">{n.n}</text>
                  </>
                )}
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
