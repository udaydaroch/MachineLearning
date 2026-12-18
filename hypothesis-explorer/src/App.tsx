import { useEffect, useMemo, useState, type ReactNode } from 'react';
import LinearPanel from './panels/LinearPanel';
import TreePanel from './panels/TreePanel';
import GeneralisationPanel from './panels/GeneralisationPanel';
import { Icon, TeX } from './components/ui';
import { rng, gauss } from './ml/data';

type Page = 'home' | 'linear' | 'tree' | 'gen';

const PAGES: { id: Page; num: string; label: string; icon: () => ReactNode; sub: string }[] = [
  { id: 'home', num: '00', label: 'Overview', icon: Icon.home, sub: 'Learning as function selection' },
  { id: 'linear', num: '01', label: 'Linear Regression', icon: Icon.line, sub: 'Gradient descent · normal equations · LWR' },
  { id: 'tree', num: '02', label: 'Decision Trees', icon: Icon.tree, sub: 'Greedy splits · impurity · partitions' },
  { id: 'gen', num: '03', label: 'Generalisation', icon: Icon.shield, sub: 'Overfitting · Hoeffding · inductive bias' },
];

const HEADERS: Record<Exclude<Page, 'home'>, { eyebrow: string; title: string; lede: ReactNode; formula: string }> = {
  linear: {
    eyebrow: 'Lab 01 · Optimisation-based selection',
    title: 'Linear Regression',
    lede: <>Choose θ by minimising the least-squares cost. Watch gradient descent move across the loss landscape, solve it in one step with the normal equations, or fit locally around a query point.</>,
    formula: '\\theta^\\star = \\arg\\min_\\theta \\tfrac{1}{2n}\\sum_i \\big(\\theta^\\top x^{(i)} - y^{(i)}\\big)^2',
  },
  tree: {
    eyebrow: 'Lab 02 · Greedy search over H_DT',
    title: 'Decision Trees',
    lede: <>Recursively split the input space into axis-aligned regions with a constant prediction in each. Replay the greedy algorithm one split at a time and inspect the impurity reduction of every candidate threshold.</>,
    formula: '\\Delta I(Q) = I(Q) - \\sum_{r} \\tfrac{|Q_r|}{|Q|}\\, I(Q_r)',
  },
  gen: {
    eyebrow: 'Lab 03 · Why learning works at all',
    title: 'Generalisation',
    lede: <>Low training error is easy. This lab asks when a hypothesis chosen from data will also do well on data it hasn't seen, and how that depends on sample size, hypothesis-space capacity and inductive bias.</>,
    formula: '\\mathbb P\\big[|E(h^\\star) - E_D(h^\\star)| > \\epsilon\\big] \\le 2|\\mathcal H|e^{-2\\epsilon^2|D|}',
  },
};

const readHash = (): Page => {
  const h = window.location.hash.replace('#', '') as Page;
  return PAGES.some((p) => p.id === h) ? h : 'home';
};

export default function App() {
  const [page, setPage] = useState<Page>(readHash);
  useEffect(() => {
    const f = () => setPage(readHash());
    window.addEventListener('hashchange', f);
    return () => window.removeEventListener('hashchange', f);
  }, []);
  const go = (p: Page) => { window.location.hash = p; setPage(p); window.scrollTo({ top: 0, behavior: 'smooth' }); };

  return (
    <div className="app">
      <div className="bg-orbs" aria-hidden><span /><span /><span /></div>
      <aside className="sidebar">
        <div className="brand" onClick={() => go('home')}>
          <div className="brand-orb"><span>h</span></div>
          <div>
            <div className="brand-name">Hypothesis</div>
            <div className="brand-sub">Explorer</div>
          </div>
        </div>
        <nav>
          {PAGES.map((p) => (
            <button key={p.id} className={`nav-item ${page === p.id ? 'on' : ''}`} onClick={() => go(p.id)}>
              <span className="nav-icon"><p.icon /></span>
              <span className="nav-text">
                <span className="nav-label">{p.label}</span>
                <span className="nav-sub">{p.sub}</span>
              </span>
              <span className="nav-num">{p.num}</span>
            </button>
          ))}
        </nav>
        <div className="side-foot">
          <div className="side-formula"><TeX>{'h^\\star = \\arg\\min_{h \\in \\mathcal H} E_D(h)'}</TeX></div>
          <p>Every algorithm here is written from scratch in TypeScript, with no ML libraries.</p>
        </div>
      </aside>

      <main className="main" key={page}>
        {page === 'home' ? (
          <Home go={go} />
        ) : (
          <>
            <header className="page-head fade-in">
              <span className="eyebrow">{HEADERS[page].eyebrow}</span>
              <h1 className="grad-text">{HEADERS[page].title}</h1>
              <p className="lede">{HEADERS[page].lede}</p>
              <div className="formula-chip"><TeX>{HEADERS[page].formula}</TeX></div>
            </header>
            <div className="fade-in delay">
              {page === 'linear' && <LinearPanel />}
              {page === 'tree' && <TreePanel />}
              {page === 'gen' && <GeneralisationPanel />}
            </div>
          </>
        )}
      </main>
    </div>
  );
}

function Home({ go }: { go: (p: Page) => void }) {
  return (
    <div className="home">
      <section className="hero fade-in">
        <div className="hero-text">
          <span className="eyebrow">An interactive companion to machine learning fundamentals</span>
          <h1>
            Learning is <span className="grad-text">choosing a function</span>.
          </h1>
          <p className="lede">
            Every learner picks one hypothesis from a restricted space, using a criterion that depends on data.
            Explore three answers to that problem, how they search, and why the result generalises.
          </p>
          <div className="row gap-s">
            <button className="btn btn-primary btn-lg" onClick={() => go('linear')}>Start exploring <Icon.arrow /></button>
            <button className="btn btn-lg" onClick={() => go('gen')}>Jump to generalisation</button>
          </div>
        </div>
        <HeroViz />
      </section>

      <section className="framework fade-in delay">
        {[
          ['\\mathcal X', 'input space', 'ℝᵈ, images, sequences, graphs'],
          ['\\mathcal Y', 'output space', '{0,1}, {1..K}, ℝ'],
          ['\\mathcal H \\subseteq \\mathcal F', 'hypothesis space', 'lines, trees, networks'],
          ['D = \\{(x_i, y_i)\\}_{i=1}^n', 'dataset', 'i.i.d. observations'],
          ['A : \\mathcal D \\to \\mathcal H', 'learning algorithm', 'constraints, optimisation…'],
        ].map(([f, t, s]) => (
          <div className="fw-item" key={t}>
            <TeX>{f}</TeX>
            <span className="fw-title">{t}</span>
            <span className="fw-sub">{s}</span>
          </div>
        ))}
      </section>

      <section className="lab-cards fade-in delay2">
        {PAGES.slice(1).map((p, i) => (
          <button key={p.id} className={`lab-card lc-${i}`} onClick={() => go(p.id)}>
            <span className="lc-num">{p.num}</span>
            <span className="lc-icon"><p.icon /></span>
            <h3>{p.label}</h3>
            <p>{p.sub}</p>
            <ul>
              {p.id === 'linear' && <><li>Animated batch & stochastic GD on a live loss landscape</li><li>Closed-form normal equations</li><li>Locally weighted regression with a bandwidth slider</li></>}
              {p.id === 'tree' && <><li>Replay greedy construction split by split</li><li>Gini, entropy & misclassification compared</li><li>Linked tree diagram ↔ input partition</li></>}
              {p.id === 'gen' && <><li>Train vs test error across model complexity</li><li>Hoeffding + union bound sample calculator</li><li>Version-space demo of inductive bias</li></>}
            </ul>
            <span className="lc-go">Open lab <Icon.arrow /></span>
          </button>
        ))}
      </section>
    </div>
  );
}

/** Many faint candidate hypotheses; one bright ERM selection. */
function HeroViz() {
  const { pts, lines } = useMemo(() => {
    const r = rng(42);
    const pts = Array.from({ length: 22 }, () => { const x = r() * 1.8 - 0.9; return { x, y: 0.55 * x + 0.1 + gauss(r) * 0.14 }; });
    const lines = Array.from({ length: 34 }, () => ({ a: (r() - 0.5) * 1.6, b: (r() - 0.5) * 3.2 }));
    return { pts, lines };
  }, []);
  const W = 520, H = 400;
  const sx = (x: number) => ((x + 1) / 2) * W;
  const sy = (y: number) => H - ((y + 1.2) / 2.4) * H;
  return (
    <div className="hero-viz">
      <svg viewBox={`0 0 ${W} ${H}`}>
        <defs>
          <linearGradient id="heroLine" x1="0" x2="1">
            <stop offset="0" stopColor="#a78bfa" /><stop offset="0.5" stopColor="#22d3ee" /><stop offset="1" stopColor="#f472b6" />
          </linearGradient>
          <radialGradient id="heroGlow"><stop offset="0" stopColor="#7c3aed" stopOpacity="0.35" /><stop offset="1" stopColor="#7c3aed" stopOpacity="0" /></radialGradient>
        </defs>
        <ellipse cx={W / 2} cy={H / 2} rx={W / 2} ry={H / 2} fill="url(#heroGlow)" />
        {lines.map((l, i) => (
          <line key={i} x1={sx(-1)} y1={sy(l.a - l.b)} x2={sx(1)} y2={sy(l.a + l.b)} className="hero-cand" style={{ animationDelay: `${(i % 12) * 0.35}s` }} />
        ))}
        <line x1={sx(-1)} y1={sy(0.1 - 0.55)} x2={sx(1)} y2={sy(0.1 + 0.55)} className="hero-best" stroke="url(#heroLine)" />
        {pts.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={5} className="hero-pt" style={{ animationDelay: `${i * 0.05}s` }} />)}
      </svg>
      <div className="hero-caption">
        <span><i className="hc-faint" />h ∈ H</span>
        <span><i className="hc-best" />h* = argmin E_D(h)</span>
      </div>
    </div>
  );
}
