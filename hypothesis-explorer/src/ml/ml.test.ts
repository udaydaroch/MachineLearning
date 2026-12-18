import { describe, expect, it } from 'vitest';
import { batchStep, cost, gradient, lwrTheta, normalEquation, type Pt, type Theta } from './linear';
import { buildTree, candidatesFor, classImpurity, leavesOf, predictTree, type Sample } from './tree';
import { samplesNeeded, bound } from './bounds';
import { rng, gauss } from './data';

const line = (a: number, b: number, n = 20): Pt[] =>
  Array.from({ length: n }, (_, i) => { const x = -1 + (2 * i) / (n - 1); return { x, y: a + b * x }; });

describe('linear regression', () => {
  it('normal equation recovers exact line', () => {
    const t = normalEquation(line(0.3, -1.7))!;
    expect(t[0]).toBeCloseTo(0.3, 10);
    expect(t[1]).toBeCloseTo(-1.7, 10);
  });

  it('matches the textbook closed form on noisy data', () => {
    const r = rng(1);
    const pts = Array.from({ length: 50 }, () => { const x = r() * 2 - 1; return { x, y: 2 * x + 1 + gauss(r) * 0.3 }; });
    const n = pts.length;
    const mx = pts.reduce((s, p) => s + p.x, 0) / n;
    const my = pts.reduce((s, p) => s + p.y, 0) / n;
    const b = pts.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0) / pts.reduce((s, p) => s + (p.x - mx) ** 2, 0);
    const t = normalEquation(pts)!;
    expect(t[1]).toBeCloseTo(b, 10);
    expect(t[0]).toBeCloseTo(my - b * mx, 10);
  });

  it('gradient is zero at the optimum and matches finite differences elsewhere', () => {
    const r = rng(2);
    const pts = Array.from({ length: 30 }, () => ({ x: r() * 2 - 1, y: r() * 2 - 1 }));
    const star = normalEquation(pts)!;
    const g = gradient(pts, star);
    expect(Math.hypot(...g)).toBeLessThan(1e-10);
    const t: Theta = [0.4, -0.9];
    const h = 1e-6;
    const num0 = (cost(pts, [t[0] + h, t[1]]) - cost(pts, [t[0] - h, t[1]])) / (2 * h);
    const num1 = (cost(pts, [t[0], t[1] + h]) - cost(pts, [t[0], t[1] - h])) / (2 * h);
    const [g0, g1] = gradient(pts, t);
    expect(g0).toBeCloseTo(num0, 6);
    expect(g1).toBeCloseTo(num1, 6);
  });

  it('batch gradient descent converges to the normal-equation solution', () => {
    const pts = line(-0.5, 1.2).map((p, i) => ({ ...p, y: p.y + (i % 3) * 0.05 }));
    let t: Theta = [3, -3];
    for (let i = 0; i < 2000; i++) t = batchStep(pts, t, 0.5);
    const star = normalEquation(pts)!;
    expect(t[0]).toBeCloseTo(star[0], 6);
    expect(t[1]).toBeCloseTo(star[1], 6);
  });

  it('LWR with huge bandwidth recovers OLS', () => {
    const r = rng(3);
    const pts = Array.from({ length: 25 }, () => ({ x: r() * 2 - 1, y: r() }));
    const a = lwrTheta(pts, 0.2, 1e4)!;
    const b = normalEquation(pts)!;
    expect(a[0]).toBeCloseTo(b[0], 6);
    expect(a[1]).toBeCloseTo(b[1], 6);
  });
});

describe('decision trees', () => {
  it('impurity measures', () => {
    expect(classImpurity([5, 5], 10, 'entropy')).toBeCloseTo(1);
    expect(classImpurity([5, 5], 10, 'gini')).toBeCloseTo(0.5);
    expect(classImpurity([7, 3], 10, 'misclass')).toBeCloseTo(0.3);
    expect(classImpurity([10, 0], 10, 'gini')).toBe(0);
  });

  it('finds the perfect threshold on separable data', () => {
    const data: Sample[] = [-0.9, -0.5, -0.2, 0.1, 0.4, 0.8].map((v) => ({ x: [v, 0], y: v > 0 ? 1 : 0 }));
    const tree = buildTree(data, { criterion: 'gini', maxDepth: 5, minLeaf: 1, K: 2, box: [[-1, 1], [-1, 1]] });
    expect(tree.root.split!.feature).toBe(0);
    expect(tree.root.split!.threshold).toBeCloseTo(-0.05);
    expect(tree.expansions).toBe(1);
    expect(leavesOf(tree.root)).toHaveLength(2);
  });

  it('fully grown tree fits training data with distinct inputs', () => {
    const r = rng(4);
    const data: Sample[] = Array.from({ length: 80 }, () => ({ x: [r(), r()], y: r() > 0.5 ? 1 : 0 }));
    const tree = buildTree(data, { criterion: 'entropy', maxDepth: 50, minLeaf: 1, K: 2, box: [[0, 1], [0, 1]] });
    for (const s of data) expect(predictTree(tree.root, s.x)).toBe(s.y);
  });

  it('sweep gains match brute-force recomputation', () => {
    const r = rng(5);
    const data: Sample[] = Array.from({ length: 40 }, () => ({ x: [r()], y: Math.floor(r() * 3) }));
    const o = { criterion: 'gini' as const, maxDepth: 1, minLeaf: 1, K: 3, box: [[0, 1]] as [number, number][] };
    const counts = (s: Sample[]) => [0, 1, 2].map((k) => s.filter((p) => p.y === k).length);
    const parent = classImpurity(counts(data), data.length, 'gini');
    for (const c of candidatesFor(data, 0, o, parent)) {
      const L = data.filter((s) => s.x[0] <= c.t), R = data.filter((s) => s.x[0] > c.t);
      const brute = parent - (L.length * classImpurity(counts(L), L.length, 'gini') + R.length * classImpurity(counts(R), R.length, 'gini')) / data.length;
      expect(c.gain).toBeCloseTo(brute, 10);
    }
  });

  it('regression tree leaves predict region means', () => {
    const data: Sample[] = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9].map((v) => ({ x: [v], y: v < 0.5 ? 1 : 5 }));
    const tree = buildTree(data, { criterion: 'variance', maxDepth: 3, minLeaf: 1, K: 1, box: [[0, 1]] });
    expect(predictTree(tree.root, [0.15])).toBe(1);
    expect(predictTree(tree.root, [0.85])).toBe(5);
  });
});

describe('bounds', () => {
  it('samplesNeeded is the smallest n meeting the bound', () => {
    const n = samplesNeeded(0.05, 0.05, 20);
    expect(bound(0.05, n, 20)).toBeLessThanOrEqual(0.05);
    expect(bound(0.05, n - 1, 20)).toBeGreaterThan(0.05);
  });
});
