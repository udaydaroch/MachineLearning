/**
 * Decision trees (classification + regression), implemented from scratch.
 *
 * Greedy top-down construction: at each node, evaluate every feature and every
 * candidate threshold (midpoints between consecutive distinct values), choose the
 * split maximising impurity reduction  ΔI(Q) = I(Q) − Σ |Q_r|/|Q| · I(Q_r).
 *
 * Nodes are expanded in breadth-first order and stamped with `expandOrder`, so a UI
 * can replay the construction one split at a time.
 */

export type Sample = { x: number[]; y: number };
export type Criterion = 'entropy' | 'gini' | 'misclass' | 'variance';
export interface Candidate { t: number; gain: number }
export interface Split { feature: number; threshold: number; gain: number }
export type StopReason = 'pure' | 'max-depth' | 'min-leaf' | 'no-gain' | null;

export interface TreeNode {
  id: number;
  depth: number;
  n: number;
  /** Majority class (classification) or mean target (regression). */
  value: number;
  counts: number[];
  impurity: number;
  /** Axis-aligned region of the input space this node covers: [lo, hi] per feature. */
  box: [number, number][];
  split?: Split;
  left?: TreeNode;
  right?: TreeNode;
  /** Candidate thresholds and their impurity reduction, per feature. */
  candidates: Candidate[][];
  /** Breadth-first index of this node's split, or −1 if it is a leaf. */
  expandOrder: number;
  stop: StopReason;
}

export interface TreeOptions {
  criterion: Criterion;
  maxDepth: number;
  minLeaf: number;
  /** Number of classes (ignored for regression). */
  K: number;
  box: [number, number][];
}

export interface Tree {
  root: TreeNode;
  nodes: TreeNode[];
  expansions: number;
}

const EPS = 1e-12;

export function classImpurity(counts: number[], n: number, c: Criterion): number {
  if (n === 0) return 0;
  if (c === 'gini') {
    let s = 0;
    for (const k of counts) s += (k / n) ** 2;
    return 1 - s;
  }
  if (c === 'misclass') return 1 - Math.max(...counts) / n;
  let h = 0;
  for (const k of counts) {
    if (k > 0) {
      const p = k / n;
      h -= p * Math.log2(p);
    }
  }
  return h;
}

const varianceOf = (sum: number, sumSq: number, n: number) =>
  n === 0 ? 0 : Math.max(0, sumSq / n - (sum / n) ** 2);

function nodeStats(samples: Sample[], o: TreeOptions) {
  const n = samples.length;
  if (o.criterion === 'variance') {
    let s = 0, q = 0;
    for (const p of samples) {
      s += p.y;
      q += p.y * p.y;
    }
    return { counts: [], value: n ? s / n : 0, impurity: varianceOf(s, q, n) };
  }
  const counts = new Array(o.K).fill(0);
  for (const p of samples) counts[p.y]++;
  let best = 0;
  for (let k = 1; k < o.K; k++) if (counts[k] > counts[best]) best = k;
  return { counts, value: best, impurity: classImpurity(counts, n, o.criterion) };
}

/** Sweep all thresholds on feature f in O(n log n) using running counts / sums. */
export function candidatesFor(samples: Sample[], f: number, o: TreeOptions, parentImp: number): Candidate[] {
  const n = samples.length;
  const sorted = [...samples].sort((a, b) => a.x[f] - b.x[f]);
  const out: Candidate[] = [];
  if (o.criterion === 'variance') {
    let tS = 0, tQ = 0;
    for (const p of sorted) {
      tS += p.y;
      tQ += p.y * p.y;
    }
    let lS = 0, lQ = 0;
    for (let i = 0; i < n - 1; i++) {
      lS += sorted[i].y;
      lQ += sorted[i].y ** 2;
      const nl = i + 1, nr = n - nl;
      if (sorted[i].x[f] === sorted[i + 1].x[f] || nl < o.minLeaf || nr < o.minLeaf) continue;
      const split = (nl * varianceOf(lS, lQ, nl) + nr * varianceOf(tS - lS, tQ - lQ, nr)) / n;
      out.push({ t: (sorted[i].x[f] + sorted[i + 1].x[f]) / 2, gain: parentImp - split });
    }
    return out;
  }
  const total = new Array(o.K).fill(0);
  for (const p of sorted) total[p.y]++;
  const left = new Array(o.K).fill(0);
  const right = [...total];
  for (let i = 0; i < n - 1; i++) {
    left[sorted[i].y]++;
    right[sorted[i].y]--;
    const nl = i + 1, nr = n - nl;
    if (sorted[i].x[f] === sorted[i + 1].x[f] || nl < o.minLeaf || nr < o.minLeaf) continue;
    const split = (nl * classImpurity(left, nl, o.criterion) + nr * classImpurity(right, nr, o.criterion)) / n;
    out.push({ t: (sorted[i].x[f] + sorted[i + 1].x[f]) / 2, gain: parentImp - split });
  }
  return out;
}

export function buildTree(data: Sample[], o: TreeOptions): Tree {
  let nextId = 0;
  let order = 0;
  const nodes: TreeNode[] = [];
  const make = (samples: Sample[], depth: number, box: [number, number][]): TreeNode => {
    const node: TreeNode = {
      id: nextId++, depth, n: samples.length, box, candidates: [], expandOrder: -1, stop: null,
      ...nodeStats(samples, o),
    };
    nodes.push(node);
    return node;
  };

  const root = make(data, 0, o.box);
  const queue: [TreeNode, Sample[]][] = [[root, data]];
  while (queue.length) {
    const [node, samples] = queue.shift()!;
    if (node.impurity <= EPS) { node.stop = 'pure'; continue; }
    if (node.depth >= o.maxDepth) { node.stop = 'max-depth'; continue; }
    if (samples.length < 2 * o.minLeaf) { node.stop = 'min-leaf'; continue; }

    let best: Split | null = null;
    const d = o.box.length;
    for (let f = 0; f < d; f++) {
      const cands = candidatesFor(samples, f, o, node.impurity);
      node.candidates[f] = cands;
      for (const c of cands) {
        if (!best || c.gain > best.gain + EPS) best = { feature: f, threshold: c.t, gain: c.gain };
      }
    }
    if (!best || best.gain <= EPS) { node.stop = best ? 'no-gain' : 'min-leaf'; continue; }

    node.split = best;
    node.expandOrder = order++;
    const { feature: f, threshold: t } = best;
    const L = samples.filter((s) => s.x[f] <= t);
    const R = samples.filter((s) => s.x[f] > t);
    const lBox = node.box.map((b) => [...b] as [number, number]);
    const rBox = node.box.map((b) => [...b] as [number, number]);
    lBox[f][1] = t;
    rBox[f][0] = t;
    node.left = make(L, node.depth + 1, lBox);
    node.right = make(R, node.depth + 1, rBox);
    queue.push([node.left, L], [node.right, R]);
  }
  return { root, nodes, expansions: order };
}

/** Is this node split, given that only the first `limit` expansions have happened? */
export const isExpanded = (n: TreeNode, limit = Infinity) => !!n.split && n.expandOrder < limit;

export function predictTree(root: TreeNode, x: number[], limit = Infinity): number {
  let n = root;
  while (isExpanded(n, limit)) n = x[n.split!.feature] <= n.split!.threshold ? n.left! : n.right!;
  return n.value;
}

export function leavesOf(root: TreeNode, limit = Infinity): TreeNode[] {
  const out: TreeNode[] = [];
  const rec = (n: TreeNode) => {
    if (isExpanded(n, limit)) {
      rec(n.left!);
      rec(n.right!);
    } else out.push(n);
  };
  rec(root);
  return out;
}

export function internalOf(root: TreeNode, limit = Infinity): TreeNode[] {
  const out: TreeNode[] = [];
  const rec = (n: TreeNode) => {
    if (!isExpanded(n, limit)) return;
    out.push(n);
    rec(n.left!);
    rec(n.right!);
  };
  rec(root);
  return out;
}
