import type { Pt } from './linear';
import type { Sample } from './tree';

export type Rng = () => number;

/** Small seeded PRNG (mulberry32) so datasets are reproducible. */
export function rng(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gauss(r: Rng) {
  let u = 0;
  while (u === 0) u = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

const U = (r: Rng, a: number, b: number) => a + (b - a) * r();
const clamp = (v: number, lo = -0.97, hi = 0.97) => Math.max(lo, Math.min(hi, v));
const times = <T,>(n: number, f: (i: number) => T) => Array.from({ length: n }, (_, i) => f(i));

export const regressionPresets: Record<string, { label: string; make: (r: Rng) => Pt[] }> = {
  linear: {
    label: 'Noisy line',
    make: (r) => times(26, () => { const x = U(r, -0.95, 0.95); return { x, y: 0.65 * x + 0.15 + gauss(r) * 0.17 }; }),
  },
  sine: {
    label: 'Sine wave',
    make: (r) => times(42, () => { const x = U(r, -0.97, 0.97); return { x, y: 0.85 * Math.sin(3 * x) + gauss(r) * 0.12 }; }),
  },
  parabola: {
    label: 'Parabola',
    make: (r) => times(34, () => { const x = U(r, -0.95, 0.95); return { x, y: 1.7 * x * x - 0.75 + gauss(r) * 0.12 }; }),
  },
  outliers: {
    label: 'Outliers',
    make: (r) => [
      ...times(22, () => { const x = U(r, -0.95, 0.95); return { x, y: 0.55 * x - 0.2 + gauss(r) * 0.1 }; }),
      ...times(4, () => ({ x: U(r, 0.55, 0.92), y: U(r, 1.15, 1.4) })),
    ],
  },
};

export const classPresets: Record<string, { label: string; make: (r: Rng) => Sample[] }> = {
  blobs: {
    label: 'Blobs',
    make: (r) => {
      const c = [[-0.5, 0.42], [0.5, 0.48], [0.02, -0.5]];
      return c.flatMap(([cx, cy], k) =>
        times(32, () => ({ x: [clamp(cx + gauss(r) * 0.21), clamp(cy + gauss(r) * 0.21)], y: k })));
    },
  },
  xor: {
    label: 'XOR',
    make: (r) =>
      [[-1, -1], [1, 1], [-1, 1], [1, -1]].flatMap(([sx, sy], q) =>
        times(26, () => ({ x: [sx * U(r, 0.08, 0.95), sy * U(r, 0.08, 0.95)], y: q < 2 ? 0 : 1 }))),
  },
  circles: {
    label: 'Circles',
    make: (r) => [
      ...times(55, () => { const a = U(r, 0, 7), d = Math.sqrt(r()) * 0.42; return { x: [d * Math.cos(a), d * Math.sin(a)], y: 0 }; }),
      ...times(85, () => { const a = U(r, 0, 7), d = U(r, 0.6, 0.95); return { x: [clamp(d * Math.cos(a)), clamp(d * Math.sin(a))], y: 1 }; }),
    ],
  },
  spiral: {
    label: 'Spiral',
    make: (r) => [0, 1].flatMap((k) =>
      times(70, (i) => {
        const t = (i / 70) * 2.8 * Math.PI + 0.4;
        const d = (t / (3.2 * Math.PI)) * 0.92;
        const a = t + k * Math.PI;
        return { x: [clamp(d * Math.cos(a) + gauss(r) * 0.03), clamp(d * Math.sin(a) + gauss(r) * 0.03)], y: k };
      })),
  },
  diagonal: {
    label: 'Diagonal',
    make: (r) => times(140, () => {
      const x = [U(r, -0.95, 0.95), U(r, -0.95, 0.95)];
      return { x, y: x[0] + x[1] > 0.05 ? 1 : 0 };
    }),
  },
};

/** Ground truth for the generalisation lab. */
export const truth = (x: number) => 0.8 * Math.sin(2.8 * x) + 0.25 * x;

export function noisySample(n: number, noise: number, seed: number) {
  const r = rng(seed);
  const pts = times(n, () => { const x = U(r, -1, 1); return { x, y: truth(x) + gauss(r) * noise }; });
  const cut = Math.round(n * 0.7);
  return { train: pts.slice(0, cut), test: pts.slice(cut) };
}
