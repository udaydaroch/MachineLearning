/**
 * Linear regression, implemented from scratch.
 *
 * Hypothesis class:  h_θ(x) = θ0 + θ1·x
 * Cost:              J(θ) = 1/(2n) Σ (h_θ(x⁽ⁱ⁾) − y⁽ⁱ⁾)²
 */

export type Pt = { x: number; y: number };
export type Theta = [number, number];

export const predict = (t: Theta, x: number) => t[0] + t[1] * x;

/** Least-squares cost J(θ) = 1/(2n) Σ (h_θ(x) − y)². */
export function cost(pts: Pt[], t: Theta): number {
  if (pts.length === 0) return 0;
  let s = 0;
  for (const p of pts) {
    const e = predict(t, p.x) - p.y;
    s += e * e;
  }
  return s / (2 * pts.length);
}

/** ∇J(θ) = 1/n Σ (h_θ(x) − y) · x  (with x0 = 1). */
export function gradient(pts: Pt[], t: Theta): Theta {
  if (pts.length === 0) return [0, 0];
  let g0 = 0;
  let g1 = 0;
  for (const p of pts) {
    const e = predict(t, p.x) - p.y;
    g0 += e;
    g1 += e * p.x;
  }
  return [g0 / pts.length, g1 / pts.length];
}

/** One batch gradient-descent update: θ := θ − α ∇J(θ). */
export function batchStep(pts: Pt[], t: Theta, alpha: number): Theta {
  const g = gradient(pts, t);
  return [t[0] - alpha * g[0], t[1] - alpha * g[1]];
}

/** One stochastic update on a single example: θj := θj + α (y − h_θ(x)) xj. */
export function sgdStep(p: Pt, t: Theta, alpha: number): Theta {
  const e = p.y - predict(t, p.x);
  return [t[0] + alpha * e, t[1] + alpha * e * p.x];
}

/**
 * Solves the (weighted) normal equations  XᵀWX θ = XᵀWy  for the 2-parameter model.
 * With all weights equal to 1 this is ordinary least squares: θ* = (XᵀX)⁻¹Xᵀy.
 * Returns null when XᵀWX is singular.
 */
export function weightedNormal(pts: Pt[], w?: number[]): Theta | null {
  let a = 0; // Σw
  let b = 0; // Σw x
  let d = 0; // Σw x²
  let u = 0; // Σw y
  let v = 0; // Σw x y
  pts.forEach((p, i) => {
    const wi = w ? w[i] : 1;
    a += wi;
    b += wi * p.x;
    d += wi * p.x * p.x;
    u += wi * p.y;
    v += wi * p.x * p.y;
  });
  const det = a * d - b * b;
  if (Math.abs(det) < 1e-12 * Math.max(1, a * d)) return null;
  return [(d * u - b * v) / det, (a * v - b * u) / det];
}

export const normalEquation = (pts: Pt[]) => weightedNormal(pts);

/** Normal-equation matrices, for display. */
export function normalMatrices(pts: Pt[]) {
  let sx = 0, sxx = 0, sy = 0, sxy = 0;
  for (const p of pts) {
    sx += p.x;
    sxx += p.x * p.x;
    sy += p.y;
    sxy += p.x * p.y;
  }
  return { XtX: [[pts.length, sx], [sx, sxx]], Xty: [sy, sxy] };
}

/** Gaussian kernel weights  w⁽ⁱ⁾ = exp(−(x⁽ⁱ⁾ − x)² / 2τ²). */
export function lwrWeights(pts: Pt[], xq: number, tau: number): number[] {
  const s = 2 * tau * tau;
  return pts.map((p) => Math.exp(-((p.x - xq) ** 2) / s));
}

/** Locally weighted linear regression: fits a fresh θ for each query point. */
export function lwrTheta(pts: Pt[], xq: number, tau: number): Theta | null {
  return weightedNormal(pts, lwrWeights(pts, xq, tau));
}

export function lwrPredict(pts: Pt[], xq: number, tau: number): number | null {
  const t = lwrTheta(pts, xq, tau);
  return t ? predict(t, xq) : null;
}

/** Sufficient statistics so J(θ) can be evaluated in O(1) (used for the loss landscape). */
export function costStats(pts: Pt[]) {
  let sx = 0, sxx = 0, sy = 0, sxy = 0, syy = 0;
  for (const p of pts) {
    sx += p.x;
    sxx += p.x * p.x;
    sy += p.y;
    sxy += p.x * p.y;
    syy += p.y * p.y;
  }
  const n = Math.max(1, pts.length);
  return (a: number, b: number) =>
    (pts.length * a * a + 2 * a * b * sx + b * b * sxx - 2 * a * sy - 2 * b * sxy + syy) / (2 * n);
}
