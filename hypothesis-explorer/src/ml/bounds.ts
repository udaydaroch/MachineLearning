/**
 * Generalisation bounds for a finite hypothesis class (0–1 loss).
 *
 * Single fixed h:      P[|E(h) − E_D(h)| > ε] ≤ 2 e^(−2ε²n)
 * ERM over finite H:   P[|E(h*) − E_D(h*)| > ε] ≤ 2|H| e^(−2ε²n)
 * Representation:      |H| ≤ |C| ≤ 2^b
 */

const LOG10_E = Math.LOG10E;
const LOG10_2 = Math.log10(2);

/** log10 of the union bound 2·2^b·e^(−2ε²n) (not clamped). */
export const log10Bound = (eps: number, n: number, bits: number) =>
  LOG10_2 + bits * LOG10_2 - 2 * eps * eps * n * LOG10_E;

export const bound = (eps: number, n: number, bits: number) => Math.min(1, 10 ** log10Bound(eps, n, bits));

/** Smallest n with 2·2^b·e^(−2ε²n) ≤ δ:  n ≥ (b ln2 + ln(2/δ)) / (2ε²). */
export const samplesNeeded = (eps: number, delta: number, bits: number) =>
  Math.ceil((bits * Math.LN2 + Math.log(2 / delta)) / (2 * eps * eps));

/** Bits to describe a linear model with d features and (d+1) 32-bit floats. */
export const linearBits = (d: number, floatBits = 32) => (d + 1) * floatBits;

/**
 * Bits to describe a complete binary decision tree of depth D on d features,
 * with thresholds quantised to q bits and binary leaf labels.
 */
export const treeBits = (D: number, d: number, q = 8) => {
  const internal = 2 ** D - 1;
  const leaves = 2 ** D;
  return internal * (Math.ceil(Math.log2(Math.max(2, d))) + q) + leaves;
};
