//! ML-KEM arithmetic for zkVM guests, where every instruction costs one cycle: lazy unsigned
//! values and one `remu` per reduction. Kernels take and return canonical [`Elem`]s.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "a zkVM charges a division like any other instruction"
)]

use super::{BaseField, Elem, GAMMA, NttPolynomial, NttVector, ZETA_POW_BITREV};
use array::{Array, ArraySize, typenum::U256};
use core::{hint::black_box, num::NonZeroU32};
use module_lattice::Field;

#[allow(clippy::cast_lossless, reason = "`u32::from` is not const")]
const Q: u32 = BaseField::Q as u32;

/// `q` as a divisor the compiler cannot see, so that `%` stays one `remu`.
#[inline(always)]
fn q() -> NonZeroU32 {
    const Q_NONZERO: NonZeroU32 = NonZeroU32::new(Q).expect("q is nonzero");
    black_box(Q_NONZERO)
}

/// `x mod q`.
#[inline(always)]
#[allow(clippy::cast_possible_truncation, reason = "below q")]
fn reduce(x: u32, q: NonZeroU32) -> Elem {
    Elem::new((x % q) as u16)
}

/// Maps `[-q, q)` to `[0, q)`.
pub(super) fn canonicalize(f: &[i16; 256]) -> Array<Elem, U256> {
    let q = q();
    Array::from_fn(|i| {
        let x = (f[i] + BaseField::Q.cast_signed()).cast_unsigned();
        reduce(u32::from(x), q)
    })
}

/// `a + b`.
pub(super) fn add(a: &Array<Elem, U256>, b: &Array<Elem, U256>) -> Array<Elem, U256> {
    let q = q();
    Array::from_fn(|i| reduce(u32::from(a[i].0) + u32::from(b[i].0), q))
}

/// `a - b`.
pub(super) fn sub(a: &Array<Elem, U256>, b: &Array<Elem, U256>) -> Array<Elem, U256> {
    let q = q();
    Array::from_fn(|i| reduce(u32::from(a[i].0) + Q - u32::from(b[i].0), q))
}

/// One forward layer: values grow by less than `q`.
#[inline(always)]
fn ntt_layer<const LEN: usize>(f: &mut [u32; 256], k: &mut usize, q: NonZeroU32) {
    for block in f.chunks_exact_mut(2 * LEN) {
        let zeta = u32::from(ZETA_POW_BITREV[*k].0);
        *k += 1;

        let (lo, hi) = block.split_at_mut(LEN);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            let t = (zeta * *b) % q;
            *b = *a + Q - t;
            *a += t;
        }
    }
}

/// Algorithm 9: `NTT`. Values stay below `8q`.
pub(super) fn ntt(input: &Array<Elem, U256>) -> NttPolynomial {
    let q = q();
    let mut f: [u32; 256] = core::array::from_fn(|i| u32::from(input[i].0));
    let mut k = 1;

    ntt_layer::<128>(&mut f, &mut k, q);
    ntt_layer::<64>(&mut f, &mut k, q);
    ntt_layer::<32>(&mut f, &mut k, q);
    ntt_layer::<16>(&mut f, &mut k, q);
    ntt_layer::<8>(&mut f, &mut k, q);
    ntt_layer::<4>(&mut f, &mut k, q);
    ntt_layer::<2>(&mut f, &mut k, q);

    NttPolynomial::new(Array::from_fn(|i| reduce(f[i], q)))
}

/// One inverse layer: values entering are below `LEN / 2 * q` and leave below `LEN * q`, so the
/// product stays below `128 q^2 < 2^32`.
#[inline(always)]
#[allow(clippy::cast_possible_truncation, reason = "`LEN` is at most 128")]
fn ntt_inverse_layer<const LEN: usize>(f: &mut [u32; 256], k: &mut usize, q: NonZeroU32) {
    let bound = (LEN as u32 / 2) * Q;
    for block in f.chunks_exact_mut(2 * LEN) {
        let zeta = u32::from(ZETA_POW_BITREV[*k].0);
        *k -= 1;

        let (lo, hi) = block.split_at_mut(LEN);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            let t = *a;
            *a = t + *b;
            *b = (zeta * (*b + bound - t)) % q;
        }
    }
}

/// Algorithm 10: `NTT^-1`.
pub(super) fn ntt_inverse(input: &Array<Elem, U256>) -> Array<Elem, U256> {
    let q = q();
    let mut f: [u32; 256] = core::array::from_fn(|i| u32::from(input[i].0));
    let mut k = 127;

    ntt_inverse_layer::<2>(&mut f, &mut k, q);
    ntt_inverse_layer::<4>(&mut f, &mut k, q);
    ntt_inverse_layer::<8>(&mut f, &mut k, q);
    ntt_inverse_layer::<16>(&mut f, &mut k, q);
    ntt_inverse_layer::<32>(&mut f, &mut k, q);
    ntt_inverse_layer::<64>(&mut f, &mut k, q);
    ntt_inverse_layer::<128>(&mut f, &mut k, q);

    // Below `128 q`, times `128^-1 mod q`.
    Array::from_fn(|i| reduce(f[i] * 3303, q))
}

/// Right operand of Algorithm 11 with `b1 * gamma`, computed once and reused across matrix rows.
#[derive(Clone)]
pub(crate) struct PreparedNtt {
    b: NttPolynomial,
    b1_gamma: [Elem; 128],
}

impl PreparedNtt {
    pub(crate) fn new(b: &NttPolynomial) -> Self {
        let q = q();
        Self {
            b: b.clone(),
            b1_gamma: core::array::from_fn(|i| {
                reduce(u32::from(b.0[2 * i + 1].0) * u32::from(GAMMA[i].0), q)
            }),
        }
    }
}

pub(crate) fn prepare<K: ArraySize>(v: &NttVector<K>) -> Array<PreparedNtt, K> {
    Array::from_fn(|i| PreparedNtt::new(&v.0[i]))
}

/// Algorithms 11 and 12 summed over a vector: `sum_j a[j] * b[j]`.
///
/// One reduction per coefficient: with `K <= 4` the sum stays below `8 q^2 < 2^32`.
pub(crate) fn multiply_accumulate<K: ArraySize>(
    a: &NttVector<K>,
    b: &Array<PreparedNtt, K>,
) -> NttPolynomial {
    const { assert!(K::USIZE <= 4) };
    accumulate(a.0.iter().zip(b.iter()))
}

/// Sum of products of at most four `(a, b)` pairs.
fn accumulate<'a>(
    terms: impl Iterator<Item = (&'a NttPolynomial, &'a PreparedNtt)>,
) -> NttPolynomial {
    let q = q();
    let mut c = [0u32; 256];

    for (a, b) in terms {
        for (i, pair) in c.chunks_exact_mut(2).enumerate() {
            let (a0, a1) = (u32::from(a.0[2 * i].0), u32::from(a.0[2 * i + 1].0));
            let (b0, b1) = (u32::from(b.b.0[2 * i].0), u32::from(b.b.0[2 * i + 1].0));
            pair[0] += a0 * b0 + a1 * u32::from(b.b1_gamma[i].0);
            pair[1] += a0 * b1 + a1 * b0;
        }
    }

    NttPolynomial::new(Array::from_fn(|i| reduce(c[i], q)))
}

/// `A * v`, for `A` given by rows.
pub(crate) fn matrix_multiply<K: ArraySize>(
    rows: &Array<NttVector<K>, K>,
    v: &Array<PreparedNtt, K>,
) -> NttVector<K> {
    NttVector::new(Array::from_fn(|i| multiply_accumulate(&rows[i], v)))
}

/// `A^T * v`, for `A` given by rows.
pub(crate) fn matrix_transpose_multiply<K: ArraySize>(
    rows: &Array<NttVector<K>, K>,
    v: &Array<PreparedNtt, K>,
) -> NttVector<K> {
    const { assert!(K::USIZE <= 4) };
    NttVector::new(Array::from_fn(|i| {
        accumulate(rows.iter().map(|row| &row.0[i]).zip(v.iter()))
    }))
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "tests"
)]
mod tests {
    use super::super::{
        Polynomial,
        test::{
            multiply_accumulate_reference, ntt_inverse_reference, ntt_reference, pseudo_random_poly,
        },
    };
    use super::*;
    use array::typenum::{U3, U4};

    /// Random, constant and alternating polynomials.
    fn inputs() -> [Array<Elem, U256>; 210] {
        const FILLS: [u16; 4] = [0, 1, BaseField::Q - 1, (BaseField::Q - 1) / 2];
        core::array::from_fn(|n| match n {
            0..200 => pseudo_random_poly(n as u64),
            200..204 => Array::from_fn(|_| Elem::new(FILLS[n - 200])),
            _ => Array::from_fn(|i| {
                Elem::new(if (i + n) % 2 == 0 {
                    BaseField::Q - 1
                } else {
                    0
                })
            }),
        })
    }

    #[test]
    fn kernels_match_reference() {
        let inputs = inputs();

        for coeffs in &inputs {
            assert_eq!(ntt(coeffs), ntt_reference(&Polynomial::new(*coeffs)));
            assert_eq!(
                Polynomial::new(ntt_inverse(coeffs)),
                ntt_inverse_reference(&NttPolynomial::new(*coeffs))
            );
        }

        for pair in inputs.chunks_exact(2) {
            let (a, b) = (&pair[0], &pair[1]);
            assert_eq!(add(a, b), Array::from_fn(|i| a[i] + b[i]));
            assert_eq!(sub(a, b), Array::from_fn(|i| a[i] - b[i]));
        }

        for group in inputs.chunks_exact(6) {
            let a: NttVector<U3> = NttVector::new(Array::from_fn(|i| NttPolynomial::new(group[i])));
            let b: NttVector<U3> =
                NttVector::new(Array::from_fn(|i| NttPolynomial::new(group[i + 3])));
            assert_eq!(
                multiply_accumulate(&a, &prepare(&b)),
                multiply_accumulate_reference(&a, &b)
            );
        }
    }

    #[test]
    fn canonicalize_matches_definition() {
        let q = BaseField::Q.cast_signed();
        for start in (-q..q).step_by(256) {
            let f: [i16; 256] = core::array::from_fn(|i| (start + i as i16).min(q - 1));
            let out = canonicalize(&f);
            for (x, y) in f.iter().zip(out.iter()) {
                assert_eq!(i32::from(y.0), i32::from(*x).rem_euclid(i32::from(q)));
            }
        }
    }

    /// Largest possible sums stay below `2^32`.
    #[test]
    fn multiply_accumulate_extremes() {
        let max = Elem::new(BaseField::Q - 1);
        let a: NttVector<U4> = NttVector::new(Array::from_fn(|_| {
            NttPolynomial::new(Array::from_fn(|_| max))
        }));
        for b in [max, Elem::new(1), Elem::new(0), Elem::new(1665)] {
            let v: NttVector<U4> = NttVector::new(Array::from_fn(|_| {
                NttPolynomial::new(Array::from_fn(|_| b))
            }));
            assert_eq!(
                multiply_accumulate(&a, &prepare(&v)),
                multiply_accumulate_reference(&a, &v)
            );
        }
    }

    #[test]
    fn matrix_products_match_reference() {
        let inputs = inputs();
        let rows: Array<NttVector<U3>, U3> = Array::from_fn(|i| {
            NttVector::new(Array::from_fn(|j| NttPolynomial::new(inputs[3 * i + j])))
        });
        let v: NttVector<U3> =
            NttVector::new(Array::from_fn(|j| NttPolynomial::new(inputs[9 + j])));
        let prepared = prepare(&v);

        let product = matrix_multiply(&rows, &prepared);
        let transposed = matrix_transpose_multiply(&rows, &prepared);
        for i in 0..3 {
            assert_eq!(product.0[i], multiply_accumulate_reference(&rows[i], &v));
            let column: NttVector<U3> = NttVector::new(Array::from_fn(|j| rows[j].0[i].clone()));
            assert_eq!(transposed.0[i], multiply_accumulate_reference(&column, &v));
        }
    }
}
