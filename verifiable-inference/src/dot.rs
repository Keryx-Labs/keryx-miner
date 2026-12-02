//! Recomputation of one matmul output element.

use crate::{q8, quant};

/// Recomputed output and its error scale.
#[derive(Debug, Clone, Copy)]
pub struct Recomputed {
    pub y_hat: f64,
    pub scale: f64,
}

/// Output element of weight row `row` applied to activation row `x_leaf`.
pub fn canonical_dot(wtype: u32, row: &[u8], k: usize, x_leaf: &[u8], layout: u8) -> Option<Recomputed> {
    let w = quant::dequant_row(wtype, row, k)?;
    let (x, s) = q8::decode(x_leaf, layout, k)?;
    let scale: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();

    if layout == q8::MMQ_DS4 && (wtype == quant::Q4_K || wtype == quant::Q5_K) {
        let (w_eff, b_h) = quant::k_tile_form(wtype, row, k)?;
        let s = s?;
        let main: f64 = w_eff.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
        let min: f64 = s.iter().zip(&b_h).map(|(&a, &b)| a as f64 * b as f64).sum();
        return Some(Recomputed { y_hat: main - min, scale });
    }

    if layout == q8::MMVQ && wtype == quant::Q5_1 {
        // the vector kernel multiplies the half scales in half precision: d5 d8 and m5 s8 are rounded to f16
        let (mut y_hat, mut mag) = (0f64, 0f64);
        for (blk, xb) in row.chunks_exact(24).zip(x_leaf.chunks_exact(36)).take(k / 32) {
            let (d5, m5) = (crate::f16::read(blk, 0), crate::f16::read(blk, 2));
            let (d8, s8) = (crate::f16::read(xb, 0), crate::f16::read(xb, 2));
            let qh = u32::from_le_bytes(blk[4..8].try_into().ok()?);
            let (mut sumi, mut absi) = (0i64, 0i64);
            for j in 0..32 {
                let lo = if j < 16 { blk[8 + j] & 0x0f } else { blk[8 + j - 16] >> 4 };
                let q = (lo | ((((qh >> j) & 1) as u8) << 4)) as i64;
                let p = q * (xb[4 + j] as i8) as i64;
                sumi += p;
                absi += p.abs();
            }
            let (dd, ms) = (crate::f16::round(d5 * d8) as f64, crate::f16::round(m5 * s8) as f64);
            y_hat += dd * sumi as f64 + ms;
            mag += dd.abs() * absi as f64 + ms.abs();
        }
        return Some(Recomputed { y_hat, scale: scale.max(mag) });
    }

    if layout == q8::MMQ_D2S6 && wtype == quant::Q2_K {
        let sums = q8::d2s6_sums(x_leaf, k)?;
        let (mut main, mut min) = (0f64, 0f64);
        for (b, blk) in row.chunks_exact(84).take(k / 256).enumerate() {
            let (d, dmin) = (crate::f16::read(blk, 80), crate::f16::read(blk, 82));
            for g in 0..16 {
                let sc = blk[g];
                let (ds, ms) = (crate::f16::round(d * (sc & 0xf) as f32) as f64, crate::f16::round(dmin * (sc >> 4) as f32) as f64);
                let mut dot = 0f64;
                let mut sx = 0f64;
                for v in 16 * g..16 * g + 16 {
                    let q = (blk[16 + 32 * (v / 128) + v % 32] >> (2 * ((v / 32) % 4))) & 3;
                    let xv = x[256 * b + v] as f64;
                    dot += q as f64 * xv;
                    sx += xv;
                }
                main += ds * dot;
                let (blk128, g8) = ((256 * b + 16 * g) / 128, g % 8);
                min += ms * if g8 < 6 { sums[6 * blk128 + g8] as f64 } else { sx };
            }
        }
        return Some(Recomputed { y_hat: main - min, scale });
    }

    let mut y_hat: f64 = w.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
    if layout == q8::MMVQ
        && let Some((dw, off)) = quant::offset_block_scales(wtype, row, k)
    {
        let s = s.as_ref()?;
        for b in 0..k / 32 {
            let sq: f64 = x[32 * b..32 * b + 32].iter().map(|&v| v as f64).sum();
            y_hat += off * dw[b] as f64 * (sq - s[b] as f64);
        }
    }
    if (layout == q8::MMVQ || layout == q8::MMQ_DS4)
        && let Some(mw) = quant::min_block_offsets(wtype, row, k)
    {
        let s = s.as_ref()?;
        for b in 0..k / 32 {
            let sq: f64 = x[32 * b..32 * b + 32].iter().map(|&v| v as f64).sum();
            y_hat += mw[b] as f64 * (s[b] as f64 - sq);
        }
    }
    Some(Recomputed { y_hat, scale })
}

pub fn accept(y: f32, r: &Recomputed, eps: f64) -> bool {
    (y as f64 - r.y_hat).abs() <= eps * r.scale
}
