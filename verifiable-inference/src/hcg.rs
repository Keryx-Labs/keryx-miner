//! Gated hyper-connections: `n` residual streams, each half reading the mean of the normed streams
//! under per-channel gates and adding its output to each stream with one weight.

use crate::chain::{self, ChainCtx, EPS_HC, RESID_CHUNK_RMS_MIN, RESID_RMS_MAX, RESID_RMS_MIN, Resid};
use crate::manifest::{self, Chain, HcgLinks, LayerLinks, ProductLink};
use crate::merkle::{B3_CHUNK, Hash, b3_fold, b3_verify};
use crate::opening::{EntryOpening, LinkOpening, ResidAdd, ResidPoint, ResidSrc};
use crate::verify::{Fail, PosShape, ResponseCtx, TierCtx, open_entry};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + libm::exp(-x))
}

/// Input of an up product from the down output `y` of `n` streams.
pub fn up_input(y: f64, n: usize) -> f64 {
    let x = y / n as f64;
    x * sigmoid(x)
}

/// Gated mean of the normed stream values `x` of a channel under the gate outputs `g`.
pub fn gated_mean(x: impl Iterator<Item = (f64, f32)>, n: usize) -> f64 {
    x.map(|(v, g)| v * sigmoid(g as f64)).sum::<f64>() / n as f64
}

/// Weight of a half's output in a stream from its value of the down output.
pub fn stream_weight(y: f32, n: usize) -> f64 {
    2.0 * sigmoid(y as f64 / n as f64)
}

/// First block and block count of the aligned fragment holding `block` of `k` values: it stays
/// within one output chunk and one stream.
pub fn fragment(block: u64, k: u64) -> (u64, u64) {
    let b0 = block / chain::NORM_FRAGMENT_BLOCKS * chain::NORM_FRAGMENT_BLOCKS;
    (b0, chain::NORM_FRAGMENT_BLOCKS.min(k.div_ceil(32).saturating_sub(b0)))
}

/// The mix links of layer `layer`, and the layer's.
fn layer_links(tier: &TierCtx, ctx: &ChainCtx, layer: u64, le: &EntryOpening) -> Result<(HcgLinks, LayerLinks), Fail> {
    let e = open_entry(tier, le, ctx.layer_base as u64 + layer)?;
    match e.chain {
        Chain::Layer(ll) if e.role == manifest::ROLE_LAYER && ll.layer as u64 == layer => Ok((ll.hcg.ok_or(Fail::Manifest)?, ll)),
        _ => Err(Fail::Manifest),
    }
}

/// Verify the link of a product input under gated hyper-connections: `(x, layout, k, block)` the
/// committed input, its layout and length, and the drawn block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_link(
    tier: &TierCtx,
    ctx: &ChainCtx,
    pos_root: &Hash,
    shape: &PosShape,
    tok: u32,
    pl: &ProductLink,
    rank: u64,
    (x, layout, k, block): (&[u8], u8, u64, u64),
    link: &LinkOpening,
) -> Result<(), Fail> {
    let (b0, n) = fragment(block, k);
    let (lo, hi) = (b0 * 32, (b0 * 32 + n * 32).min(k));
    if lo >= hi {
        return Err(Fail::Shape);
    }
    let ones = vec![1f32; (hi - lo) as usize];
    if pl.link == manifest::LINK_HCG_UP {
        let LinkOpening::Source { src, y, ids: None } = link else { return Err(Fail::Shape) };
        let se = open_entry(tier, src, pl.src as u64)?;
        let per = (B3_CHUNK / 4) as u64;
        let n_hc = pl.norm as u64;
        if !matches!(se.role, manifest::ROLE_PRODUCT | manifest::ROLE_OUTPUT) || !matches!(se.m, m if m == k || m == k + n_hc) || !(2..=16).contains(&n_hc) || lo / per != (hi - 1) / per {
            return Err(Fail::Manifest);
        }
        let h = chain::leaf_chunk(pos_root, shape, 2 * pl.src as u64 + 1, y, 4 * se.m, lo / per)?;
        let mut v = vec![0f64; k as usize];
        for j in lo..hi {
            let y = *h.get((j - lo / per * per) as usize).ok_or(Fail::Shape)?;
            v[j as usize] = up_input(y as f64, n_hc as usize);
        }
        return chain::fragment_link(x, layout, k as usize, &v, &ones, b0, n);
    }

    let (LinkOpening::HcgIn { layer: le, src, .. } | LinkOpening::HcgPre { layer: le, src, .. }) = link else { return Err(Fail::Shape) };
    let layer = pl.layer as u64;
    let (hc, ll) = layer_links(tier, ctx, layer, le)?;
    let nh = hc.n_hc as u64;
    let np = tier.n_products;
    let head = matches!(pl.link, manifest::LINK_HCG_HEAD_IN | manifest::LINK_HCG_HEAD_PRE);
    let attn = matches!(pl.link, manifest::LINK_HCG_ATTN_IN | manifest::LINK_HCG_ATTN_PRE);
    let leaf = match (head, attn) {
        (true, _) if layer + 1 == ctx.n_layers as u64 => Some(chain::resid_leaf(np, layer, Resid::Out)),
        (true, _) => return Err(Fail::Manifest),
        (_, true) => chain::attn_source(tier, ctx, &ll)?,
        (_, false) => Some(chain::resid_leaf(np, layer, Resid::Attn)),
    };
    let (down, up, norm) = hc.half(attn);
    let dim = match link {
        LinkOpening::HcgIn { .. } if k.is_multiple_of(nh) => k / nh,
        LinkOpening::HcgIn { .. } => return Err(Fail::Manifest),
        _ => k,
    };
    if dim == 0 || (!head && pl.norm != norm) {
        return Err(Fail::Manifest);
    }
    let r = chain::hc_streams(tier, ctx, pos_root, shape, src, leaf, nh, dim, tok)?;
    let bounded = |s: &[f32]| leaf.is_none() || (RESID_RMS_MIN..=RESID_RMS_MAX).contains(&chain::rms(s));
    match link {
        LinkOpening::HcgIn { norm: w, .. } => {
            // a fragment stays within one stream
            let s = lo / dim;
            if !matches!(pl.link, manifest::LINK_HCG_ATTN_IN | manifest::LINK_HCG_FFN_IN | manifest::LINK_HCG_HEAD_IN)
                || pl.src != manifest::NONE
                || (!head && rank != down as u64)
                || (hi - 1) / dim != s
            {
                return Err(Fail::Manifest);
            }
            let stream = &r[(s * dim) as usize..((s + 1) * dim) as usize];
            if !bounded(stream) {
                return Err(Fail::Mismatch);
            }
            let mut v = vec![0f64; k as usize];
            v[(s * dim) as usize..((s + 1) * dim) as usize].copy_from_slice(&chain::rms_scaled(stream, ctx.eps, 1.0));
            let w = chain::f32_weights(tier, w, pl.norm, k, lo, hi - lo)?;
            chain::fragment_link(x, layout, k as usize, &v, &w, b0, n)
        }
        LinkOpening::HcgPre { gate, norm: ne, weights, .. } => {
            let per = (B3_CHUNK / 4) as u64;
            if !matches!(pl.link, manifest::LINK_HCG_ATTN_PRE | manifest::LINK_HCG_FFN_PRE | manifest::LINK_HCG_HEAD_PRE)
                || (!head && pl.src != up)
                || !dim.is_multiple_of(per)
                || lo / per != (hi - 1) / per
            {
                return Err(Fail::Manifest);
            }
            if gate.len() as u64 != nh || weights.len() as u64 != nh {
                return Err(Fail::Shape);
            }
            let len = (hi - lo) as usize;
            let at = (lo % per) as usize;
            let mut terms: Vec<Vec<(f64, f32)>> = vec![Vec::with_capacity(nh as usize); len];
            for (s, (gc, wr)) in (0u64..).zip(gate.iter().zip(weights)) {
                let stream = &r[(s * dim) as usize..((s + 1) * dim) as usize];
                if !bounded(stream) {
                    return Err(Fail::Mismatch);
                }
                let xn = chain::rms_scaled(stream, ctx.eps, 1.0);
                let g = chain::leaf_chunk(pos_root, shape, 2 * pl.src as u64 + 1, gc, 4 * nh * dim, (s * dim + lo) / per)?;
                let w = chain::f32_weights(tier, &(ne.clone(), wr.clone()), pl.norm, nh * dim, s * dim + lo, hi - lo)?;
                let g = g.get(at..at + len).ok_or(Fail::Shape)?;
                for (j, t) in terms.iter_mut().enumerate() {
                    t.push((xn[lo as usize + j] * w[j] as f64, g[j]));
                }
            }
            let mut v = vec![0f64; k as usize];
            for (j, t) in terms.into_iter().enumerate() {
                v[lo as usize + j] = gated_mean(t.into_iter(), nh as usize);
            }
            chain::fragment_link(x, layout, k as usize, &v, &ones, b0, n)
        }
        _ => Err(Fail::Shape),
    }
}

/// A gated hyper-connection residual on the drawn chunk of one stream:
/// `R'[s] = R[s] + 2 sigmoid(y[rank + s] / n) o`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_resid(
    tier: &TierCtx,
    ctx: &ChainCtx,
    resp: &ResponseCtx,
    seed: &Hash,
    p: &ResidPoint,
    (layer, kind, t, d2): (u64, Resid, u64, u64),
    ll: &LayerLinks,
    hc: &HcgLinks,
    rank: u64,
    dim: u64,
) -> Result<(), Fail> {
    let np = tier.n_products;
    let shape = chain::shape(tier, ctx, p.tok);
    let n = hc.n_hc as u64;
    let (s, jc, per) = chain::hc_resid_chunk(d2, n, dim).ok_or(Fail::Shape)?;
    let total = 4 * n * dim;
    let c = s * per + jc;
    let ResidAdd::Hcg(h) = &p.add else { return Err(Fail::Shape) };
    let dst_leaf = chain::chunk_leaf(&p.dst, total, c)?;
    let pos_root = b3_fold(shape.n_leaves, chain::resid_leaf(np, layer, kind), &dst_leaf, &p.dst.leaf_path).ok_or(Fail::Trace)?;
    if p.n_ubatch != crate::verify::expected_ubatch(t, resp.n_prompt) {
        return Err(Fail::Mismatch);
    }
    if !b3_verify(&resp.trace_root, resp.n_pos as u64, t, &pos_root, &p.pos_path)
        || !b3_verify(&pos_root, shape.n_leaves, shape.meta_index, &shape.meta_hash(t, p.n_ubatch), &p.meta_path)
    {
        return Err(Fail::Trace);
    }
    let dst = chain::finite_f32s(&p.dst.chunk)?;
    if !(RESID_CHUNK_RMS_MIN..=RESID_RMS_MAX).contains(&chain::rms(&dst)) {
        return Err(Fail::Mismatch);
    }
    let len = dst.len();
    let off = (jc * B3_CHUNK as u64 / 4) as usize;
    let src: Vec<f32> = match (kind, layer, &p.src) {
        (Resid::Attn, 0, ResidSrc::Token(e, r)) => {
            let row = chain::embedding(tier, ctx, &(e.clone(), r.clone()), p.tok, dim)?;
            row.get(off..off + len).ok_or(Fail::Shape)?.iter().map(|&x| (x as f64 * ctx.embd_scale) as f32).collect()
        }
        (Resid::Attn, 0, _) => return Err(Fail::Shape),
        (_, _, ResidSrc::Chunk(sc)) => {
            let leaf = if kind == Resid::Attn { chain::attn_source(tier, ctx, ll)?.ok_or(Fail::Shape)? } else { chain::resid_leaf(np, layer, Resid::Attn) };
            chain::leaf_chunk(&pos_root, &shape, leaf, sc, total, c)?
        }
        _ => return Err(Fail::Shape),
    };
    let o = chain::leaf_chunk(&pos_root, &shape, 2 * rank + 1, &h.o, 4 * dim, jc)?;
    let (o, o_mag, slack) = match (kind, ll.moe, &h.moe) {
        (Resid::Out, Some(moe), Some(m)) => {
            chain::hc_moe_out(tier, ctx, &pos_root, &shape, seed, (layer, dim, jc, p.n_ubatch), &moe, m, &o, h.shexp_gate.as_ref())?
        }
        (Resid::Out, Some(_), None) | (_, _, Some(_)) => return Err(Fail::Shape),
        _ if h.shexp_gate.is_some() => return Err(Fail::Shape),
        _ => (o.iter().map(|&v| v as f64).collect(), o.iter().map(|&v| (v as f64).abs()).collect(), vec![0.0; o.len()]),
    };
    // the down product commits the up inputs, then the weight of each stream
    let (down, up, _) = hc.half(kind == Resid::Attn);
    let ue = open_entry(tier, &h.up, up as u64)?;
    let trimmed = ctx.trim_last && layer + 1 == ctx.n_layers as u64;
    if !chain::layer_role(ue.role, trimmed) || ue.m != n * dim {
        return Err(Fail::Manifest);
    }
    let i = ue.k + s;
    let per_chunk = (B3_CHUNK / 4) as u64;
    let y = chain::leaf_chunk(&pos_root, &shape, 2 * down as u64 + 1, &h.inject, 4 * (ue.k + n), i / per_chunk)?;
    let w = stream_weight(*y.get((i % per_chunk) as usize).ok_or(Fail::Shape)?, n as usize);
    if o.len() != len || src.len() != len {
        return Err(Fail::Shape);
    }
    for j in 0..len {
        let want = src[j] as f64 + w * o[j];
        let tol = EPS_HC * ((src[j] as f64).abs() + w * o_mag[j]) + w * slack[j] + f32::MIN_POSITIVE as f64;
        if !tol.is_finite() || !(dst[j] as f64 - want).abs().partial_cmp(&tol).is_some_and(std::cmp::Ordering::is_le) {
            return Err(Fail::Mismatch);
        }
    }
    Ok(())
}
