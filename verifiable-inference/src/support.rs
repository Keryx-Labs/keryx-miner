//! Structural support of a manifest by the attention and recurrent verifiers: the checks that
//! depend only on the manifest and the draw, never on an opening.

use crate::attn::Prep;
use crate::attn_blocks::{BlockTree, partial_len};
use crate::chain::{ChainCtx, gqa_shape, seq_layout};
use crate::manifest::{self, AttnLinks, Chain, Entry, LayerLinks, RecurLinks};
use crate::merkle::B3_CHUNK;
use crate::recur::RECUR_ROWS;
use crate::seq::SeqLayout;

/// Whether every attention and recurrent point drawable on `entries`, up to `n_pos_max`
/// positions, has a shape the verifiers accept; the first layer that has none otherwise.
pub fn check_manifest(entries: &[Entry], ctx: &ChainCtx, n_pos_max: u64) -> Result<(), String> {
    let entry = |i: u32| entries.get(i as usize).ok_or_else(|| format!("entry {i} missing"));
    let sl = seq_layout(ctx);
    let (mut n_attn, mut n_recur) = (0, 0);
    for l in 0..ctx.n_layers {
        let le = entry(ctx.layer_base + l)?;
        let ll = match le.chain {
            Chain::Layer(ll) if le.role == manifest::ROLE_LAYER && ll.layer == l => ll,
            _ => return Err(format!("layer {l}: no layer entry")),
        };
        if let Some(a) = ll.attn {
            n_attn += 1;
            attn_layer(&entry, ctx, &sl, &ll, &a, n_pos_max).map_err(|e| format!("layer {l} attention: {e}"))?;
        }
        if let Some(r) = ll.recur {
            n_recur += 1;
            recur_layer(&entry, ctx, &sl, &ll, &r).map_err(|e| format!("layer {l} recurrence: {e}"))?;
        }
    }
    if n_attn != ctx.n_attn || n_recur != ctx.n_recur {
        return Err(format!("{n_attn} attention and {n_recur} recurrent layers for {} and {}", ctx.n_attn, ctx.n_recur));
    }
    Ok(())
}

fn norm_entry<'a>(entry: &impl Fn(u32) -> Result<&'a Entry, String>, i: u32, k: u64) -> Result<Option<Vec<f32>>, String> {
    if i == manifest::NONE {
        return Ok(None);
    }
    let e = entry(i)?;
    if e.role != manifest::ROLE_NORM || e.wtype != 0 || e.k != k {
        return Err(format!("entry {i} is not a {k}-wide norm"));
    }
    Ok(Some(vec![1.0; k as usize]))
}

fn attn_layer<'a>(
    entry: &impl Fn(u32) -> Result<&'a Entry, String>,
    ctx: &ChainCtx,
    sl: &SeqLayout,
    ll: &LayerLinks,
    a: &AttnLinks,
    n_pos_max: u64,
) -> Result<(), String> {
    if ctx.n_attn == 0 || ctx.n_attn > ctx.n_layers || ctx.seq_heads == 0 || a.slot >= ctx.n_attn {
        return Err("context or slot".into());
    }
    if a.softcap != 0 || a.v_norm > 1 || a.gated > 1 {
        return Err("softcap, value norm or gate".into());
    }
    if let Some(c) = ll.comp {
        return comp_attn_layer(entry, ctx, sl, a, &c);
    }
    let hd = a.head_dim as usize;
    if hd == 0 || !hd.is_multiple_of(32) {
        return Err("head dim".into());
    }
    if let Some(d) = ll.dsa {
        if d.sel >= ctx.n_sel || d.kpool < 2 || d.n_top == 0 {
            return Err("selection".into());
        }
        if let Some(m) = d.mean {
            let dk = entry(d.ik)?.m;
            norm_entry(entry, m.q_norm, dk)?.zip(norm_entry(entry, d.k_norm, dk)?).ok_or("indexer norms")?;
            if !entry(d.iq)?.m.is_multiple_of(dk) || m.n_rot as u64 > dk || !dk.is_multiple_of(32) {
                return Err("indexer shape".into());
            }
        }
    }
    let mla = a.mla_rank != 0;
    let (row, dv) = if mla { (hd / 32 * 34, a.mla_rank as usize) } else { (2 * (hd / 32 * 34), hd) };
    let (c, b) = crate::attn_blocks::layer_block_params_out(row, partial_len(dv), ll.rel.is_some(), a.n_head as usize * dv).ok_or("block parameters")?;
    for t in [0, 1, n_pos_max / 2, n_pos_max - 1] {
        let start = if !mla && a.swa_window > 0 { (t + 1).saturating_sub(a.swa_window as u64) } else { 0 };
        BlockTree::new(start, t + 1, c, b).ok_or(format!("block tree at {t}"))?;
    }
    let none = manifest::NONE;
    let qe = entry(a.q)?;
    if mla {
        let (nh, r) = (a.n_head as usize, a.mla_rank as usize);
        let rope = hd.checked_sub(r).filter(|_| r.is_multiple_of(32) && nh > 0).ok_or("latent rank")?;
        let rope_ok = a.n_rot == 0 || (a.n_rot as usize == rope && matches!(a.rope_kind, crate::attn::ROPE_NORM | crate::attn::ROPE_NEOX));
        if a.n_head_kv != 1 || !rope_ok || a.swa_window != 0 || a.gated != 0 || a.v_norm != 0 || a.q_norm != none || a.rope_freqs != none {
            return Err("latent attention shape".into());
        }
        if a.v != none || a.k_norm == none || a.absorb == none {
            return Err("latent attention links".into());
        }
        if !qe.m.is_multiple_of(nh as u64) || (qe.m / nh as u64).checked_sub(rope as u64).is_none_or(|n| n == 0) {
            return Err("query width".into());
        }
        let oe = entry(if a.out == none { ll.proj } else { a.out })?;
        if oe.k as usize != r || oe.n_exp as usize != nh || oe.role != manifest::ROLE_HEADS {
            return Err("output heads".into());
        }
        sl.kcache(a.slot as u64, 0).zip(sl.lse(a.slot as u64, 0)).ok_or("key cache or mass leaf")?;
    } else {
        if a.absorb != none || a.out != none {
            return Err("grouped-query links".into());
        }
        let shape = gqa_shape(a);
        shape.group().ok_or("head grouping")?;
        if qe.m as usize != shape.n_head * hd * (1 + a.gated as usize) {
            return Err("query width".into());
        }
        if entry(ll.proj)?.k as usize != shape.n_head * hd {
            return Err("output width".into());
        }
        let (qn, kn, ff) = (norm_entry(entry, a.q_norm, hd as u64)?, norm_entry(entry, a.k_norm, hd as u64)?, norm_entry(entry, a.rope_freqs, (a.n_rot / 2) as u64)?);
        let prep = Prep { q_norm: qn.as_deref(), k_norm: kn.as_deref(), v_norm: a.v_norm == 1, freqs: ff.as_deref(), eps: ctx.eps };
        if !prep.fits(&shape) {
            return Err("norm widths".into());
        }
        for kv in 0..a.n_head_kv as u64 {
            sl.kcache(a.slot as u64, kv).zip(sl.lse(a.slot as u64, kv)).ok_or("cache or mass leaf")?;
        }
    }
    Ok(())
}

/// A compressed attention layer: one latent key head that is also the value, a window, the
/// selected compressed rows of its source, sinks, and grouped output heads.
fn comp_attn_layer<'a>(entry: &impl Fn(u32) -> Result<&'a Entry, String>, ctx: &ChainCtx, sl: &SeqLayout, a: &AttnLinks, c: &manifest::CompLinks) -> Result<(), String> {
    let none = manifest::NONE;
    let hd = a.head_dim as usize;
    if a.n_head == 0 || a.n_head_kv != 1 || a.v != none || a.mla_rank != 0 || hd == 0 || !hd.is_multiple_of(32) || a.swa_window == 0 || a.n_rot as usize > hd {
        return Err("compressed attention shape".into());
    }
    let (cl, b) = crate::attn_blocks::block_params_out(crate::dsv41::COMP_ROW_COST, partial_len(hd), a.n_head as usize * hd).ok_or("block parameters")?;
    BlockTree::new(0, a.swa_window as u64 + c.n_top as u64, cl, b).ok_or("block tree")?;
    if entry(a.q)?.m != a.n_head as u64 * hd as u64 {
        return Err("query width".into());
    }
    let oe = entry(a.out)?;
    if oe.role != manifest::ROLE_HEADS || oe.k as usize % hd != 0 || oe.k * oe.n_exp as u64 != a.n_head as u64 * hd as u64 {
        return Err("output heads".into());
    }
    norm_entry(entry, a.k_norm, hd as u64)?.ok_or("key norm")?;
    norm_entry(entry, c.sinks, a.n_head as u64)?.ok_or("sinks")?;
    sl.kcache(a.slot as u64, 0).zip(sl.lse(a.slot as u64, 0)).ok_or("key cache or mass leaf")?;
    if c.ratio > 0 {
        sl.comp(c.slot as u64).ok_or("compressed row leaf")?;
        if c.sel >= ctx.n_sel || c.n_top == 0 || (c.row_len as usize) < hd {
            return Err("selection".into());
        }
    }
    Ok(())
}

fn recur_layer<'a>(entry: &impl Fn(u32) -> Result<&'a Entry, String>, ctx: &ChainCtx, sl: &SeqLayout, ll: &LayerLinks, r: &RecurLinks) -> Result<(), String> {
    if ctx.n_recur == 0 || ctx.seq_heads == 0 || r.slot >= ctx.n_recur {
        return Err("context or slot".into());
    }
    let (hd, nv, nk, cl) = (r.head_dim as usize, r.n_v_heads as usize, r.n_k_heads as usize, r.conv_len as u64);
    if !manifest::recur_kind_known(r.kind) || !(1..=8).contains(&cl) || r.interval == 0 {
        return Err("kind, convolution or interval".into());
    }
    let kda = manifest::per_key_decay(r.kind);
    if hd == 0 || !hd.is_multiple_of(32) || !(hd as u64).is_multiple_of(RECUR_ROWS) || nk == 0 || !nv.is_multiple_of(nk) || nv > ctx.seq_heads as usize || (kda && nk != nv) {
        return Err("heads".into());
    }
    if entry(r.decay)?.role != manifest::ROLE_PRODUCT {
        return Err("decay product".into());
    }
    if entry(ll.proj)?.k != (nv * hd) as u64 {
        return Err("output width".into());
    }
    let gw = if kda { hd } else { 1 };
    let at = r.outputs().ok_or("merged products")?;
    for (i, m) in [(r.q, at.qkv), (r.k, at.qkv), (r.v, at.qkv), (r.beta, at.beta), (r.gate, at.gate.1), (r.decay, at.decay.1)] {
        if entry(i)?.m != m {
            return Err(format!("outputs of product {i}"));
        }
    }
    let conv = cl * if kda { nv * hd } else { (2 * nk + nv) * hd } as u64;
    for (i, k) in [(r.conv_q, conv), (r.conv_k, conv), (r.conv_v, conv), (r.dt, (nv * gw) as u64), (r.a, nv as u64), (r.norm, hd as u64)] {
        norm_entry(entry, i, k)?;
    }
    let per = B3_CHUNK / 4;
    let fits = |off: usize, n: usize| off % per + n <= per;
    for h in 0..nv {
        let hk = h % nk;
        let taps = if kda { [h * hd; 3] } else { [hk * hd, (nk + hk) * hd, 2 * nk * hd + h * hd] };
        if !taps.iter().all(|&o| fits(o, hd)) || !fits(h, 1) || !fits(at.decay.0 as usize + h * gw, gw) || !fits(at.gate.0 as usize + h * hd, hd) {
            return Err(format!("head {h} straddles a chunk"));
        }
        sl.record(r.slot as u64, h as u64).zip(sl.checkpoint(r.slot as u64, h as u64)).ok_or(format!("head {h} sequence leaves"))?;
    }
    Ok(())
}
