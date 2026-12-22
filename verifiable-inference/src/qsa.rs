//! Indexer selection whose pool key is the normed, rotated mean of the members' keys.

use crate::attn::{rms_norm, rope_neox};
use crate::chain::{ChainCtx, dsa_pools, f32_weights, n_router, sel_leaf, shape_any};
use crate::dsa::{ACC_REL, FLIPS, Flip, SCALE_REL, SEL_DRAWS, drawn_pools, f32_leaf, leaf_root, q8_0_cache};
use crate::manifest::{self, DsaLinks, MeanPool};
use crate::merkle::{Hash, b3_verify};
use crate::opening::{LeafBytes, SelOpeningPoint};
use crate::verify::{Fail, ResponseCtx, TierCtx, open_entry};

/// Single-precision error of a rotary angle, per position.
const ANGLE_REL: f64 = 4e-8;

/// Rotation of an indexer head: the rotated values and the base.
#[derive(Clone, Copy, Debug)]
pub struct Rope {
    pub n_rot: usize,
    pub base: f64,
}

/// Key of the pool of `keys` whose first member is at `pos`, as the cache holds it, and the
/// rounding flips that can move it.
pub fn mean_key(keys: &[&[f32]], w: &[f32], rope: Rope, pos: u64, eps: f64) -> Option<(Vec<f64>, Vec<Flip>)> {
    let (n, d) = (keys.len(), w.len());
    if n < 2 || !d.is_multiple_of(32) || rope.n_rot > d || !rope.n_rot.is_multiple_of(2) || keys.iter().any(|k| k.len() != d) {
        return None;
    }
    let ks: Vec<(Vec<f64>, Vec<f64>)> = keys.iter().map(|k| q8_0_cache(&k.iter().map(|&x| x as f64).collect::<Vec<_>>())).collect();
    let mean: Vec<f64> = (0..d).map(|i| ks.iter().map(|k| k.0[i]).sum::<f64>() / n as f64).collect();
    let r = 1.0 / libm::sqrt(mean.iter().map(|x| x * x).sum::<f64>() / d as f64 + eps);
    let mut key = mean;
    rms_norm(&mut key, Some(w), eps);
    rope_neox(&mut key, pos, rope.n_rot, rope.base, None);
    let (q, step) = q8_0_cache(&key);
    if key.iter().any(|x| !x.is_finite()) {
        return None;
    }
    // what a change `e` of member value `i` moves, through the norm and the rotation
    let half = rope.n_rot / 2;
    let moved = |i: usize, e: f64| -> Flip {
        let e = e / n as f64 * r * (w[i] as f64).abs();
        if i >= rope.n_rot {
            return vec![(i, e)];
        }
        let mut unit = vec![0f64; rope.n_rot];
        unit[i] = 1.0;
        rope_neox(&mut unit, pos, rope.n_rot, rope.base, None);
        let pair = i % half;
        vec![(pair, e * unit[pair].abs()), (pair + half, e * unit[pair + half].abs())]
    };
    let mut flips: Vec<Flip> = Vec::new();
    for (v, s) in &ks {
        flips.extend((0..d).map(|i| moved(i, s[i])));
        flips.extend((0..d).step_by(32).map(|b| (b..b + 32).flat_map(|i| moved(i, v[i].abs() * SCALE_REL)).collect::<Flip>()));
    }
    flips.extend((0..d).map(|i| vec![(i, step[i])]));
    flips.extend((0..d).step_by(32).map(|b| (b..b + 32).map(|i| (i, q[i].abs() * SCALE_REL)).collect::<Flip>()));
    Some((q, flips))
}

/// Query heads `q` (end to end, `w.len()` values each) normed, weighted and rotated at `pos`.
pub fn query_heads(q: &[f32], w: &[f32], rope: Rope, pos: u64, eps: f64) -> Option<Vec<f64>> {
    let d = w.len();
    if d == 0 || q.is_empty() || !q.len().is_multiple_of(d) || rope.n_rot > d || !rope.n_rot.is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(q.len());
    for h in q.chunks_exact(d) {
        let mut x: Vec<f64> = h.iter().map(|&v| v as f64).collect();
        rms_norm(&mut x, Some(w), eps);
        rope_neox(&mut x, pos, rope.n_rot, rope.base, None);
        out.extend(x);
    }
    out.iter().all(|x| x.is_finite()).then_some(out)
}

/// Score `sum_h relu(q_h . key) / sqrt(d)` of a pool key for the query heads at `t`, and its
/// tolerance given the `flips` of the key and the rotations at `t` and `pos`.
pub fn mean_score(q: &[f64], key: &[f64], flips: &[Flip], rope: Rope, t: u64, pos: u64) -> Option<(f64, f64)> {
    let d = key.len();
    if d == 0 || q.is_empty() || !q.len().is_multiple_of(d) {
        return None;
    }
    let scale = 1.0 / libm::sqrt(d as f64);
    let half = rope.n_rot / 2;
    let (mut s, mut tol) = (0f64, f64::MIN_POSITIVE);
    let mut c = vec![0f64; d];
    for qh in q.chunks_exact(d) {
        s += qh.iter().zip(key).map(|(a, b)| a * b).sum::<f64>().max(0.0);
        tol += ACC_REL * qh.iter().zip(key).map(|(a, b)| (a * b).abs()).sum::<f64>();
        // an angle error turns a pair of the dot product by as much
        let turn: f64 = (0..half).map(|i| libm::hypot(qh[i], qh[i + half]) * libm::hypot(key[i], key[i + half])).sum();
        tol += ANGLE_REL * (t + pos) as f64 * turn;
        c.iter_mut().zip(qh).for_each(|(c, a)| *c += a.abs());
    }
    let mut eff: Vec<f64> = flips.iter().map(|f| f.iter().map(|&(i, e)| c[i] * e).sum()).collect();
    let n = FLIPS.min(eff.len());
    if n > 0 {
        eff.select_nth_unstable_by(n - 1, |a, b| b.total_cmp(a));
    }
    tol += eff[..n].iter().sum::<f64>();
    let (s, tol) = (s * scale, tol * scale);
    (s.is_finite() && tol.is_finite()).then_some((s, tol))
}

/// Verify the selection point at position `t` of a layer under `dsa` with mean pool keys.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_mean_sel(
    tier: &TierCtx,
    ctx: &ChainCtx,
    resp: &ResponseCtx,
    seed: &Hash,
    op: &SelOpeningPoint,
    t: u64,
    dsa: &DsaLinks,
    mean: &MeanPool,
) -> Result<(), Fail> {
    let [eq, ek] = <[_; 2]>::try_from(op.entries.clone()).map_err(|_| Fail::Shape)?;
    let [wq, wk] = <[_; 2]>::try_from(op.norms.clone()).map_err(|_| Fail::Shape)?;
    if op.w != LeafBytes::default() || op.members.iter().any(|m| m.g != LeafBytes::default()) {
        return Err(Fail::Shape);
    }
    let (iq, ik) = (open_entry(tier, &eq, dsa.iq as u64)?, open_entry(tier, &ek, dsa.ik as u64)?);
    let (dk, kp) = (ik.m, dsa.kpool as u64);
    if iq.role != manifest::ROLE_PRODUCT || ik.role != manifest::ROLE_PRODUCT || dk == 0 || iq.m == 0 || !iq.m.is_multiple_of(dk) || kp < 2 {
        return Err(Fail::Manifest);
    }
    let q_norm = f32_weights(tier, &wq, mean.q_norm, dk, 0, dk)?;
    let k_norm = f32_weights(tier, &wk, dsa.k_norm, dk, 0, dk)?;
    let nleaves = shape_any(tier, ctx).n_leaves;
    let root_t = leaf_root(nleaves, sel_leaf(tier.n_products, ctx.n_layers as u64, n_router(ctx), dsa.sel as u64), &op.sel)?;
    if leaf_root(nleaves, 2 * dsa.iq as u64 + 1, &op.iq)? != root_t || !b3_verify(&op.pos_root, resp.n_pos as u64, t, &root_t, &op.pos_path) {
        return Err(Fail::Trace);
    }
    let (thr, pools) = dsa_pools(dsa, t, &op.sel.bytes).ok_or(Fail::Mismatch)?;
    let thr = thr as f64;
    if !thr.is_finite() {
        return Err(Fail::Mismatch);
    }
    let drawn = drawn_pools(seed, &pools, (t + 1) / kp);
    let range = match op.part {
        0 => 0..drawn.len(),
        crate::opening::SEL_PART_SELECTED => 0..SEL_DRAWS,
        crate::opening::SEL_PART_OUTSIDE => SEL_DRAWS..drawn.len(),
        _ => return Err(Fail::Shape),
    };
    if op.members.len() as u64 != range.len() as u64 * kp {
        return Err(Fail::Shape);
    }
    let eps = f32::from_bits(dsa.k_eps) as f64;
    let rope = Rope { n_rot: mean.n_rot as usize, base: f32::from_bits(mean.rope_base) as f64 };
    let q = query_heads(&f32_leaf(&op.iq.bytes, iq.m)?, &q_norm, rope, t, eps).ok_or(Fail::Mismatch)?;
    for (i, ms) in range.zip(op.members.chunks_exact(kp as usize)) {
        let first = drawn[i] * kp;
        let mut keys = Vec::with_capacity(kp as usize);
        for (p, m) in (first..).zip(ms) {
            let r = leaf_root(nleaves, 2 * dsa.ik as u64 + 1, &m.k)?;
            if !b3_verify(&op.pos_root, resp.n_pos as u64, p, &r, &m.pos_path) {
                return Err(Fail::Trace);
            }
            keys.push(f32_leaf(&m.k.bytes, dk)?);
        }
        let refs: Vec<&[f32]> = keys.iter().map(|k| &k[..]).collect();
        let (key, flips) = mean_key(&refs, &k_norm, rope, first, eps).ok_or(Fail::Mismatch)?;
        let (s, tol) = mean_score(&q, &key, &flips, rope, t, first).ok_or(Fail::Mismatch)?;
        if !(if i < SEL_DRAWS { s + tol >= thr } else { s - tol <= thr }) {
            return Err(Fail::Mismatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{self, n_pos_leaves};
    use crate::dsa::{SEL_POINT, verify_sel_point};
    use crate::manifest::{AttnLinks, Chain, Entry, LayerLinks, NONE};
    use crate::merkle::{b3_path, b3_root, rt_range_proof};
    use crate::opening::{ChunkRange, EntryOpening, SelMember};
    use crate::testkit::serialize;
    use crate::{draw, seq};

    const KP: usize = 4;
    const NTOP: usize = 3;
    const DK: usize = 64;
    const NH: usize = 4;
    const NP: u64 = 2;
    const NPOS: usize = 40;
    const EPS: f32 = 1e-6;
    const ROPE: Rope = Rope { n_rot: 32, base: 10_000_000.0 };
    const DSA: DsaLinks = DsaLinks {
        sel: 0,
        kpool: KP as u32,
        n_top: NTOP as u32,
        tail: 1,
        iq: 0,
        ik: 1,
        ig: NONE,
        w: NONE,
        k_norm: 4,
        k_bias: NONE,
        ape: NONE,
        k_eps: EPS.to_bits(),
        mean: Some(MeanPool { q_norm: 3, n_rot: 32, rope_base: 10_000_000f32.to_bits() }),
    };
    const SEL: usize = sel_leaf(NP, 1, 0, 0) as usize;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        None,
        /// The lowest pools, under the best threshold for them.
        Lowest,
        HighThreshold,
        /// Pool keys rotated at another position.
        OtherPosition,
        /// Pools keyed by their first member alone.
        FirstOnly,
        /// Queries without their norm weights.
        PlainQuery,
    }

    struct Kit {
        weights: Vec<u8>,
        chunks: Vec<Hash>,
        entries: Vec<Vec<u8>>,
        entry_leaves: Vec<Hash>,
        tier: TierCtx,
        ctx: ChainCtx,
        leaves: Vec<Vec<Vec<u8>>>,
        hashes: Vec<Vec<Hash>>,
        pos_roots: Vec<Hash>,
        pos_root: Hash,
    }

    fn vals(seed: u64, n: usize) -> Vec<f32> {
        (0..n).map(|i| blake3::hash(&[seed.to_le_bytes(), (i as u64).to_le_bytes()].concat()).as_bytes()[0] as f32 / 127.5 - 1.0).collect()
    }

    fn le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn entry(name: &str, role: u8, k: usize, m: usize, off: usize, chain: Chain) -> Vec<u8> {
        let n = if role == manifest::ROLE_NORM { 4 * k } else { 0 };
        let e = Entry {
            name: name.into(),
            wtype: if role == manifest::ROLE_PRODUCT { crate::quant::Q8_0 } else { 0 },
            k: k as u64,
            m: m as u64,
            n_exp: 1,
            chunk_base: (off / 32) as u64,
            n_bytes: n as u64,
            row_bytes: n as u32,
            role,
            glu_op: 0,
            glu_form: manifest::FORM_NONE,
            partner: NONE,
            bias: NONE,
            chain,
        };
        let mut b = serialize(&e);
        b.extend_from_slice(&manifest::chain_bytes(&e.chain));
        b
    }

    fn selection(fault: Fault, s: &[f64]) -> Vec<u8> {
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let k = NTOP.min(s.len());
        let (mut pools, thr) = match fault {
            Fault::Lowest => (order[s.len() - k..].to_vec(), order.get(s.len() - k).map_or(0.0, |&p| s[p])),
            Fault::HighThreshold => (order[..k].to_vec(), 1e3),
            _ => (order[..k].to_vec(), k.checked_sub(1).map_or(0.0, |i| s[order[i]])),
        };
        pools.sort();
        let mut b = (thr as f32).to_le_bytes().to_vec();
        b.extend(pools.iter().map(|&p| p as u32).chain(std::iter::repeat(u32::MAX)).take(NTOP).flat_map(|p| p.to_le_bytes()));
        b
    }

    fn build(fault: Fault) -> Kit {
        let q_norm: Vec<f32> = (0..DK).map(|i| 0.4 + 0.2 * (i % 7) as f32).collect();
        let k_norm: Vec<f32> = (0..DK).map(|i| 1.6 - 0.2 * (i % 6) as f32).collect();
        let weights: Vec<u8> = [le(&q_norm), le(&k_norm)].concat();
        let chunks: Vec<Hash> = weights.chunks_exact(32).map(|c| *blake3::hash(c).as_bytes()).collect();
        let attn = AttnLinks {
            q: 0, k: 1, v: 1, q_norm: NONE, k_norm: NONE, n_head: 1, n_head_kv: 1, head_dim: 32, rope_kind: 1, n_rot: 0, rope_base: 0,
            kq_scale: 1f32.to_bits(), swa_window: 0, softcap: 0, rope_freqs: NONE, v_norm: 0, gated: 1, slot: 0, mla_rank: 0, absorb: NONE, out: NONE,
        };
        let layer = LayerLinks {
            layer: 0, proj: 1, down: NONE, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: None, attn: Some(attn), recur: None, hc: None, hcg: None,
            dsa: Some(DSA), comp: None, engram: None, looped: None, rel: None, split: None,
        };
        let entries = vec![
            entry("blk.0.indexer.q_proj.weight", manifest::ROLE_PRODUCT, 512, NH * DK, 0, Chain::None),
            entry("blk.0.indexer.k_proj.weight", manifest::ROLE_PRODUCT, 512, DK, 0, Chain::None),
            entry("blk.0", manifest::ROLE_LAYER, 0, 0, 0, Chain::Layer(layer)),
            entry("blk.0.indexer.q_norm.weight", manifest::ROLE_NORM, DK, 1, 0, Chain::None),
            entry("blk.0.indexer.k_norm.weight", manifest::ROLE_NORM, DK, 1, 4 * DK, Chain::None),
        ];
        let entry_leaves: Vec<Hash> = entries.iter().map(|b| Entry::leaf(b)).collect();
        let tier = TierCtx {
            r_t: rt_range_proof(&chunks, 0, 1).0,
            n_chunks: chunks.len() as u64,
            m_t: rt_range_proof(&entry_leaves, 0, 1).0,
            n_entries: entries.len() as u64,
            n_products: NP,
        };
        let ctx = ChainCtx {
            output_role_feed: false, recur_out_f16: false, n_sel: 1, n_comp: 0, n_engram: 0, n_moe_out: 0, n_layers: 1, layer_base: 2, embd_entry: 0,
            eps: EPS as f64, embd_scale: 1.0, trim_last: false, n_used: 0, n_attn: 1, n_recur: 0, seq_heads: 1,
        };
        let iq: Vec<Vec<f32>> = (0..NPOS as u64).map(|t| vals(400 + t, NH * DK)).collect();
        let ik: Vec<Vec<f32>> = (0..NPOS as u64).map(|t| vals(500 + t, DK).iter().map(|x| 3.0 * x).collect()).collect();
        let ones = vec![1f32; DK];
        let leaves: Vec<Vec<Vec<u8>>> = (0..NPOS)
            .map(|t| {
                let q = query_heads(&iq[t], if fault == Fault::PlainQuery { &ones } else { &q_norm }, ROPE, t as u64, EPS as f64).unwrap();
                let s: Vec<f64> = (0..(t + 1) / KP)
                    .map(|p| {
                        let first = p * KP;
                        let keys: Vec<&[f32]> = (0..KP).map(|j| &ik[if fault == Fault::FirstOnly { first } else { first + j }][..]).collect();
                        let at = if fault == Fault::OtherPosition { 4000 * (p + 1) } else { first } as u64;
                        let (key, flips) = mean_key(&keys, &k_norm, ROPE, at, EPS as f64).unwrap();
                        mean_score(&q, &key, &flips, ROPE, t as u64, at).unwrap().0
                    })
                    .collect();
                let mut l = vec![Vec::new(); n_pos_leaves(NP, 1, 0) as usize + 1];
                l[1] = le(&iq[t]);
                l[3] = le(&ik[t]);
                l[SEL] = selection(fault, &s);
                *l.last_mut().unwrap() = chain::meta(t as u32, NPOS as u32, 7).to_vec();
                l
            })
            .collect();
        let hashes: Vec<Vec<Hash>> = leaves.iter().map(|l| l.iter().map(|b| *blake3::hash(b).as_bytes()).collect()).collect();
        let pos_roots: Vec<Hash> = hashes.iter().map(|h| b3_root(h)).collect();
        let pos_root = b3_root(&pos_roots);
        Kit { weights, chunks, entries, entry_leaves, tier, ctx, leaves, hashes, pos_roots, pos_root }
    }

    impl Kit {
        fn eo(&self, i: usize) -> EntryOpening {
            EntryOpening { index: i as u32, bytes: self.entries[i].clone(), path: rt_range_proof(&self.entry_leaves, i as u64, 1).1 }
        }

        fn norm(&self, i: usize) -> (EntryOpening, ChunkRange) {
            let n = DK / 8;
            let c = (i - 3) * n;
            (self.eo(i), ChunkRange { first_chunk: c as u64, chunks: self.weights[c * 32..(c + n) * 32].to_vec(), proof: rt_range_proof(&self.chunks, c as u64, n as u64).1 })
        }

        fn leaf(&self, t: usize, i: usize) -> LeafBytes {
            LeafBytes { bytes: self.leaves[t][i].clone(), leaf_path: b3_path(&self.hashes[t], i) }
        }

        fn open(&self, seed: &Hash) -> SelOpeningPoint {
            let first = (NTOP + 1) * KP - 1;
            let t = first + (draw::point(seed, SEL_POINT)[0] % (NPOS - first) as u64) as usize;
            let (_, pools) = dsa_pools(&DSA, t as u64, &self.leaves[t][SEL]).unwrap();
            let members = drawn_pools(seed, &pools, ((t + 1) / KP) as u64)
                .into_iter()
                .flat_map(|p| (0..KP).map(move |j| p as usize * KP + j))
                .map(|m| SelMember { pos_path: b3_path(&self.pos_roots, m), k: self.leaf(m, 3), g: LeafBytes::default() })
                .collect();
            SelOpeningPoint {
                response_txid: [1; 32],
                pos_root: self.pos_root,
                seq_root: [5; 32],
                layer: self.eo(2),
                entries: vec![self.eo(0), self.eo(1)],
                norms: vec![self.norm(3), self.norm(4)],
                pos_path: b3_path(&self.pos_roots, t),
                sel: self.leaf(t, SEL),
                iq: self.leaf(t, 1),
                w: LeafBytes::default(),
                members,
                part: 0,
            }
        }

        fn verify(&self, seed: &Hash, op: &SelOpeningPoint) -> Result<(), Fail> {
            let resp = ResponseCtx { trace_root: seq::trace_root(&self.pos_root, &[5; 32]), n_prompt: NPOS as u32, n_pos: NPOS as u32 };
            verify_sel_point(&self.tier, &self.ctx, &resp, seed, op)
        }
    }

    fn seeds() -> impl Iterator<Item = Hash> {
        (0..64u32).map(|s| *blake3::hash(&s.to_le_bytes()).as_bytes())
    }

    #[test]
    fn an_honest_selection_passes_and_round_trips() {
        let a = build(Fault::None);
        for s in seeds() {
            let op = a.open(&s);
            assert_eq!(SelOpeningPoint::decode(&op.encode()), Some(op.clone()));
            a.verify(&s, &op).unwrap_or_else(|e| panic!("{e:?}"));
            for h in op.split(op.encode().len() - 1).unwrap() {
                a.verify(&s, &h).unwrap_or_else(|e| panic!("{e:?}"));
            }
        }
    }

    #[test]
    fn a_selection_under_other_scores_is_caught() {
        for fault in [Fault::Lowest, Fault::HighThreshold, Fault::OtherPosition, Fault::FirstOnly, Fault::PlainQuery] {
            let a = build(fault);
            let fails: Vec<Fail> = seeds().filter_map(|s| a.verify(&s, &a.open(&s)).err()).collect();
            assert!(!fails.is_empty() && fails.iter().all(|&e| e == Fail::Mismatch), "{fault:?}: {fails:?}");
        }
    }

    #[test]
    fn unused_fields_stay_empty() {
        let a = build(Fault::None);
        let s = seeds().next().unwrap();
        let mut op = a.open(&s);
        op.w = op.iq.clone();
        assert_eq!(a.verify(&s, &op), Err(Fail::Shape));
        let mut op = a.open(&s);
        op.members[0].g = op.iq.clone();
        assert_eq!(a.verify(&s, &op), Err(Fail::Shape));
        let mut op = a.open(&s);
        op.norms.swap(0, 1);
        assert!(a.verify(&s, &op).is_err());
    }

    #[test]
    fn the_tolerance_stays_small_at_long_contexts() {
        let w = vec![1f32; DK];
        let (t, first) = (262_000u64, 131_072u64);
        let keys: Vec<Vec<f32>> = (0..KP as u64).map(|j| vals(900 + j, DK)).collect();
        let refs: Vec<&[f32]> = keys.iter().map(|k| &k[..]).collect();
        let q = query_heads(&vals(950, NH * DK), &w, ROPE, t, EPS as f64).unwrap();
        let (key, flips) = mean_key(&refs, &w, ROPE, first, EPS as f64).unwrap();
        let (_, tol) = mean_score(&q, &key, &flips, ROPE, t, first).unwrap();
        // the score of a key along every query head
        let full = q.chunks_exact(DK).map(|h| libm::sqrt(h.iter().map(|x| x * x).sum::<f64>())).sum::<f64>();
        assert!(tol < 0.1 * full, "{tol} of {full}");
    }

    #[test]
    fn the_descriptor_round_trips() {
        let a = build(Fault::None);
        match Entry::parse(&a.entries[2]).unwrap().0.chain {
            Chain::Layer(l) => assert_eq!(l.dsa, Some(DSA)),
            c => panic!("{c:?}"),
        }
    }
}
