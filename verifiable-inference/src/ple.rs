//! N-gram lookup whose value joins the streams twice: gated, and through a causal dilated
//! convolution of its gated, normed past.

use crate::chain::{self, ChainCtx, Resid};
use crate::engram::stream_gate;
use crate::manifest::{self, EngramLinks, LayerLinks, PleLinks};
use crate::merkle::{B3_CHUNK, b3_fold, b3_verify};
use crate::opening::EngramOpening;
use crate::quant;
use crate::verify::{Fail, ResponseCtx, TierCtx, open_bytes, open_entry};

/// Relative accumulation slack of the convolution.
const CONV_REL: f64 = 1e-5;

/// Ids of a token and its predecessors `toks` (`toks[0]` the token itself): an end of sequence
/// hides itself and everything before it, except as the token itself.
pub fn token_ids(toks: &[u32], eos: u32) -> Vec<Option<u32>> {
    let mut cut = false;
    toks.iter()
        .enumerate()
        .map(|(s, &t)| {
            cut |= s > 0 && t == eos;
            (!cut).then_some(t)
        })
        .collect()
}

/// Gate of a stream: normed key and stream times their weights, and the slack of that gate.
pub fn gate(key: &[f64], x: &[f64]) -> (f64, f64) {
    let scale = 1.0 / libm::sqrt(key.len() as f64);
    let dot = key.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() * scale;
    let mag = key.iter().zip(x).map(|(a, b)| (a * b).abs()).sum::<f64>() * scale;
    (stream_gate(dot), 0.25 * libm::sqrt(1e-5 * mag) + 1e-6)
}

/// SiLU of the convolution of `taps` (oldest first) under the weights `w`, and its slack.
pub fn conv_out(taps: &[f64], w: &[f32]) -> (f64, f64) {
    let y: f64 = taps.iter().zip(w).map(|(x, &w)| x * w as f64).sum();
    let mag: f64 = taps.iter().zip(w).map(|(x, &w)| (x * w as f64).abs()).sum();
    // the slope of the SiLU stays below 1.1
    (y / (1.0 + libm::exp(-y)), 1.1 * CONV_REL * mag)
}

/// Verify a lookup point: the drawn chunk of one stream after the lookup is the stream plus the
/// gated value plus the convolution output, and the gate is that of the stream and its key.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ple_point(
    tier: &TierCtx,
    ctx: &ChainCtx,
    resp: &ResponseCtx,
    op: &EngramOpening,
    ll: &LayerLinks,
    e: &EngramLinks,
    ple: &PleLinks,
    d: [u64; 4],
) -> Result<(), Fail> {
    let o = op.ple.as_deref().ok_or(Fail::Shape)?;
    let (np, nl, n_pos, layer) = (tier.n_products, ctx.n_layers as u64, resp.n_pos as u64, ll.layer as u64);
    let n = ll.hcg.ok_or(Fail::Manifest)?.n_hc as u64;
    let nr = chain::n_router(ctx);
    let out_leaf = chain::engram_leaf(np, nl, nr, ctx.n_sel as u64, e.module as u64);
    if e.out_leaf as u64 != out_leaf || ple.gates >= ctx.n_sel || layer == 0 {
        return Err(Fail::Manifest);
    }
    let ke = open_entry(tier, &op.kv, e.kv as u64)?;
    let dim = ke.m.checked_div(n).filter(|&x| x > 0 && x * n == ke.m).ok_or(Fail::Manifest)?;
    let per = (4 * dim).checked_div(B3_CHUNK as u64).filter(|&p| p > 0 && p * B3_CHUNK as u64 == 4 * dim).ok_or(Fail::Manifest)?;
    if ke.role != manifest::ROLE_PRODUCT {
        return Err(Fail::Manifest);
    }
    let t = d[0] % n_pos;
    let (cl, dil) = (ple.conv_len as u64, ple.dilation as u64);
    let n_taps = cl.min(t / dil + 1);
    if op.x.len() as u64 != per || op.key.len() as u64 != per || o.taps.len() as u64 != n_taps || op.value != Default::default() || op.gate != Default::default() {
        return Err(Fail::Shape);
    }
    let (s, jc) = (d[2] % n, (d[2] / n) % per);
    let shape = chain::shape_any(tier, ctx);
    let total = 4 * n * dim;
    let h = chain::chunk_leaf(&op.dst, total, s * per + jc)?;
    let root = b3_fold(shape.n_leaves, out_leaf, &h, &op.dst.leaf_path).ok_or(Fail::Trace)?;
    if !b3_verify(&op.pos_root, n_pos, t, &root, &op.pos_path) {
        return Err(Fail::Trace);
    }
    let dst = chain::finite_f32s(&op.dst.chunk)?;
    let src_leaf = chain::resid_leaf(np, layer - 1, Resid::Out);
    let (mut x, mut key) = (Vec::new(), Vec::new());
    for c in 0..per {
        x.extend(chain::leaf_chunk(&root, &shape, src_leaf, &op.x[c as usize], total, s * per + c)?);
        key.extend(chain::leaf_chunk(&root, &shape, 2 * e.kv as u64 + 1, &op.key[c as usize], total, s * per + c)?);
    }
    let off = (jc * B3_CHUNK as u64 / 4) as usize;
    let (first, len) = (s * dim + off as u64, dst.len());
    let [kn, qn, cn] = &o.norms[..] else { return Err(Fail::Shape) };
    let normed = |v: &[f32], w: &[f32]| chain::rms_norm(v, w, ctx.eps);
    let kw = chain::f32_weights(tier, kn, ple.key_norm, n * dim, s * dim, dim)?;
    let qw = chain::f32_weights(tier, qn, ple.query_norm, n * dim, s * dim, dim)?;
    let cw = chain::f32_weights(tier, cn, ple.conv_norm, n * dim, first, len as u64)?;
    let (want, slack) = gate(&normed(&key, &kw), &normed(&x, &qw));

    // value and gates of each position the convolution reads
    let gates_leaf = chain::sel_leaf(np, nl, nr, ple.gates as u64);
    let mut taps = vec![vec![0f64; cl as usize]; len];
    let mut now = (Vec::new(), 0f64);
    for (i, tap) in (cl - n_taps..cl).zip(&o.taps) {
        let p = t - (cl - 1 - i) * dil;
        let r = b3_fold(shape.n_leaves, gates_leaf, blake3::hash(&tap.gates.bytes).as_bytes(), &tap.gates.leaf_path).ok_or(Fail::Trace)?;
        if !b3_verify(&op.pos_root, n_pos, p, &r, &tap.pos_path) {
            return Err(Fail::Trace);
        }
        let gates = chain::finite_f32s(&tap.gates.bytes)?;
        if tap.gates.bytes.len() as u64 != 4 * n || gates.iter().any(|g| !(0.0..=1.0).contains(g)) {
            return Err(Fail::Mismatch);
        }
        let g = gates[s as usize] as f64;
        let v = chain::whole_leaf(&r, &shape, 2 * ple.value as u64 + 1, &tap.value, 4 * dim)?;
        let xn = chain::rms_scaled(&v, ctx.eps, g);
        for (j, c) in taps.iter_mut().enumerate() {
            c[i as usize] = xn[off + j] * cw[j] as f64;
        }
        now = (v, g);
    }
    let (v, g) = now;
    if (g - want).abs() > slack {
        return Err(Fail::Mismatch);
    }
    let ce = open_entry(tier, &o.conv.0, ple.conv as u64)?;
    let wb = match ce.wtype {
        0 => 4,
        quant::BF16 => 2,
        _ => return Err(Fail::Manifest),
    };
    if ce.role != manifest::ROLE_NORM || ce.k * ce.m != cl * n * dim {
        return Err(Fail::Manifest);
    }
    let raw = open_bytes(tier, &ce, &o.conv.1, first * cl * wb, len as u64 * cl * wb)?;
    let w = quant::dequant_row(ce.wtype, &raw, len * cl as usize).ok_or(Fail::Shape)?;
    for (j, &got) in dst.iter().enumerate() {
        let (xs, vg) = (x[off + j] as f64, v[off + j] as f64 * g);
        let (y, y_tol) = conv_out(&taps[j], &w[j * cl as usize..(j + 1) * cl as usize]);
        let tol = 2e-6 * (xs.abs() + vg.abs() + y.abs()) + y_tol + 1e-30;
        if !(got as f64 - (xs + vg + y)).abs().partial_cmp(&tol).is_some_and(std::cmp::Ordering::is_le) {
            return Err(Fail::Mismatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::{ENGRAM_POINT, engram_rows, verify_engram_point};
    use crate::manifest::{Chain, Entry, HcgLinks, NONE};
    use crate::merkle::{Hash, b3_chunk_cv, b3_path, b3_root, rt_range_proof};
    use crate::opening::{ChunkRange, EntryOpening, LeafBytes, LeafChunk, PleOpening, PleTap};
    use crate::testkit::serialize;
    use crate::{draw, seq};

    const N: usize = 2;
    const D: usize = 512;
    const WIDE: usize = N * D;
    const CL: usize = 4;
    const DIL: usize = 3;
    const NPOS: usize = 14;
    const NP: u64 = 2;
    const NL: u64 = 2;
    const EPS: f64 = 1e-6;
    /// Layer 0, layer 1, key norm, query norm, convolution norm, convolution.
    const FIRST: usize = 2;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        None,
        /// The convolution output is left out.
        NoConv,
        /// The convolution reads consecutive positions.
        Undilated,
        /// The convolution reads the positions after the dilated ones in reverse.
        Reversed,
        /// The value joins without its gate; the committed gates are right.
        Ungated,
        /// Gates of one half committed and used.
        FlatGate,
    }

    fn vals(seed: u64, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|i| a * (blake3::hash(&[seed.to_le_bytes(), (i as u64).to_le_bytes()].concat()).as_bytes()[0] as f32 / 127.5 - 1.0)).collect()
    }

    fn le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    struct Kit {
        weights: Vec<u8>,
        chunks: Vec<Hash>,
        offs: Vec<usize>,
        entries: Vec<Vec<u8>>,
        entry_leaves: Vec<Hash>,
        tier: TierCtx,
        ctx: ChainCtx,
        leaves: Vec<Vec<Vec<u8>>>,
        hashes: Vec<Vec<Hash>>,
        pos_roots: Vec<Hash>,
        pos_root: Hash,
    }

    fn links() -> EngramLinks {
        let mut e = EngramLinks {
            kv: 0,
            gate: NONE,
            n_gram: 3,
            n_head: 2,
            head_dim: 32,
            map_root: [0; 32],
            map_len: 0,
            pad: 9,
            out_leaf: chain::engram_leaf(NP, NL, 0, 1, 0) as u32,
            ple: Some(PleLinks { value: 1, key_norm: 4, query_norm: 5, conv_norm: 6, conv: 7, conv_len: CL as u32, dilation: DIL as u32, gates: 0 }),
            ..crate::engramkit::links(&[0], &[0; 32])
        };
        e.mult = [0; manifest::ENGRAM_MAX_GRAM];
        e.mult[..3].copy_from_slice(&[23703573157769, 20109073645365, 8052911324071]);
        e.primes = [0; manifest::ENGRAM_MAX_COLS];
        e.offsets = [0; manifest::ENGRAM_MAX_COLS];
        e.primes[..4].copy_from_slice(&[11, 13, 17, 19]);
        e.offsets[..4].copy_from_slice(&[0, 11, 24, 41]);
        e
    }

    fn entry(name: &str, role: u8, wtype: u32, k: usize, m: usize, off: usize, n: usize, chain: Chain) -> Vec<u8> {
        let e = Entry {
            name: name.into(),
            wtype,
            k: k as u64,
            m: m as u64,
            n_exp: 1,
            chunk_base: (off / 32) as u64,
            n_bytes: n as u64,
            row_bytes: (n / m.max(1)) as u32,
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

    fn layer(l: u32, engram: Option<EngramLinks>) -> Chain {
        Chain::Layer(LayerLinks {
            layer: l, proj: 0, down: 0, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: None, attn: None, recur: None, hc: None,
            hcg: Some(HcgLinks { n_hc: N as u32, attn_down: 0, attn_up: 0, attn_norm: 0, ffn_down: 0, ffn_up: 0, ffn_norm: 0 }),
            dsa: None, comp: None, engram, looped: None, rel: None, split: None,
        })
    }

    fn build(fault: Fault) -> Kit {
        let norms: Vec<Vec<f32>> = (0..3).map(|i| (0..WIDE).map(|j| 0.7 + 0.05 * ((j * 3 + i * 5) % 13) as f32).collect()).collect();
        // taps exact in half precision
        let conv: Vec<f32> = vals(9, CL * WIDE, 1.0).iter().map(|v| (v * 64.0).round() / 64.0).collect();
        let parts = [le(&norms[0]), le(&norms[1]), le(&norms[2]), conv.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()];
        let (mut weights, mut offs) = (Vec::new(), Vec::new());
        for p in &parts {
            offs.push(weights.len());
            weights.extend_from_slice(p);
        }
        let chunks: Vec<Hash> = weights.chunks_exact(32).map(|c| *blake3::hash(c).as_bytes()).collect();
        let (prod, norm) = (manifest::ROLE_PRODUCT, manifest::ROLE_NORM);
        let entries = vec![
            entry("blk.1.ple_key.weight", prod, quant::Q8_0, 128, WIDE, 0, 0, Chain::None),
            entry("blk.1.ple_value.weight", prod, quant::Q8_0, 128, D, 0, 0, Chain::None),
            entry("blk.0", manifest::ROLE_LAYER, 0, 0, 0, 0, 0, layer(0, None)),
            entry("blk.1", manifest::ROLE_LAYER, 0, 0, 0, 0, 0, layer(1, Some(links()))),
            entry("blk.1.ple_norm_key.weight", norm, 0, WIDE, 1, offs[0], 4 * WIDE, Chain::None),
            entry("blk.1.ple_norm_query.weight", norm, 0, WIDE, 1, offs[1], 4 * WIDE, Chain::None),
            entry("blk.1.ple_norm_conv.weight", norm, 0, WIDE, 1, offs[2], 4 * WIDE, Chain::None),
            entry("blk.1.ple_conv1d.weight", norm, quant::BF16, CL, WIDE, offs[3], 2 * CL * WIDE, Chain::None),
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
            output_role_feed: false, recur_out_f16: false, n_sel: 1, n_comp: 0, n_engram: 1, n_moe_out: 0, n_layers: NL as u32, layer_base: FIRST as u32,
            embd_entry: 0, eps: EPS, embd_scale: 1.0, trim_last: false, n_used: 0, n_attn: 0, n_recur: 0, seq_heads: 0,
        };
        let x: Vec<Vec<f32>> = (0..NPOS as u64).map(|t| vals(100 + t, WIDE, 2.0)).collect();
        // values small enough for the norm epsilon to matter
        let value: Vec<Vec<f32>> = (0..NPOS as u64).map(|t| vals(300 + t, D, 0.004)).collect();
        let mut key: Vec<Vec<f32>> = (0..NPOS as u64).map(|t| vals(200 + t, WIDE, 1.0)).collect();
        for (k, x) in key.iter_mut().zip(&x) {
            k.iter_mut().zip(x).enumerate().for_each(|(i, (k, x))| *k += if i < D { 0.3 } else { -0.2 } * x);
        }
        let gates: Vec<Vec<f32>> = (0..NPOS)
            .map(|t| {
                (0..N)
                    .map(|s| {
                        let r = s * D..(s + 1) * D;
                        let g = gate(&chain::rms_norm(&key[t][r.clone()], &norms[0][r.clone()], EPS), &chain::rms_norm(&x[t][r.clone()], &norms[1][r], EPS)).0;
                        if fault == Fault::FlatGate { 0.5 } else { g as f32 }
                    })
                    .collect()
            })
            .collect();
        let leaves: Vec<Vec<Vec<u8>>> = (0..NPOS)
            .map(|t| {
                let out: Vec<f32> = (0..WIDE)
                    .map(|i| {
                        let (s, j) = (i / D, i % D);
                        let taps: Vec<f64> = (0..CL)
                            .map(|k| {
                                let back = match fault {
                                    Fault::Undilated => CL - 1 - k,
                                    Fault::Reversed => k * DIL,
                                    _ => (CL - 1 - k) * DIL,
                                };
                                let Some(p) = t.checked_sub(back) else { return 0.0 };
                                let g = gates[p][s] as f64;
                                let rms = (value[p].iter().map(|&v| (v as f64 * g).powi(2)).sum::<f64>() / D as f64 + EPS).sqrt();
                                value[p][j] as f64 * g / rms * norms[2][i] as f64
                            })
                            .collect();
                        let y = if fault == Fault::NoConv { 0.0 } else { conv_out(&taps, &conv[i * CL..(i + 1) * CL]).0 };
                        let g = if fault == Fault::Ungated { 1.0 } else { gates[t][s] as f64 };
                        (x[t][i] as f64 + value[t][j] as f64 * g + y) as f32
                    })
                    .collect();
                let mut l = vec![Vec::new(); chain::n_pos_leaves(NP, NL, 0) as usize + 2];
                l[1] = le(&key[t]);
                l[3] = le(&value[t]);
                l[chain::resid_leaf(NP, 0, Resid::Out) as usize] = le(&x[t]);
                l[chain::sel_leaf(NP, NL, 0, 0) as usize] = le(&gates[t]);
                l[links().out_leaf as usize] = le(&out);
                *l.last_mut().unwrap() = chain::meta(t as u32, NPOS as u32, 7).to_vec();
                l
            })
            .collect();
        let hashes: Vec<Vec<Hash>> = leaves.iter().map(|l| l.iter().map(|b| *blake3::hash(b).as_bytes()).collect()).collect();
        let pos_roots: Vec<Hash> = hashes.iter().map(|h| b3_root(h)).collect();
        let pos_root = b3_root(&pos_roots);
        Kit { weights, chunks, offs, entries, entry_leaves, tier, ctx, leaves, hashes, pos_roots, pos_root }
    }

    impl Kit {
        fn eo(&self, i: usize) -> EntryOpening {
            EntryOpening { index: i as u32, bytes: self.entries[i].clone(), path: rt_range_proof(&self.entry_leaves, i as u64, 1).1 }
        }

        /// Bytes `[off, off + n)` of the weights of entry `i`.
        fn range(&self, i: usize, off: usize, n: usize) -> (EntryOpening, ChunkRange) {
            let c = (self.offs[i - 4] + off) / 32;
            (self.eo(i), ChunkRange { first_chunk: c as u64, chunks: self.weights[c * 32..c * 32 + n].to_vec(), proof: rt_range_proof(&self.chunks, c as u64, n as u64 / 32).1 })
        }

        fn leaf(&self, t: usize, i: usize) -> LeafBytes {
            LeafBytes { bytes: self.leaves[t][i].clone(), leaf_path: b3_path(&self.hashes[t], i) }
        }

        fn chunk(&self, t: usize, i: usize, c: usize) -> LeafChunk {
            let b = &self.leaves[t][i];
            let cvs: Vec<Hash> = b.chunks(B3_CHUNK).enumerate().map(|(k, b)| b3_chunk_cv(b, k as u64)).collect();
            LeafChunk { total_len: b.len() as u32, index: c as u32, chunk: b.chunks(B3_CHUNK).nth(c).unwrap().to_vec(), chunk_path: b3_path(&cvs, c), leaf_path: b3_path(&self.hashes[t], i) }
        }

        fn open(&self, seed: &Hash) -> EngramOpening {
            let d = draw::point(seed, ENGRAM_POINT);
            let t = (d[0] % NPOS as u64) as usize;
            let per = 4 * D / B3_CHUNK;
            let (s, jc) = ((d[2] % N as u64) as usize, (d[2] / N as u64) as usize % per);
            let first = s * D + jc * B3_CHUNK / 4;
            let len = B3_CHUNK / 4;
            let src = chain::resid_leaf(NP, 0, Resid::Out) as usize;
            let taps = (0..CL)
                .rev()
                .filter_map(|k| t.checked_sub(k * DIL))
                .map(|p| PleTap { value: self.leaf(p, 3), gates: self.leaf(p, chain::sel_leaf(NP, NL, 0, 0) as usize), pos_path: b3_path(&self.pos_roots, p) })
                .collect();
            EngramOpening {
                response_txid: [1; 32],
                pos_root: self.pos_root,
                seq_root: [5; 32],
                layer: self.eo(3),
                kv: self.eo(0),
                pos_path: b3_path(&self.pos_roots, t),
                dst: self.chunk(t, links().out_leaf as usize, s * per + jc),
                x: (0..per).map(|c| self.chunk(t, src, s * per + c)).collect(),
                key: (0..per).map(|c| self.chunk(t, 1, s * per + c)).collect(),
                ple: Some(Box::new(PleOpening {
                    norms: vec![self.range(4, 4 * s * D, 4 * D), self.range(5, 4 * s * D, 4 * D), self.range(6, 4 * first, 4 * len)],
                    conv: self.range(7, 2 * CL * first, 2 * CL * len),
                    taps,
                })),
                ..Default::default()
            }
        }

        fn verify(&self, seed: &Hash, op: &EngramOpening) -> Result<(), Fail> {
            let resp = ResponseCtx { trace_root: seq::trace_root(&self.pos_root, &[5; 32]), n_prompt: NPOS as u32, n_pos: NPOS as u32 };
            verify_engram_point(&self.tier, &self.ctx, &resp, seed, op)
        }
    }

    fn seeds() -> impl Iterator<Item = Hash> {
        (0..64u32).map(|s| *blake3::hash(&s.to_le_bytes()).as_bytes())
    }

    #[test]
    fn an_honest_lookup_passes_and_round_trips() {
        let a = build(Fault::None);
        let mut taps = std::collections::BTreeSet::new();
        for s in seeds() {
            let op = a.open(&s);
            taps.insert(op.ple.as_ref().unwrap().taps.len());
            assert_eq!(EngramOpening::decode(&op.encode()), Some(op.clone()));
            a.verify(&s, &op).unwrap_or_else(|e| panic!("{e:?}"));
        }
        assert_eq!(taps.into_iter().collect::<Vec<_>>(), [1, 2, 3, 4]);
    }

    #[test]
    fn every_fault_is_refused() {
        for fault in [Fault::NoConv, Fault::Undilated, Fault::Reversed, Fault::Ungated, Fault::FlatGate] {
            let a = build(fault);
            let fails: Vec<Fail> = seeds().filter_map(|s| a.verify(&s, &a.open(&s)).err()).collect();
            assert!(!fails.is_empty() && fails.iter().all(|&f| f == Fail::Mismatch), "{fault:?}: {}", fails.len());
        }
    }

    #[test]
    fn forged_openings_are_refused() {
        let a = build(Fault::None);
        let s = seeds().find(|s| a.open(s).ple.unwrap().taps.len() == CL).unwrap();
        let edit = |f: &dyn Fn(&mut PleOpening)| {
            let mut op = a.open(&s);
            f(op.ple.as_mut().unwrap());
            a.verify(&s, &op)
        };
        assert_eq!(edit(&|p| drop(p.taps.remove(0))), Err(Fail::Shape));
        assert_eq!(edit(&|p| p.taps.swap(0, 1)), Err(Fail::Trace));
        assert_eq!(edit(&|p| p.taps[0].gates.bytes[0] ^= 1), Err(Fail::Trace));
        assert_eq!(edit(&|p| p.taps[1].value.bytes[0] ^= 1), Err(Fail::Trace));
        assert!(edit(&|p| p.norms.swap(0, 1)).is_err());
        let mut op = a.open(&s);
        op.ple = None;
        assert_eq!(a.verify(&s, &op), Err(Fail::Shape));
    }

    #[test]
    fn the_descriptor_round_trips() {
        let a = build(Fault::None);
        match Entry::parse(&a.entries[3]).unwrap().0.chain {
            Chain::Layer(l) => assert_eq!(l.engram, Some(links())),
            c => panic!("{c:?}"),
        }
    }

    #[test]
    fn both_products_read_the_rows_of_the_token_history() {
        use crate::engramkit::{build_link_with, ids_at};
        for value in [false, true] {
            let (kit, alone) = (build_link_with(false, Some(value)), build_link_with(true, Some(value)));
            let mut caught = 0;
            for s in seeds() {
                let (t, r) = kit.check(&s, false);
                r.unwrap_or_else(|e| panic!("value {value} t {t}: {e:?}"));
                let (t, r) = kit.check(&s, true);
                assert!(t == 0 || r == Err(Fail::Trace), "t {t}: {r:?}");
                let (t, r) = alone.check(&s, false);
                let rows = |unigram| ids_at(&kit.e, &kit.map, &kit.tokens, t, unigram);
                let (full, single) = (rows(false), rows(true));
                // nothing before position 0, nor before position 2 past the end of sequence
                assert_eq!(full == single, matches!(t, 0 | 2));
                if full.iter().zip(&single).all(|(a, b)| a != b) {
                    assert_eq!(r, Err(Fail::Mismatch), "value {value} t {t}");
                    caught += 1;
                } else if full == single {
                    assert_eq!(r, Ok(()), "value {value} t {t}");
                }
            }
            assert!(caught > 0);
        }
    }

    /// Reference n-gram ids: `toks[0]` is the token, `None` a position before the sequence.
    fn reference(e: &EngramLinks, toks: [Option<u32>; 3]) -> Vec<u32> {
        let eos = e.pad as i64;
        let mut ctx = [toks[0].unwrap() as i64, 0, 0];
        let mut cut = false;
        for s in 1..3 {
            let t = if cut { -1 } else { toks[s].map_or(-1, |t| t as i64) };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }
        let mut out = vec![0u32; 4];
        for n in 2..=3usize {
            let mut mixed = (ctx[0] as u64).wrapping_mul(e.mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(e.mult[j]);
            }
            for g in 0..2 {
                let h = (n - 2) * 2 + g;
                out[h] = (mixed % e.primes[h] as u64) as u32 + e.offsets[h];
            }
        }
        out
    }

    #[test]
    fn rows_follow_the_hash_and_the_end_of_sequence() {
        let e = links();
        let eos = e.pad;
        for toks in [[Some(5), Some(3), Some(7)], [Some(5), Some(eos), Some(7)], [Some(eos), Some(3), Some(7)], [Some(5), Some(3), Some(eos)], [Some(5), Some(3), None], [Some(5), None, None]] {
            let known: Vec<u32> = toks.iter().map_while(|t| *t).collect();
            let mut ids = token_ids(&known, eos);
            ids.resize(3, None);
            assert_eq!(engram_rows(&e, &ids).unwrap(), reference(&e, toks), "{toks:?}");
        }
    }
}
