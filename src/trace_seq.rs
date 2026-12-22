//! Attention and recurrent openings of a response that commits sequence leaves.

use crate::llama_engine::SeqCapture;
use crate::pom::WeightIndex;
use crate::trace::{bytes_range, leaf_bytes, leaf_chunk, Captures, SeqTrace, TierManifest, TraceRecord};
use keryx_verifiable_inference::attn_blocks::{partial_len, partial_opening, BlockTree, PrunedTree};
use keryx_verifiable_inference::chain::{self, ATTN_POINT};
use keryx_verifiable_inference::draw;
use keryx_verifiable_inference::manifest::{self, AttnLinks, Chain, DsaLinks, LayerLinks, RecurLinks};
use keryx_verifiable_inference::merkle::{b3_chunk_cv, b3_path, b3_range_proof, b3_root, Hash, B3_CHUNK};
use keryx_verifiable_inference::opening::{AttnOpening, LeafChunk, RecurOpening, RecurTap, SelOpening};
use keryx_verifiable_inference::quant::{dequant_row, Q8_0};
use keryx_verifiable_inference::recur::{RECUR_POINT, RECUR_ROWS};
use keryx_verifiable_inference::seq::{self, SeqSpan};
use keryx_verifiable_inference::verify::ResponseCtx;

const C: u64 = B3_CHUNK as u64;

/// A sequence leaf span to capture: the leaf and the whole chunks covering `[lo, hi)` of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanPlan {
    pub leaf: u32,
    pub total: u64,
    pub lo: u64,
    pub hi: u64,
}

impl SpanPlan {
    pub(crate) fn new(leaf: u64, total: u64, lo: u64, hi: u64) -> Option<Self> {
        (lo < hi && hi <= total).then(|| Self { leaf: leaf as u32, total, lo: lo / C * C, hi: total.min(hi.div_ceil(C) * C) })
    }

    /// The `(leaf, lo, hi)` the engine captures.
    pub fn capture(&self) -> (u32, u64, u64) {
        (self.leaf, self.lo, self.hi)
    }

    fn n_chunks(&self) -> u64 {
        self.total.div_ceil(C).max(1)
    }
}

/// Largest single capture the engine accepts.
const MAX_CAPTURE: u64 = 1 << 27;

/// The `(leaf, lo, hi)` captures covering `plans`, one per contiguous leaf range, and the capture
/// each plan reads from.
pub fn merge_spans(plans: &[SpanPlan]) -> (Vec<(u32, u64, u64)>, Vec<usize>) {
    let mut order: Vec<usize> = (0..plans.len()).collect();
    order.sort_by_key(|&i| (plans[i].leaf, plans[i].lo));
    let (mut groups, mut at) = (Vec::<(u32, u64, u64)>::new(), vec![0usize; plans.len()]);
    for i in order {
        let p = &plans[i];
        match groups.last_mut() {
            Some(g) if g.0 == p.leaf && g.2.max(p.hi) - g.1 <= MAX_CAPTURE => g.2 = g.2.max(p.hi),
            _ => groups.push(p.capture()),
        }
        at[i] = groups.len() - 1;
    }
    (groups, at)
}

/// The capture of each plan, cut from the merged captures of `merge_spans`.
pub fn split_captures(plans: &[SpanPlan], groups: &[(u32, u64, u64)], at: &[usize], caps: Vec<SeqCapture>) -> Option<Vec<SeqCapture>> {
    if caps.len() != groups.len() || at.len() != plans.len() {
        return None;
    }
    plans
        .iter()
        .zip(at)
        .map(|(p, &g)| {
            let (c, lo) = (caps.get(g)?, groups.get(g)?.1);
            let bytes = c.bytes.get(p.lo.checked_sub(lo)? as usize..p.hi.checked_sub(lo)? as usize)?.to_vec();
            Some(SeqCapture { bytes, cvs: c.cvs.clone() })
        })
        .collect()
}

/// Largest chunk count among `plans`, the capacity each capture's chaining values need.
pub fn max_chunks(plans: &[SpanPlan]) -> u32 {
    plans.iter().map(|p| p.n_chunks()).max().unwrap_or(1) as u32
}

/// The span of `plan` from its capture, checked against the committed sequence leaf.
pub(crate) fn span(plan: &SpanPlan, cap: &SeqCapture, seq: &SeqTrace) -> Result<SeqSpan, String> {
    let leaf_hash = *seq.leaves.get(plan.leaf as usize).ok_or("no such sequence leaf")?;
    if cap.bytes.len() as u64 != plan.hi - plan.lo {
        return Err(format!("leaf {}: {} bytes captured for {}..{}", plan.leaf, cap.bytes.len(), plan.lo, plan.hi));
    }
    let n = plan.n_chunks();
    let (first, count) = (plan.lo / C, (plan.hi - plan.lo).div_ceil(C));
    let chunk_proof = if n == 1 {
        if *blake3::hash(&cap.bytes).as_bytes() != leaf_hash {
            return Err(format!("leaf {}: the replayed single chunk does not hash to the committed leaf", plan.leaf));
        }
        Vec::new()
    } else {
        if cap.cvs.len() as u64 != n {
            return Err(format!("leaf {}: {} chunk values captured for {} chunks", plan.leaf, cap.cvs.len(), n));
        }
        if b3_root(&cap.cvs) != leaf_hash {
            return Err(format!("leaf {}: the replayed chunks do not hash to the committed leaf", plan.leaf));
        }
        if let Some(i) = cap.bytes.chunks(B3_CHUNK).enumerate().position(|(i, c)| b3_chunk_cv(c, first + i as u64) != cap.cvs[(first + i as u64) as usize]) {
            return Err(format!("leaf {}: captured chunk {} does not match its chaining value", plan.leaf, first + i as u64));
        }
        b3_range_proof(&cap.cvs, first, count)
    };
    Ok(SeqSpan { first_chunk: first as u32, bytes: cap.bytes.clone(), chunk_proof, leaf_path: b3_path(&seq.leaves, plan.leaf as usize) })
}

/// Chunks of the f32 leaf `leaf` at position `t` covering its values `[lo, lo + n)`.
pub(crate) fn value_chunks(rec: &TraceRecord, t: u64, leaf: u32, bytes: &[u8], lo: u64, n: u64) -> Option<Vec<LeafChunk>> {
    let (c0, c1) = (4 * lo / C, (4 * (lo + n) - 1) / C);
    (c0..=c1).map(|c| leaf_chunk(rec, t, leaf, bytes, c)).collect()
}

fn layer_links(m: &TierManifest, layer: u64) -> Option<LayerLinks> {
    match m.entry(m.chain?.layer_base as u64 + layer).chain {
        Chain::Layer(ll) => Some(ll),
        _ => None,
    }
}

pub(crate) fn find_layer<T>(m: &TierManifest, pick: impl Fn(&LayerLinks) -> Option<T>) -> Option<(u64, LayerLinks, T)> {
    let ctx = m.chain?;
    (0..ctx.n_layers as u64).find_map(|l| {
        let ll = layer_links(m, l)?;
        pick(&ll).map(|x| (l, ll, x))
    })
}

/// Dequantized cache rows, one per position.
pub type Rows = Vec<Vec<f32>>;

/// What the attention point of a seed opens.
#[derive(Clone, Debug)]
pub struct AttnDraw {
    pub layer: u64,
    pub slot: u64,
    pub t: u64,
    /// Key/value head, or the query head of a latent-cache layer.
    pub head: u64,
    /// Query head whose partials the phases open.
    pub qh: u64,
    pub start: u64,
    pub tree: BlockTree,
    /// Values per partial.
    pub dv: usize,
    anchor_draw: u64,
    pub links: AttnLinks,
    pub proj: u32,
    /// Sparse attention of the layer, its selection leaf, and the attended positions once the
    /// selection is known.
    pub dsa: Option<(DsaLinks, u32)>,
    pub keep: Option<Vec<bool>>,
    /// Relative-position attention of the layer.
    pub rel: Option<keryx_verifiable_inference::manifest::RelLinks>,
}

/// The attention point of `seed`, drawn as the node draws it.
pub fn draw_attn(m: &TierManifest, rec: &TraceRecord, seed: &Hash) -> Option<AttnDraw> {
    let ctx = m.chain?;
    if ctx.n_attn == 0 {
        return None;
    }
    let d = draw::point(seed, ATTN_POINT);
    let slot = d[1] % ctx.n_attn as u64;
    let (layer, ll, a) = find_layer(m, |ll| ll.attn.filter(|a| a.slot as u64 == slot))?;
    let t = chain::resid_position(&ctx, &rec.response_ctx(), layer, d[0]).ok()?;
    let mla = a.mla_rank > 0;
    let (head, qh) = if mla {
        (d[2] % a.n_head as u64, d[2] % a.n_head as u64)
    } else {
        let (nkv, g) = (a.n_head_kv as u64, (a.n_head / a.n_head_kv) as u64);
        let kv = d[2] % nkv;
        (kv, kv * g + d[2] / nkv % g)
    };
    let start = if !mla && a.swa_window > 0 { (t + 1).saturating_sub(a.swa_window as u64) } else { 0 };
    let row = a.head_dim as usize / 32 * 34;
    let (row, dv) = if mla { (row, a.mla_rank as usize) } else { (2 * row, a.head_dim as usize) };
    let (c, b) = keryx_verifiable_inference::attn_blocks::layer_block_params_out(row, partial_len(dv), ll.rel.is_some(), a.n_head as usize * dv)?;
    let tree = BlockTree::new(start, t + 1, c, b)?;
    let proj = if mla && a.out != manifest::NONE { a.out } else { ll.proj };
    let dsa = ll.dsa.map(|x| (x, chain::sel_leaf(m.n_products as u64, ctx.n_layers as u64, chain::n_router(&ctx), x.sel as u64) as u32));
    Some(AttnDraw { layer, slot, t, head, qh, start, tree, dv, anchor_draw: d[3], links: a, proj, dsa, keep: None, rel: ll.rel })
}

/// The attention point of `seed` with the selection its layer attends, read from `sel` (the
/// selection leaf at the drawn position) on a sparse attention layer.
pub fn draw_attn_sel(m: &TierManifest, rec: &TraceRecord, seed: &Hash, sel: Option<&[u8]>) -> Option<AttnDraw> {
    let mut d = draw_attn(m, rec, seed)?;
    if let Some((dsa, _)) = d.dsa {
        d.keep = Some(chain::dsa_attended(&dsa, d.t, sel?)?);
    }
    Some(d)
}

/// The selection leaf an attention opening body carries.
pub fn body_sel(body: &[u8]) -> Option<Vec<u8>> {
    let op = keryx_verifiable_inference::opening::inner_body(body).as_deref().and_then(AttnOpening::decode)?;
    op.sel.map(|s| s.bytes)
}

impl AttnDraw {
    /// Positions of the node of `path`, over the children kept on a sparse attention layer.
    pub fn node(&self, path: &[u64]) -> Option<(u64, u64)> {
        match &self.keep {
            Some(k) => PrunedTree { tree: self.tree, keep: k }.node(path),
            None if self.dsa.is_none() => self.tree.node(path),
            None => None,
        }
    }

    /// Children of the node of `path`, as [`AttnDraw::node`].
    pub fn children(&self, path: &[u64]) -> Option<Vec<(u64, u64)>> {
        match &self.keep {
            Some(k) => PrunedTree { tree: self.tree, keep: k }.children(path),
            None if self.dsa.is_none() => self.tree.children(path),
            None => None,
        }
    }

    /// Whether the phase of `path` opens a leaf.
    pub fn leaf(&self, path: &[u64]) -> bool {
        path.len() as u32 == self.tree.depth()
    }

    /// Anchor position of the leaf of `path`.
    pub fn anchor(&self, path: &[u64]) -> Option<u64> {
        let (p0, p1) = self.node(path)?;
        Some(p0 + self.anchor_draw % (p1 - p0))
    }

    /// The `(position, leaf)` captures the phase of `path` needs: the query, the output at the
    /// first phase, the anchor at the last.
    pub fn captures(&self, path: &[u64]) -> Option<Vec<(u32, u32)>> {
        let a = &self.links;
        let t = self.t as u32;
        let mut out = vec![(t, 2 * a.q + 1)];
        if path.is_empty() {
            out.push((t, 2 * self.proj));
        }
        if a.mla_rank > 0 {
            out.push((t, 2 * a.absorb + 1));
        }
        if let Some((_, leaf)) = self.dsa {
            out.push((t, leaf));
        }
        if let Some(r) = &self.rel {
            out.extend([(t, 2 * r.rel + 1), (t, 2 * r.sink + 1)]);
            if path.is_empty() {
                out.push((t, 2 * r.gate + 1));
            }
            if self.leaf(path) {
                let ps = self.anchor(path)?;
                for q in ps.saturating_sub(manifest::CONV_LEN as u64 - 1)..ps {
                    out.extend([(q as u32, 2 * a.k + 1), (q as u32, 2 * a.v + 1)]);
                }
                for dy in [r.k_dyn, r.v_dyn] {
                    if dy != manifest::NONE {
                        out.push((ps as u32, 2 * dy + 1));
                    }
                }
            }
        }
        if self.leaf(path) {
            let ps = self.anchor(path)? as u32;
            out.push((ps, 2 * a.k + 1));
            if a.mla_rank == 0 && a.v != a.k {
                out.push((ps, 2 * a.v + 1));
            }
        }
        Some(out)
    }

    /// The captures of every leaf phase, none past `max`.
    pub fn leaf_captures(&self, max: usize) -> Option<Vec<(u32, u32)>> {
        if self.dsa.is_some() && self.keep.is_none() {
            return None;
        }
        let depth = self.tree.depth() as usize;
        let mut out = Vec::new();
        let mut stack: Vec<Vec<u64>> = vec![Vec::new()];
        while let Some(path) = stack.pop() {
            if path.len() == depth {
                out.extend(self.captures(&path)?);
                if out.len() > max {
                    return None;
                }
                continue;
            }
            let n = self.children(&path)?.len() as u64;
            for i in 0..n {
                let mut child = path.clone();
                child.push(i);
                stack.push(child);
            }
        }
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    /// The cache spans of the positions of the node of `path`: keys, then values (none for a
    /// latent cache).
    pub fn spans(&self, m: &TierManifest, n_pos: u64, path: &[u64]) -> Option<Vec<SpanPlan>> {
        let layout = chain::seq_layout(&m.chain?);
        let a = &self.links;
        let bb = (a.head_dim / 32 * 34) as u64;
        let kv = if a.mla_rank > 0 { 0 } else { self.head };
        let (p0, p1) = self.node(path)?;
        let (lo, hi, total) = (p0 * bb, p1 * bb, n_pos * bb);
        let mut out = vec![SpanPlan::new(layout.kcache(self.slot, kv)?, total, lo, hi)?];
        if a.mla_rank == 0 {
            out.push(SpanPlan::new(layout.vcache(self.slot, kv)?, total, lo, hi)?);
        }
        if path.is_empty() {
            let (g, qi) = if a.mla_rank > 0 { (a.n_head as u64, self.qh) } else { let g = (a.n_head / a.n_head_kv) as u64; (g, self.qh - kv * g) };
            let at = (self.t * g + qi) * 4;
            out.push(SpanPlan::new(layout.lse(self.slot, kv)?, n_pos * g * 4, at, at + 4)?);
        }
        Some(out)
    }

    /// Spans covering the first phase whatever a sparse layer keeps: every cache row up to the
    /// drawn position, and the head's mass.
    pub fn cover(&self, m: &TierManifest, n_pos: u64) -> Option<Vec<SpanPlan>> {
        let layout = chain::seq_layout(&m.chain?);
        let a = &self.links;
        let bb = (a.head_dim / 32 * 34) as u64;
        let kv = if a.mla_rank > 0 { 0 } else { self.head };
        let (hi, total) = ((self.t + 1) * bb, n_pos * bb);
        let mut out = vec![SpanPlan::new(layout.kcache(self.slot, kv)?, total, 0, hi)?];
        if a.mla_rank == 0 {
            out.push(SpanPlan::new(layout.vcache(self.slot, kv)?, total, 0, hi)?);
        }
        let (g, qi) = if a.mla_rank > 0 { (a.n_head as u64, self.qh) } else { let g = (a.n_head / a.n_head_kv) as u64; (g, self.qh - kv * g) };
        let at = (self.t * g + qi) * 4;
        out.push(SpanPlan::new(layout.lse(self.slot, kv)?, n_pos * g * 4, at, at + 4)?);
        Some(out)
    }

    /// Dequantized keys and values of the node of `path`, from the cache spans of `op`.
    pub fn rows(&self, op: &AttnOpening, path: &[u64]) -> Option<(Rows, Rows)> {
        let hd = self.links.head_dim as usize;
        let bb = hd / 32 * 34;
        let (p0, p1) = self.node(path)?;
        let rows = |s: &SeqSpan| -> Option<Rows> {
            let off = (p0 as usize * bb).checked_sub(s.first_chunk as usize * B3_CHUNK)?;
            let b = s.bytes.get(off..off + (p1 - p0) as usize * bb)?;
            b.chunks_exact(bb).map(|r| dequant_row(Q8_0, r, hd)).collect()
        };
        let keys = rows(&op.kcache)?;
        let values = if self.links.mla_rank > 0 { keys.iter().map(|k| k[..self.dv].to_vec()).collect() } else { rows(&op.vcache)? };
        Some((keys, values))
    }

    /// `op` reduced to the fields the phase of `path` carries, with `partials` before the last.
    pub fn phase_fields(&self, op: &AttnOpening, path: &[u64], partials: Vec<u8>) -> AttnOpening {
        if self.leaf(path) {
            return op.clone();
        }
        let base = AttnOpening {
            response_txid: op.response_txid,
            pos_root: op.pos_root,
            seq_root: op.seq_root,
            layer: op.layer.clone(),
            path: op.path.clone(),
            parent: op.parent.clone(),
            parent_path: op.parent_path.clone(),
            partials,
            sel: op.sel.clone(),
            ..Default::default()
        };
        if path.is_empty() {
            // the root of a relative layer checks its gate, not the clips and bias it was built from
            let rel = op.rel.as_ref().map(|r| Box::new(keryx_verifiable_inference::opening::RelOpening { q_clip: Default::default(), rel_clip: Default::default(), bias: Default::default(), ..(**r).clone() }));
            AttnOpening { q_entry: op.q_entry.clone(), o_entry: op.o_entry.clone(), pos_path: op.pos_path.clone(), q: op.q.clone(), out: op.out.clone(), lse: op.lse.clone(), rel, ..base }
        } else {
            base
        }
    }
}

/// Draw weights of the children whose partials the attention phase `body` committed, as the node
/// computes them.
pub fn attn_child_weights(tier: u8, rec: &TraceRecord, seed: &Hash, body: &[u8]) -> Option<Vec<u16>> {
    use keryx_verifiable_inference::attn_blocks::{child_weights, decode_partials};
    use keryx_verifiable_inference::opening::inner_body;
    let m = TierManifest::for_attn(tier)?;
    if let Some(d) = crate::trace_dsv41::draw_comp_attn(&m, rec, seed) {
        let op = inner_body(body).as_deref().and_then(keryx_verifiable_inference::opening::CompAttnOpening::decode)?;
        return child_weights(&decode_partials(&op.partials, d.a.head_dim as usize)?);
    }
    let dv = draw_attn(&m, rec, seed)?.dv;
    let op = inner_body(body).as_deref().and_then(AttnOpening::decode)?;
    child_weights(&decode_partials(&op.partials, dv)?)
}

/// Children of the node of `path` of the attention point of `seed`; `body` is the last phase
/// opened, which carries the selection of a sparse attention layer.
pub fn attn_children(tier: u8, rec: &TraceRecord, seed: &Hash, path: &[u64], body: Option<&[u8]>) -> Option<u64> {
    let m = TierManifest::for_attn(tier)?;
    if let Some(mut d) = crate::trace_dsv41::draw_comp_attn(&m, rec, seed) {
        if d.sel_leaf.is_some() {
            let op = keryx_verifiable_inference::opening::inner_body(body?).as_deref().and_then(keryx_verifiable_inference::opening::CompAttnOpening::decode)?;
            d = d.with_sel(&op.sel?.bytes)?;
        }
        return Some(d.tree()?.children(path)?.len() as u64);
    }
    let sel = body.and_then(body_sel);
    Some(draw_attn_sel(&m, rec, seed, sel.as_deref())?.children(path)?.len() as u64)
}

/// Every field the phase of `path` of `d` may need: the query fields at every phase, the output
/// at the first, the anchor at the last, the cache spans of the node, and the parent from `prev`,
/// the partials of the previous phase. Partials are left to the caller.
#[allow(clippy::too_many_arguments)]
pub fn attn_opening(
    m: &TierManifest,
    rec: &TraceRecord,
    seq: &SeqTrace,
    index: &WeightIndex,
    d: &AttnDraw,
    caps: &Captures,
    spans: &[SeqCapture],
    response_txid: Hash,
    path: &[u64],
    prev: Option<&[u8]>,
) -> Result<AttnOpening, String> {
    let a = &d.links;
    let t = d.t;
    let cap = |pos: u64, leaf: u32| caps.get(&(pos as u32, leaf));
    let (hd, mla, leaf) = (a.head_dim as u64, a.mla_rank > 0, d.leaf(path));
    let ps = if leaf { Some(d.anchor(path).ok_or("no anchor")?) } else { None };
    let q_leaf = 2 * a.q + 1;
    let q_bytes = cap(t, q_leaf).ok_or("no query capture")?;
    let qe = m.entry(a.q as u64);
    let (q, absorb, anchor_k, anchor_v, norms) = if mla {
        let (nh, r) = (a.n_head as u64, a.mla_rank as u64);
        let qh_w = qe.m / nh;
        let rope = hd - r;
        let nope = qh_w - rope;
        // a query without rotary part still opens one chunk of its leaf, for its position root
        let q = value_chunks(rec, t, q_leaf, q_bytes, d.head * qh_w + nope.min(qh_w - 1), rope.max(1)).ok_or("query chunks")?;
        let absorb = value_chunks(rec, t, 2 * a.absorb + 1, cap(t, 2 * a.absorb + 1).ok_or("no latent query capture")?, d.head * r, r).ok_or("latent query chunks")?;
        let ak = match ps {
            Some(ps) => value_chunks(rec, ps, 2 * a.k + 1, cap(ps, 2 * a.k + 1).ok_or("no anchor capture")?, 0, hd).ok_or("anchor chunks")?,
            None => Vec::new(),
        };
        let norm = bytes_range(m, index, a.k_norm as u64, 0, 4 * r).ok_or("latent norm weights")?;
        (q, absorb, ak, Vec::new(), vec![norm])
    } else {
        let qw = 1 + a.gated as u64;
        let q = value_chunks(rec, t, q_leaf, q_bytes, d.qh * hd * qw, hd * qw).ok_or("query chunks")?;
        let (ak, av) = match ps {
            Some(ps) => {
                let ak = value_chunks(rec, ps, 2 * a.k + 1, cap(ps, 2 * a.k + 1).ok_or("no key anchor capture")?, d.head * hd, hd).ok_or("key anchor chunks")?;
                let av = if a.v == a.k {
                    Vec::new()
                } else {
                    value_chunks(rec, ps, 2 * a.v + 1, cap(ps, 2 * a.v + 1).ok_or("no value anchor capture")?, d.head * hd, hd).ok_or("value anchor chunks")?
                };
                (ak, av)
            }
            None => (Vec::new(), Vec::new()),
        };
        let declared = [(a.q_norm, hd), (a.k_norm, hd), (a.rope_freqs, (a.n_rot / 2) as u64)];
        let norms = declared
            .into_iter()
            .filter(|&(i, _)| i != manifest::NONE)
            .map(|(i, k)| bytes_range(m, index, i as u64, 0, 4 * k))
            .collect::<Option<Vec<_>>>()
            .ok_or("norm weights")?;
        (q, Vec::new(), ak, av, norms)
    };
    let plans = d.spans(m, rec.n_pos as u64, path).ok_or("no cache spans")?;
    if spans.len() != plans.len() {
        return Err(format!("{} spans captured for {}", spans.len(), plans.len()));
    }
    let kcache = span(&plans[0], &spans[0], seq)?;
    let vcache = if mla { SeqSpan::default() } else { span(&plans[1], &spans[1], seq)? };
    let lse = if path.is_empty() { span(plans.last().ok_or("no mass span")?, spans.last().ok_or("no mass capture")?, seq)? } else { SeqSpan::default() };
    let (parent, parent_path) = match (path.last(), prev) {
        (Some(&i), Some(b)) => partial_opening(b, d.dv, i as usize).ok_or("no parent partial")?,
        (None, None) => Default::default(),
        _ => return Err("the parent partials do not match the path".into()),
    };
    let base = m.chain.ok_or("no chain context")?.layer_base as u64;
    Ok(AttnOpening {
        response_txid,
        pos_root: rec.trace_root,
        seq_root: seq.root,
        layer: m.entry_opening(base + d.layer),
        q_entry: m.entry_opening(a.q as u64),
        o_entry: if path.is_empty() { m.entry_opening(d.proj as u64) } else { Default::default() },
        norms,
        pos_path: rec.pos_path(t),
        q,
        out: if path.is_empty() { leaf_bytes(rec, t, 2 * d.proj, cap(t, 2 * d.proj).ok_or("no output capture")?) } else { Default::default() },
        kcache,
        vcache,
        anchor_pos_path: ps.map(|ps| rec.pos_path(ps)).unwrap_or_default(),
        anchor_k,
        anchor_v,
        absorb,
        path: path.to_vec(),
        parent,
        parent_path,
        partials: Vec::new(),
        lse,
        sel: match d.dsa {
            Some((_, leaf)) => {
                let lb = leaf_bytes(rec, t, leaf, cap(t, leaf).ok_or("no selection capture")?);
                Some(SelOpening { bytes: lb.bytes, leaf_path: lb.leaf_path, pos_path: rec.pos_path(t) })
            }
            None => None,
        },
        rel: match d.rel {
            Some(r) => Some(Box::new(rel_opening(m, rec, index, d, caps, &r, path, ps)?)),
            None => None,
        },
    })
}

/// The relative-attention fields of the phase of `path` (see `RelOpening`).
#[allow(clippy::too_many_arguments)]
fn rel_opening(
    m: &TierManifest,
    rec: &TraceRecord,
    index: &WeightIndex,
    d: &AttnDraw,
    caps: &Captures,
    r: &keryx_verifiable_inference::manifest::RelLinks,
    path: &[u64],
    ps: Option<u64>,
) -> Result<keryx_verifiable_inference::opening::RelOpening, String> {
    use keryx_verifiable_inference::opening::RelOpening;
    let a = &d.links;
    let (t, hd, nr, cl) = (d.t, a.head_dim as u64, r.n_rel as u64, manifest::CONV_LEN as u64);
    let cap = |pos: u64, leaf: u32| caps.get(&(pos as u32, leaf)).ok_or(format!("no capture of leaf {leaf} at {pos}"));
    let mut o = RelOpening {
        rel_y: value_chunks(rec, t, 2 * r.rel + 1, cap(t, 2 * r.rel + 1)?, d.qh * nr, nr).ok_or("relative chunks")?,
        sink_y: value_chunks(rec, t, 2 * r.sink + 1, cap(t, 2 * r.sink + 1)?, d.qh, 1).ok_or("sink chunks")?,
        ..Default::default()
    };
    if path.is_empty() {
        o.gate_y = value_chunks(rec, t, 2 * r.gate + 1, cap(t, 2 * r.gate + 1)?, d.qh * hd, hd).ok_or("gate chunks")?;
    }
    // the clips and bias columns of the node also give the partials of an inner node's children
    o.q_clip = bytes_range(m, index, r.q_clip as u64, 4 * d.qh * hd, 4 * hd).ok_or("query clip")?;
    o.rel_clip = bytes_range(m, index, r.rel_clip as u64, 4 * d.qh * nr, 4 * nr).ok_or("relative clip")?;
    let (p0, p1) = d.node(path).ok_or("no node")?;
    let (dlo, dhi, extent) = (t + 1 - p1, t - p0, r.extent as u64);
    if dlo < extent {
        let hi = dhi.min(extent - 1);
        o.bias = bytes_range(m, index, r.rel_bias as u64, 4 * nr * dlo, 4 * nr * (hi + 1 - dlo)).ok_or("bias columns")?;
    }
    let Some(ps) = ps else { return Ok(o) };
    for q in ps.saturating_sub(cl - 1)..ps {
        o.tap_paths.push(rec.pos_path(q));
        o.k_taps.push(value_chunks(rec, q, 2 * a.k + 1, cap(q, 2 * a.k + 1)?, d.head * hd, hd).ok_or("key taps")?);
        o.v_taps.push(value_chunks(rec, q, 2 * a.v + 1, cap(q, 2 * a.v + 1)?, d.head * hd, hd).ok_or("value taps")?);
    }
    if r.k_dyn != manifest::NONE {
        o.k_dyn = value_chunks(rec, ps, 2 * r.k_dyn + 1, cap(ps, 2 * r.k_dyn + 1)?, d.head * cl, cl).ok_or("key dynamic taps")?;
    }
    if r.v_dyn != manifest::NONE {
        o.v_dyn = value_chunks(rec, ps, 2 * r.v_dyn + 1, cap(ps, 2 * r.v_dyn + 1)?, d.head * cl, cl).ok_or("value dynamic taps")?;
    }
    o.k_conv = bytes_range(m, index, r.k_conv as u64, 4 * cl * d.head * hd, 4 * cl * hd).ok_or("key convolution")?;
    o.v_conv = bytes_range(m, index, r.v_conv as u64, 4 * cl * d.head * hd, 4 * cl * hd).ok_or("value convolution")?;
    Ok(o)
}

/// What the selection point of a seed opens: the sparse attention layer, and the position when
/// the response is long enough for some visible pool to be left out.
#[derive(Clone, Copy, Debug)]
pub struct SelDraw {
    pub layer: u64,
    pub dsa: DsaLinks,
    pub t: Option<u64>,
    pub sel_leaf: u32,
}

/// The selection point of `seed`, drawn as the node draws it.
pub fn draw_sel(m: &TierManifest, rec: &TraceRecord, seed: &Hash) -> Option<SelDraw> {
    use keryx_verifiable_inference::dsa;
    let ctx = m.chain?;
    if ctx.n_sel == 0 || ctx.n_attn == 0 {
        return None;
    }
    let d = draw::point(seed, dsa::SEL_POINT);
    let slot = d[1] % ctx.n_attn as u64;
    let (layer, ll, _) = find_layer(m, |ll| ll.attn.filter(|a| a.slot as u64 == slot))?;
    let x = ll.dsa?;
    let span = dsa::eligible(&ctx, &rec.response_ctx(), layer, &x);
    let t = (!span.is_empty()).then(|| span.start + d[0] % (span.end - span.start));
    let sel_leaf = chain::sel_leaf(m.n_products as u64, ctx.n_layers as u64, chain::n_router(&ctx), x.sel as u64) as u32;
    Some(SelDraw { layer, dsa: x, t, sel_leaf })
}

impl SelDraw {
    /// Captures at the drawn position: the selection, the indexer query and, unless the pools are
    /// keyed by their mean, the head weights.
    pub fn head_captures(&self) -> Vec<(u32, u32)> {
        let x = &self.dsa;
        let Some(t) = self.t else { return Vec::new() };
        let mut out = vec![(t as u32, self.sel_leaf), (t as u32, 2 * x.iq + 1)];
        if x.mean.is_none() {
            out.push((t as u32, 2 * x.w + 1));
        }
        out
    }

    /// Leaves each pool member opens: its key, and its gate unless the pools are keyed by their mean.
    fn member_leaves(&self) -> usize {
        if self.dsa.mean.is_some() { 1 } else { 2 }
    }

    /// Members of the pools `seed` draws from the selection `sel`: key and gate captures.
    pub fn member_captures(&self, seed: &Hash, sel: &[u8]) -> Option<Vec<(u32, u32)>> {
        let (x, t) = (&self.dsa, self.t?);
        let (_, pools) = chain::dsa_pools(x, t, sel)?;
        let kp = x.kpool as u64;
        let drawn = keryx_verifiable_inference::dsa::drawn_pools(seed, &pools, (t + 1) / kp);
        let n = self.member_leaves();
        Some(drawn.iter().flat_map(|&p| (0..kp).flat_map(move |j| [((p * kp + j) as u32, 2 * x.ik + 1), ((p * kp + j) as u32, 2 * x.ig + 1)].into_iter().take(n))).collect())
    }
}

/// The selection opening of `d` from its captures.
#[allow(clippy::too_many_arguments)]
pub fn sel_opening(
    m: &TierManifest,
    rec: &TraceRecord,
    seq: &SeqTrace,
    index: &WeightIndex,
    d: &SelDraw,
    seed: &Hash,
    caps: &Captures,
    response_txid: Hash,
) -> Result<keryx_verifiable_inference::opening::SelOpeningPoint, String> {
    use keryx_verifiable_inference::opening::{SelMember, SelOpeningPoint};
    let base = m.chain.ok_or("no chain context")?.layer_base as u64;
    let root = SelOpeningPoint { response_txid, pos_root: rec.trace_root, seq_root: seq.root, layer: m.entry_opening(base + d.layer), ..Default::default() };
    let Some(t) = d.t else { return Ok(root) };
    let x = &d.dsa;
    let cap = |pos: u64, leaf: u32| caps.get(&(pos as u32, leaf)).ok_or_else(|| format!("no capture of leaf {leaf} at {pos}"));
    let (dk, kp) = (m.entry(x.ik as u64).m, x.kpool as u64);
    let norm = |e: u32, n: u64| bytes_range(m, index, e as u64, 0, 4 * n).ok_or("indexer weights");
    let sel = cap(t, d.sel_leaf)?;
    let members = d
        .member_captures(seed, sel)
        .ok_or("selection out of shape")?
        .chunks_exact(d.member_leaves())
        .map(|c| {
            let pos = c[0].0 as u64;
            let g = match c.get(1) {
                Some(&(_, gl)) => leaf_bytes(rec, pos, gl, cap(pos, gl)?),
                None => Default::default(),
            };
            Ok(SelMember { pos_path: rec.pos_path(pos), k: leaf_bytes(rec, pos, c[0].1, cap(pos, c[0].1)?), g })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if let Some(mean) = &x.mean {
        return Ok(SelOpeningPoint {
            entries: [x.iq, x.ik].iter().map(|&r| m.entry_opening(r as u64)).collect(),
            norms: vec![norm(mean.q_norm, dk)?, norm(x.k_norm, dk)?],
            pos_path: rec.pos_path(t),
            sel: leaf_bytes(rec, t, d.sel_leaf, sel),
            iq: leaf_bytes(rec, t, 2 * x.iq + 1, cap(t, 2 * x.iq + 1)?),
            members,
            ..root
        });
    }
    Ok(SelOpeningPoint {
        entries: [x.iq, x.ik, x.ig, x.w].iter().map(|&r| m.entry_opening(r as u64)).collect(),
        norms: vec![norm(x.k_norm, dk)?, norm(x.k_bias, dk)?, norm(x.ape, kp * dk)?],
        pos_path: rec.pos_path(t),
        sel: leaf_bytes(rec, t, d.sel_leaf, sel),
        iq: leaf_bytes(rec, t, 2 * x.iq + 1, cap(t, 2 * x.iq + 1)?),
        w: leaf_bytes(rec, t, 2 * x.w + 1, cap(t, 2 * x.w + 1)?),
        members,
        ..root
    })
}

/// What the recurrent point of a seed opens.
#[derive(Clone, Copy, Debug)]
pub struct RecurDraw {
    pub layer: u64,
    pub slot: u64,
    pub head: u64,
    pub segment: u64,
    pub first: u64,
    pub end: u64,
    pub row0: u64,
    pub anchor: u64,
    pub links: RecurLinks,
    pub proj: u32,
}

/// The recurrent point of `seed`, drawn as the node draws it.
pub fn draw_recur(m: &TierManifest, rec: &TraceRecord, seed: &Hash) -> Option<RecurDraw> {
    let ctx = m.chain?;
    if ctx.n_recur == 0 {
        return None;
    }
    let n_pos = rec.n_pos as u64;
    let d = draw::point(seed, RECUR_POINT);
    let slot = d[1] % ctx.n_recur as u64;
    let (layer, ll, r) = find_layer(m, |ll| ll.recur.filter(|r| r.slot as u64 == slot))?;
    let iv = r.interval as u64;
    let head = d[2] % r.n_v_heads as u64;
    let segment = d[0] % n_pos.div_ceil(iv);
    let (first, end) = (segment * iv, ((segment + 1) * iv).min(n_pos));
    let row0 = d[3] % (r.head_dim as u64 / RECUR_ROWS) * RECUR_ROWS;
    let anchor = first + (d[3] >> 32) % (end - first);
    Some(RecurDraw { layer, slot, head, segment, first, end, row0, anchor, links: r, proj: ll.proj })
}

impl RecurDraw {
    fn kda(&self) -> bool {
        manifest::per_key_decay(self.links.kind)
    }

    /// Value offsets of the query, key and value channels of the drawn head in their projections.
    fn offsets(&self) -> [u64; 3] {
        let r = &self.links;
        let (h, hd, nk) = (self.head, r.head_dim as u64, r.n_k_heads as u64);
        if self.kda() {
            [h * hd; 3]
        } else {
            let hk = h % nk;
            [hk * hd, (nk + hk) * hd, 2 * nk * hd + h * hd]
        }
    }

    fn taps(&self) -> std::ops::RangeInclusive<u64> {
        let n = (self.anchor + 1).min(self.links.conv_len as u64);
        self.anchor + 1 - n..=self.anchor
    }

    /// The `(position, leaf)` captures the opening needs.
    pub fn captures(&self) -> Vec<(u32, u32)> {
        let r = &self.links;
        let mut out = Vec::new();
        for p in self.taps() {
            for src in if self.kda() { vec![r.q, r.k, r.v] } else { vec![r.q] } {
                out.push((p as u32, 2 * src + 1));
            }
        }
        let p = self.anchor as u32;
        out.extend([(p, 2 * r.beta + 1), (p, 2 * r.decay + 1), (p, 2 * r.gate + 1), (p, 2 * self.proj)]);
        out
    }

    /// The sequence spans the opening needs: records, then the start and end state rows that exist.
    pub fn spans(&self, m: &TierManifest, n_pos: u64) -> Option<Vec<SpanPlan>> {
        let layout = chain::seq_layout(&m.chain?);
        let r = &self.links;
        let (hd, iv) = (r.head_dim as u64, r.interval as u64);
        let rl = seq::record_len(r.kind, hd as usize) as u64;
        let mut out = vec![SpanPlan::new(layout.record(self.slot, self.head)?, n_pos * rl, self.first * rl, self.end * rl)?];
        let ck = layout.checkpoint(self.slot, self.head)?;
        let ck_len = seq::checkpoint_len(hd, n_pos, iv);
        for (on, m_ck) in [(self.segment > 0, self.segment), (self.end - self.first == iv, self.segment + 1)] {
            if on {
                let (lo, hi) = seq::checkpoint_rows(hd, m_ck, self.row0, RECUR_ROWS);
                out.push(SpanPlan::new(ck, ck_len, lo, hi)?);
            }
        }
        Some(out)
    }
}

/// The recurrent opening of `d`.
#[allow(clippy::too_many_arguments)]
pub fn recur_opening(
    m: &TierManifest,
    rec: &TraceRecord,
    seq: &SeqTrace,
    index: &WeightIndex,
    d: &RecurDraw,
    caps: &Captures,
    spans: &[SeqCapture],
    response_txid: Hash,
) -> Result<RecurOpening, String> {
    let r = &d.links;
    let cap = |pos: u64, leaf: u32| caps.get(&(pos as u32, leaf));
    let (hd, cl) = (r.head_dim as u64, r.conv_len as u64);
    let offs = d.offsets();
    let srcs = [r.q, r.k, r.v];
    let mut taps = Vec::new();
    for p in d.taps() {
        let lc = |x: usize| -> Option<LeafChunk> {
            let leaf = 2 * srcs[x] + 1;
            leaf_chunk(rec, p, leaf, cap(p, leaf)?, 4 * offs[x] / C)
        };
        let (q, k, v) = (lc(0).ok_or("query tap")?, lc(1).ok_or("key tap")?, lc(2).ok_or("value tap")?);
        taps.push(RecurTap { pos_path: rec.pos_path(p), q, k, v });
    }
    let p = d.anchor;
    let gw = if d.kda() { hd } else { 1 };
    // merged products hold the gate after the inputs and the decay after the write strengths
    let at = r.outputs().ok_or("recurrent output layout")?;
    let chunk_at = |leaf: u32, off: u64| leaf_chunk(rec, p, leaf, cap(p, leaf)?, 4 * off / C);
    let conv_entries = [r.conv_q, r.conv_k, r.conv_v];
    let mut weights = (0..3)
        .map(|x| bytes_range(m, index, conv_entries[x] as u64, 4 * offs[x] * cl, 4 * hd * cl))
        .collect::<Option<Vec<_>>>()
        .ok_or("convolution weights")?;
    weights.push(bytes_range(m, index, r.dt as u64, 4 * d.head * gw, 4 * gw).ok_or("decay bias")?);
    weights.push(bytes_range(m, index, r.a as u64, 4 * d.head, 4).ok_or("decay scale")?);
    weights.push(bytes_range(m, index, r.norm as u64, 0, 4 * hd).ok_or("output norm")?);
    let plans = d.spans(m, rec.n_pos as u64).ok_or("no recurrent spans")?;
    if spans.len() != plans.len() {
        return Err(format!("{} spans captured for {}", spans.len(), plans.len()));
    }
    let mut it = plans.iter().zip(spans);
    let (rp, rc) = it.next().ok_or("no record span")?;
    let records = span(rp, rc, seq)?;
    let start_rows = if d.segment > 0 {
        let (sp, sc) = it.next().ok_or("no start rows")?;
        span(sp, sc, seq)?
    } else {
        SeqSpan::default()
    };
    let end_rows = if d.end - d.first == r.interval as u64 {
        let (sp, sc) = it.next().ok_or("no end rows")?;
        span(sp, sc, seq)?
    } else {
        SeqSpan::default()
    };
    let base = m.chain.ok_or("no chain context")?.layer_base as u64;
    Ok(RecurOpening {
        response_txid,
        pos_root: rec.trace_root,
        seq_root: seq.root,
        layer: m.entry_opening(base + d.layer),
        out_entry: m.entry_opening(d.proj as u64),
        decay_entry: m.entry_opening(r.decay as u64),
        weights,
        records,
        start_rows,
        end_rows,
        taps,
        beta: chunk_at(2 * r.beta + 1, d.head).ok_or("beta chunk")?,
        decay: chunk_at(2 * r.decay + 1, at.decay.0 + d.head * gw).ok_or("decay chunk")?,
        gate: chunk_at(2 * r.gate + 1, at.gate.0 + d.head * hd).ok_or("gate chunk")?,
        out: leaf_bytes(rec, p, 2 * d.proj, cap(p, 2 * d.proj).ok_or("no output capture")?),
    })
}

/// The response context the node checks attention and recurrent points against.
pub fn seq_response_ctx(rec: &TraceRecord, seq: &SeqTrace) -> ResponseCtx {
    ResponseCtx { trace_root: seq::trace_root(&rec.trace_root, &seq.root), n_prompt: rec.n_prompt, n_pos: rec.n_pos }
}

const BUNDLE: u8 = 0xB0;

/// Opening bodies sent as one transaction each, kept together until sent.
pub fn bundle(bodies: &[Vec<u8>]) -> Vec<u8> {
    if bodies.len() == 1 {
        return bodies[0].clone();
    }
    let mut out = vec![BUNDLE, bodies.len() as u8];
    for b in bodies {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    out
}

/// The bodies of [`bundle`].
pub fn unbundle(b: &[u8]) -> Option<Vec<Vec<u8>>> {
    if b.first() != Some(&BUNDLE) {
        return Some(vec![b.to_vec()]);
    }
    let n = *b.get(1)? as usize;
    let mut o = 2;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?) as usize;
        out.push(b.get(o + 4..o + 4 + len)?.to_vec());
        o += 4 + len;
    }
    (o == b.len()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_attention_layer_of_every_tier_opens_in_at_most_three_phases() {
        for tier in 0..crate::trace::SLOTS as u8 {
            let Some(m) = TierManifest::for_attn(tier) else { continue };
            let ctx = m.chain.unwrap();
            let mut shapes = std::collections::BTreeSet::new();
            for l in 0..ctx.n_layers as u64 {
                let Some((a, rel)) = layer_links(&m, l).and_then(|ll| Some((ll.attn?, ll.rel.is_some()))) else { continue };
                let row = a.head_dim as usize / 32 * 34;
                let (row, dv) = if a.mla_rank > 0 { (row, a.mla_rank as usize) } else { (2 * row, a.head_dim as usize) };
                let (c, b) = keryx_verifiable_inference::attn_blocks::layer_block_params_out(row, partial_len(dv), rel, a.n_head as usize * dv).unwrap_or_else(|| panic!("tier {tier} layer {l}: no block parameters"));
                let out = keryx_verifiable_inference::attn_blocks::out_row_len(a.n_head as usize * dv);
                assert!(ctx.recur_out_f16 || out <= keryx_verifiable_inference::attn_blocks::OUT_ALLOWANCE, "tier {tier} layer {l}: pre-H18 output row of {out} B");
                let start = 32_768u64.saturating_sub(if a.swa_window > 0 { a.swa_window as u64 } else { 32_768 });
                let depth = BlockTree::new(start, 32_768, c, b).unwrap().depth();
                assert!(depth <= 2, "tier {tier} layer {l}: depth {depth}");
                shapes.insert((a.head_dim, a.mla_rank, a.swa_window, c, b, depth + 1, out));
            }
            assert!(!shapes.is_empty(), "tier {tier}: no attention layer");
            eprintln!("tier {tier}: (head_dim, mla_rank, window, c, b, phases at 32k, out bytes) {shapes:?}");
        }
    }

    #[test]
    fn bundles_round_trip_and_single_bodies_stay_bare() {
        let one = vec![vec![3u8, 1, 2]];
        assert_eq!(bundle(&one), one[0]);
        assert_eq!(unbundle(&one[0]), Some(one));
        let three = vec![vec![7u8; 10], vec![5u8; 3000], vec![6u8; 1]];
        let b = bundle(&three);
        assert_eq!(unbundle(&b), Some(three));
        assert!(unbundle(&b[..b.len() - 1]).is_none());
    }

    #[test]
    fn span_plans_cover_whole_chunks() {
        let p = SpanPlan::new(3, 5000, 1100, 2100).unwrap();
        assert_eq!((p.lo, p.hi), (1024, 3072));
        let q = SpanPlan::new(3, 5000, 4500, 5000).unwrap();
        assert_eq!((q.lo, q.hi), (4096, 5000));
        assert!(SpanPlan::new(3, 5000, 10, 10).is_none() && SpanPlan::new(3, 5000, 10, 5001).is_none());
    }

    #[test]
    fn merged_captures_split_back_to_each_plan() {
        let leaf = |l: u32, n: u64| (0..n).map(|i| (i as u32 * 31 + l * 7) as u8).collect::<Vec<u8>>();
        let total = 600 * C;
        let mut plans: Vec<SpanPlan> = (0..228u64).map(|j| SpanPlan::new(5, total, (j * 2 + 1) * C + 17, (j * 2 + 1) * C + 300).unwrap()).collect();
        plans.insert(0, SpanPlan::new(2, 40 * C, 3 * C, 9 * C).unwrap());
        plans.push(SpanPlan::new(9, 8 * C, 4 * C + 4, 4 * C + 8).unwrap());
        plans.push(plans[7]);
        let (groups, at) = merge_spans(&plans);
        assert_eq!(groups.len(), 3);
        let caps = groups
            .iter()
            .map(|&(l, lo, hi)| SeqCapture { bytes: leaf(l, hi)[lo as usize..].to_vec(), cvs: vec![[l as u8; 32]] })
            .collect();
        let out = split_captures(&plans, &groups, &at, caps).unwrap();
        for (p, c) in plans.iter().zip(&out) {
            assert_eq!(c.bytes, leaf(p.leaf, p.hi)[p.lo as usize..]);
            assert_eq!(c.cvs, vec![[p.leaf as u8; 32]]);
        }
        let far = [SpanPlan::new(1, 3 * MAX_CAPTURE, 0, C).unwrap(), SpanPlan::new(1, 3 * MAX_CAPTURE, 2 * MAX_CAPTURE, 2 * MAX_CAPTURE + C).unwrap()];
        assert_eq!(merge_spans(&far).0.len(), 2);
        assert!(split_captures(&plans, &groups, &at, Vec::new()).is_none());
    }
}
