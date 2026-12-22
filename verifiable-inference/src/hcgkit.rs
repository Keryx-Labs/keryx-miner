//! Two-layer synthetic tier with gated hyper-connection streams, and its stage-2 traces, for tests.

use crate::chain::{self, ChainCtx, Resid};
use crate::hcg;
use crate::manifest::{self, Chain, Entry, HcgLinks, LayerLinks, ProductLink};
use crate::merkle::{B3_CHUNK, Hash, b3_chunk_cv, b3_path, b3_root, rt_range_proof};
use crate::opening::{ChunkRange, EntryOpening, FeedRow, HcSource, HcgAdd, LeafBytes, LeafChunk, LinkOpening, Point, PrefixPoint, ResidAdd, ResidOpening, ResidPoint, ResidSrc};
use crate::prefix::{self, PrefixCtx};
use crate::testkit::{in_layout, layout_at, q8_1_row, serialize};
use crate::verify::{ResponseCtx, TierCtx};
use crate::{dot, draw, f16, q8, quant};

pub const D: usize = 512;
pub const N_HC: usize = 4;
const WIDE: usize = N_HC * D;
const RANK: usize = 256;
/// Values an input row is padded to.
const ROW: usize = 512;
const N_LAYERS: usize = 2;
const VOCAB: usize = 256;
const EPS: f64 = 1e-6;

const PER_LAYER: usize = 6;
const ATTN: usize = 0;
const FFN: usize = 3;
/// Products of a half, from its first rank.
const DOWN: usize = 0;
const UP: usize = 1;
const X: usize = 2;
const HEAD: usize = N_LAYERS * PER_LAYER;
const N_PRODUCTS: usize = HEAD + 3;
const EMBD: usize = N_PRODUCTS;
/// Stream norms: attention and FFN halves of each layer, then the output mix.
const NORMS: usize = EMBD + 1;
const LAYERS: usize = NORMS + 2 * N_LAYERS + 1;

/// What a trace computes dishonestly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fault {
    #[default]
    None,
    /// The streams are averaged without their gates.
    Ungated,
    /// The up product reads the down output without `1 / n`.
    UnscaledUp,
    /// The first input of a half reads the streams without their norm weights.
    Unweighted,
    /// The output joins the streams with weight 1.
    PlainResidual,
    /// Each stream takes the weight of the next one.
    SwappedStreams,
}

pub struct HcgTier {
    weights: Vec<u8>,
    chunk_leaves: Vec<Hash>,
    entries: Vec<(Entry, Vec<u8>)>,
    entry_leaves: Vec<Hash>,
}

pub struct Position {
    pub tok: u32,
    pub leaves: Vec<Vec<u8>>,
    pub hashes: Vec<Hash>,
}

pub struct HcgTrace {
    pub n_prompt: u32,
    pub positions: Vec<Position>,
    pub pos_roots: Vec<Hash>,
    pub trace_root: Hash,
}

fn half_rank(l: usize, half: usize, p: usize) -> usize {
    PER_LAYER * l + half + p
}

fn norm_of(l: usize, half: usize) -> usize {
    NORMS + 2 * l + half / FFN
}

fn q8_0_rows(seed: u64, rows: usize, k: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * k / 32 * 34);
    for b in 0..(rows * k / 32) as u64 {
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        out.extend_from_slice(blake3::hash(&[seed.to_le_bytes(), b.to_le_bytes()].concat()).as_bytes());
    }
    out
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|a| a.to_le_bytes()).collect()
}

impl Default for HcgTier {
    fn default() -> Self {
        Self::new()
    }
}

impl HcgTier {
    pub fn new() -> Self {
        let mut weights: Vec<u8> = Vec::new();
        let mut entries: Vec<Entry> = Vec::new();
        let mut add = |name: String, role: u8, wtype: u32, k: usize, m: usize, b: Vec<u8>, chain: Chain| {
            let off = weights.len();
            let n_bytes = b.len();
            weights.extend_from_slice(&b);
            weights.resize(weights.len().next_multiple_of(32), 0);
            entries.push(Entry {
                name,
                wtype,
                k: k as u64,
                m: m as u64,
                n_exp: 1,
                chunk_base: (off / 32) as u64,
                n_bytes: n_bytes as u64,
                row_bytes: n_bytes.checked_div(m).unwrap_or(0) as u32,
                role,
                glu_op: 0,
                glu_form: manifest::FORM_NONE,
                partner: manifest::NONE,
                bias: manifest::NONE,
                chain,
            });
        };
        let link = |layer: usize, link: u8, norm: u32, src: u32| Chain::Product(ProductLink { layer: layer as u32, link, norm, src });
        let product = manifest::ROLE_PRODUCT;
        let mut seed = 0u64;
        let mut rows = |m: usize, k: usize, scale: f32| {
            seed += 1;
            q8_0_rows(seed, m, k, scale)
        };
        for l in 0..N_LAYERS {
            for (half, li, lp) in [(ATTN, manifest::LINK_HCG_ATTN_IN, manifest::LINK_HCG_ATTN_PRE), (FFN, manifest::LINK_HCG_FFN_IN, manifest::LINK_HCG_FFN_PRE)] {
                let (down, up, norm) = (half_rank(l, half, DOWN) as u32, half_rank(l, half, UP) as u32, norm_of(l, half) as u32);
                add(format!("blk.{l}.{half}.down_inject"), product, quant::Q8_0, WIDE, RANK + N_HC, rows(RANK + N_HC, WIDE, 0.002), link(l, li, norm, manifest::NONE));
                add(format!("blk.{l}.{half}.up"), product, quant::Q8_0, RANK, WIDE, rows(WIDE, RANK, 0.004), link(l, manifest::LINK_HCG_UP, N_HC as u32, down));
                add(format!("blk.{l}.{half}.x"), product, quant::Q8_0, D, D, rows(D, D, 0.004), link(l, lp, norm, up));
            }
        }
        let (last, norm) = (N_LAYERS - 1, (NORMS + 2 * N_LAYERS) as u32);
        add("output_hc_down".into(), manifest::ROLE_OUTPUT, quant::Q8_0, WIDE, RANK, rows(RANK, WIDE, 0.002), link(last, manifest::LINK_HCG_HEAD_IN, norm, manifest::NONE));
        add("output_hc_up".into(), manifest::ROLE_OUTPUT, quant::Q8_0, RANK, WIDE, rows(WIDE, RANK, 0.004), link(last, manifest::LINK_HCG_UP, N_HC as u32, HEAD as u32));
        add("output".into(), manifest::ROLE_OUTPUT, quant::Q8_0, D, VOCAB, rows(VOCAB, D, 0.004), link(last, manifest::LINK_HCG_HEAD_PRE, norm, HEAD as u32 + 1));
        add("token_embd".into(), manifest::ROLE_EMBD, quant::Q8_0, D, VOCAB, rows(VOCAB, D, 0.02), Chain::None);
        for i in 0..2 * N_LAYERS + 1 {
            let v: Vec<f32> = (0..WIDE).map(|j| 1.0 + 0.05 * ((j * 5 + 3 * i) % 17) as f32).collect();
            add(format!("norm.{i}"), manifest::ROLE_NORM, 0, WIDE, 1, bytes(&v), Chain::None);
        }
        for l in 0..N_LAYERS {
            let ll = LayerLinks {
                layer: l as u32,
                proj: half_rank(l, ATTN, X) as u32,
                down: half_rank(l, FFN, X) as u32,
                post_attn: manifest::NONE,
                post_ffn: manifest::NONE,
                scale: manifest::NONE,
                moe: None,
                attn: None,
                recur: None,
                hc: None,
                hcg: Some(HcgLinks {
                    n_hc: N_HC as u32,
                    attn_down: half_rank(l, ATTN, DOWN) as u32,
                    attn_up: half_rank(l, ATTN, UP) as u32,
                    attn_norm: norm_of(l, ATTN) as u32,
                    ffn_down: half_rank(l, FFN, DOWN) as u32,
                    ffn_up: half_rank(l, FFN, UP) as u32,
                    ffn_norm: norm_of(l, FFN) as u32,
                }),
                dsa: None,
                comp: None,
                engram: None,
                looped: None,
                rel: None,
                split: None,
            };
            add(format!("blk.{l}"), manifest::ROLE_LAYER, 0, 0, 0, Vec::new(), Chain::Layer(ll));
        }
        let chunk_leaves: Vec<Hash> = weights.chunks_exact(32).map(|c| *blake3::hash(c).as_bytes()).collect();
        let entries: Vec<(Entry, Vec<u8>)> = entries
            .into_iter()
            .map(|e| {
                let mut b = serialize(&e);
                b.extend_from_slice(&manifest::chain_bytes(&e.chain));
                (e, b)
            })
            .collect();
        let entry_leaves: Vec<Hash> = entries.iter().map(|(_, b)| Entry::leaf(b)).collect();
        Self { weights, chunk_leaves, entries, entry_leaves }
    }

    /// The serialized manifest of the tier.
    pub fn manifest_file(&self) -> Vec<u8> {
        let mut file = b"KXMANIF2".to_vec();
        file.extend((self.entries.len() as u32).to_le_bytes());
        file.extend((N_PRODUCTS as u32).to_le_bytes());
        for (_, b) in &self.entries {
            file.extend_from_slice(b);
        }
        file
    }

    /// The weight bytes the tier commits.
    pub fn weights(&self) -> &[u8] {
        &self.weights
    }

    pub fn tier(&self) -> TierCtx {
        TierCtx {
            r_t: rt_range_proof(&self.chunk_leaves, 0, 1).0,
            n_chunks: self.chunk_leaves.len() as u64,
            m_t: rt_range_proof(&self.entry_leaves, 0, 1).0,
            n_entries: self.entries.len() as u64,
            n_products: N_PRODUCTS as u64,
        }
    }

    pub fn chain_ctx(&self) -> ChainCtx {
        ChainCtx {
            output_role_feed: false,
            recur_out_f16: false,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
            n_moe_out: 0,
            n_layers: N_LAYERS as u32,
            layer_base: LAYERS as u32,
            embd_entry: EMBD as u32,
            eps: EPS,
            embd_scale: 1.0,
            trim_last: false,
            n_used: 0,
            n_attn: 0,
            n_recur: 0,
            seq_heads: 0,
        }
    }

    pub fn prefix_ctx(&self, offset: u32) -> PrefixCtx {
        PrefixCtx { table: std::array::from_fn(|b| b as u32), offset, embd_entry: EMBD as u32, norm_entry: NORMS as u32, eps: EPS, embd_scale: 1.0, pre_norm: manifest::NONE }
    }

    fn entry(&self, i: usize) -> &Entry {
        &self.entries[i].0
    }

    fn tensor(&self, i: usize) -> &[u8] {
        let e = self.entry(i);
        let off = e.chunk_base as usize * 32;
        &self.weights[off..off + e.n_bytes as usize]
    }

    fn row(&self, i: usize, r: usize) -> &[u8] {
        let rb = self.entry(i).row_bytes as usize;
        &self.tensor(i)[r * rb..(r + 1) * rb]
    }

    fn matvec(&self, i: usize, x: &[u8]) -> Vec<f32> {
        let k = self.entry(i).k as usize;
        (0..self.entry(i).m as usize).map(|r| dot::canonical_dot(quant::Q8_0, self.row(i, r), k, x, q8::MMVQ).unwrap().y_hat as f32).collect()
    }

    /// The normed streams times their weights.
    fn normed(&self, r: &[f32], norm: usize) -> Vec<f64> {
        let w = chain::f32s(self.tensor(norm));
        r.chunks_exact(D).flat_map(|s| chain::rms_scaled(s, EPS, 1.0)).zip(w).map(|(a, w)| a * w as f64).collect()
    }

    /// The products of a mix on the streams `r`: the down input and output, the up input and
    /// output, and the gated mean.
    fn mix(&self, r: &[f32], down: usize, norm: usize, fault: Fault) -> ([Vec<u8>; 2], [Vec<f32>; 2], Vec<f64>) {
        let xn = self.normed(r, norm);
        let x_down = q8_1_row(&xn);
        let lo = self.matvec(down, &x_down);
        let n_up = if fault == Fault::UnscaledUp { 1 } else { N_HC };
        let x_up = q8_1_row(&lo[..RANK].iter().map(|&y| hcg::up_input(y as f64, n_up)).chain(std::iter::repeat_n(0.0, ROW - RANK)).collect::<Vec<_>>());
        let gate = self.matvec(down + 1, &x_up);
        let src = if fault == Fault::Unweighted { r.chunks_exact(D).flat_map(|s| chain::rms_scaled(s, EPS, 1.0)).collect() } else { xn };
        let mixed = (0..D)
            .map(|j| {
                if fault == Fault::Ungated {
                    return (0..N_HC).map(|s| src[s * D + j]).sum::<f64>() / N_HC as f64;
                }
                hcg::gated_mean((0..N_HC).map(|s| (src[s * D + j], gate[s * D + j])), N_HC)
            })
            .collect();
        ([x_down, x_up], [lo, gate], mixed)
    }

    /// A stage-2 trace of a pass over `tokens`, one position per token.
    pub fn trace(&self, tokens: &[u32], n_prompt: u32, fault: Fault) -> HcgTrace {
        let np = N_PRODUCTS as u64;
        let mut positions = Vec::with_capacity(tokens.len());
        for (t, &tok) in tokens.iter().enumerate() {
            let (n_ubatch, layout) = layout_at(t as u64, n_prompt);
            let mut leaves = vec![Vec::new(); chain::n_pos_leaves(np, N_LAYERS as u64, 0) as usize];
            let mut put = |rank: usize, x: &[u8], y: &[f32]| {
                leaves[2 * rank] = in_layout(x, layout);
                leaves[2 * rank + 1] = bytes(y);
            };
            let e = quant::dequant_row(quant::Q8_0, self.row(EMBD, tok as usize), D).unwrap();
            let mut r: Vec<f32> = e.iter().copied().cycle().take(WIDE).collect();
            let mut resid = Vec::new();
            for l in 0..N_LAYERS {
                for (half, kind) in [(ATTN, Resid::Attn), (FFN, Resid::Out)] {
                    let down = half_rank(l, half, DOWN);
                    let (x, y, mixed) = self.mix(&r, down, norm_of(l, half), fault);
                    let x_q = q8_1_row(&mixed);
                    let o = self.matvec(half_rank(l, half, X), &x_q);
                    let w = |s: usize| match fault {
                        Fault::PlainResidual => 1.0,
                        Fault::SwappedStreams => hcg::stream_weight(y[0][RANK + (s + 1) % N_HC], N_HC),
                        _ => hcg::stream_weight(y[0][RANK + s], N_HC),
                    };
                    r = (0..WIDE).map(|i| (r[i] as f64 + w(i / D) * o[i % D] as f64) as f32).collect();
                    put(down, &x[0], &y[0]);
                    put(down + 1, &x[1], &y[1]);
                    put(half_rank(l, half, X), &x_q, &o);
                    resid.push((chain::resid_leaf(np, l as u64, kind) as usize, bytes(&r)));
                }
            }
            let (x, y, mixed) = self.mix(&r, HEAD, NORMS + 2 * N_LAYERS, fault);
            let x_q = q8_1_row(&mixed);
            put(HEAD, &x[0], &y[0]);
            put(HEAD + 1, &x[1], &y[1]);
            put(HEAD + 2, &x_q, &self.matvec(HEAD + 2, &x_q));
            for (i, x) in x.into_iter().chain([x_q]).enumerate() {
                leaves[2 * (HEAD + i)] = x;
            }
            for (i, b) in resid {
                leaves[i] = b;
            }
            leaves[chain::meta_leaf(np, N_LAYERS as u64, 0) as usize] = chain::meta(t as u32, n_ubatch, tok).to_vec();
            let hashes = leaves.iter().map(|b| *blake3::hash(b).as_bytes()).collect();
            positions.push(Position { tok, leaves, hashes });
        }
        let pos_roots: Vec<Hash> = positions.iter().map(|p| b3_root(&p.hashes)).collect();
        let trace_root = b3_root(&pos_roots);
        HcgTrace { n_prompt, positions, pos_roots, trace_root }
    }

    fn entry_opening(&self, i: usize) -> EntryOpening {
        EntryOpening { index: i as u32, bytes: self.entries[i].1.clone(), path: rt_range_proof(&self.entry_leaves, i as u64, 1).1 }
    }

    fn range(&self, i: usize, offset: usize, len: usize) -> ChunkRange {
        let base = self.entry(i).chunk_base;
        let (first, last) = (base + offset as u64 / 32, base + (offset + len - 1) as u64 / 32);
        ChunkRange {
            first_chunk: first,
            chunks: self.weights[first as usize * 32..(last as usize + 1) * 32].to_vec(),
            proof: rt_range_proof(&self.chunk_leaves, first, last - first + 1).1,
        }
    }

    fn row_range(&self, i: usize, r: usize) -> ChunkRange {
        let rb = self.entry(i).row_bytes as usize;
        self.range(i, r * rb, rb)
    }

    /// The streams a half reads at `pos`; the output mix reads those after the last layer.
    fn source(&self, pos: &Position, layer: usize, half: Resid, head: bool) -> HcSource {
        let np = N_PRODUCTS as u64;
        match (head, half, layer) {
            (true, _, l) => HcSource::Streams(leaf_bytes(pos, chain::resid_leaf(np, l as u64, Resid::Out))),
            (_, Resid::Attn, 0) => HcSource::Token((self.entry_opening(EMBD), self.row_range(EMBD, pos.tok as usize))),
            (_, Resid::Attn, l) => HcSource::Streams(leaf_bytes(pos, chain::resid_leaf(np, l as u64 - 1, Resid::Out))),
            (_, Resid::Out, l) => HcSource::Streams(leaf_bytes(pos, chain::resid_leaf(np, l as u64, Resid::Attn))),
        }
    }

    /// Point `i` drawn by `seed`, with its token and input link.
    pub fn open_point(&self, trace: &HcgTrace, seed: &Hash, i: u32) -> (Point, u32, LinkOpening) {
        let d = draw::point(seed, i);
        let np = N_PRODUCTS as u64;
        let drawn = (d[1] % np) as usize;
        let e = self.entry(drawn);
        let first = if e.role == manifest::ROLE_OUTPUT { trace.n_prompt as u64 - 1 } else { 0 };
        let t = first + d[0] % (trace.positions.len() as u64 - first);
        let row = d[2] % e.m;
        let pos = &trace.positions[t as usize];
        let yc = row * 4 / B3_CHUNK as u64;
        let ych = leaf_chunk(pos, 2 * drawn as u64 + 1, yc);
        let point = Point {
            n_ubatch: layout_at(t, trace.n_prompt).0,
            pos_path: b3_path(&trace.pos_roots, t as usize),
            meta_path: b3_path(&pos.hashes, chain::meta_leaf(np, N_LAYERS as u64, 0) as usize),
            entry: self.entry_opening(drawn),
            partner: None,
            bias: None,
            rows: vec![self.row_range(drawn, row as usize)],
            x: pos.leaves[2 * drawn].clone(),
            x_path: b3_path(&pos.hashes, 2 * drawn),
            y_total_len: pos.leaves[2 * drawn + 1].len() as u32,
            y_chunk_index: yc as u32,
            y_chunk: ych.chunk,
            y_chunk_path: ych.chunk_path,
            y_path: b3_path(&pos.hashes, 2 * drawn + 1),
        };
        let Chain::Product(pl) = e.chain else { panic!("product without link") };
        let layout = crate::verify::input_layout(e.role, point.n_ubatch, e.wtype);
        let block = chain::link_block(seed, i, &point.x, layout, e.k).expect("link block");
        let (b0, n) = hcg::fragment(block, e.k);
        let (lo, len) = (b0 as usize * 32, n as usize * 32);
        let layer = || self.entry_opening(LAYERS + pl.layer as usize);
        let head = matches!(pl.link, manifest::LINK_HCG_HEAD_IN | manifest::LINK_HCG_HEAD_PRE);
        let half = if matches!(pl.link, manifest::LINK_HCG_ATTN_IN | manifest::LINK_HCG_ATTN_PRE) { Resid::Attn } else { Resid::Out };
        let src = self.source(pos, pl.layer as usize, half, head);
        let per = B3_CHUNK / 4;
        let link = match pl.link {
            manifest::LINK_HCG_UP => LinkOpening::Source { src: self.entry_opening(pl.src as usize), y: leaf_chunk(pos, 2 * pl.src as u64 + 1, (lo / per) as u64), ids: None },
            manifest::LINK_HCG_ATTN_IN | manifest::LINK_HCG_FFN_IN | manifest::LINK_HCG_HEAD_IN => {
                LinkOpening::HcgIn { layer: layer(), src, norm: (self.entry_opening(pl.norm as usize), self.range(pl.norm as usize, 4 * lo, 4 * len)) }
            }
            _ => LinkOpening::HcgPre {
                layer: layer(),
                src,
                gate: (0..N_HC).map(|s| leaf_chunk(pos, 2 * pl.src as u64 + 1, ((s * D + lo) / per) as u64)).collect(),
                norm: self.entry_opening(pl.norm as usize),
                weights: (0..N_HC).map(|s| self.range(pl.norm as usize, 4 * (s * D + lo), 4 * len)).collect(),
            },
        };
        (point, pos.tok, link)
    }

    /// Residual opening drawn by `seed`: the residual point and one row of its feeding product.
    pub fn open_resid(&self, trace: &HcgTrace, seed: &Hash) -> ResidOpening {
        let d = draw::point(seed, chain::RESID_POINT);
        let np = N_PRODUCTS as u64;
        let sel = chain::resid_site(d[1], 2 * N_LAYERS as u64);
        let (layer, kind) = ((sel / 2) as usize, if sel.is_multiple_of(2) { Resid::Attn } else { Resid::Out });
        let t = chain::resid_position(&self.chain_ctx(), &response(trace), layer as u64, d[0]).expect("residual position");
        let pos = &trace.positions[t as usize];
        let half = if kind == Resid::Attn { ATTN } else { FFN };
        let (product, down) = (half_rank(layer, half, X), half_rank(layer, half, DOWN));
        let (s, jc, per) = chain::hc_resid_chunk(d[2], N_HC as u64, D as u64).expect("chunk");
        let c = s * per + jc;
        let src = match self.source(pos, layer, kind, false) {
            HcSource::Token((e, r)) => ResidSrc::Token(e, r),
            HcSource::Streams(_) => {
                let leaf = if kind == Resid::Attn { chain::resid_leaf(np, layer as u64 - 1, Resid::Out) } else { chain::resid_leaf(np, layer as u64, Resid::Attn) };
                ResidSrc::Chunk(leaf_chunk(pos, leaf, c))
            }
        };
        let resid = ResidPoint {
            n_ubatch: layout_at(t, trace.n_prompt).0,
            tok: pos.tok,
            pos_path: b3_path(&trace.pos_roots, t as usize),
            meta_path: b3_path(&pos.hashes, chain::meta_leaf(np, N_LAYERS as u64, 0) as usize),
            layer: self.entry_opening(LAYERS + layer),
            product: self.entry_opening(product),
            dst: leaf_chunk(pos, chain::resid_leaf(np, layer as u64, kind), c),
            src,
            add: ResidAdd::Hcg(Box::new(HcgAdd {
                o: leaf_chunk(pos, 2 * product as u64 + 1, jc),
                up: self.entry_opening(down + 1),
                inject: leaf_chunk(pos, 2 * down as u64 + 1, (RANK as u64 + s) * 4 / B3_CHUNK as u64),
                moe: None,
                shexp_gate: None,
            })),
        };
        let per = (B3_CHUNK / 4) as u64;
        let lo = jc * per;
        let row = lo + (d[3] >> 32) % per.min(D as u64 - lo);
        let feed = FeedRow { x: pos.leaves[2 * product].clone(), x_path: b3_path(&pos.hashes, 2 * product), row: self.row_range(product, row as usize), bias: None };
        ResidOpening { response_txid: [0; 32], roots: None, resid, feed, expert: None }
    }

    /// Prefix point drawn by `seed`.
    pub fn open_prefix(&self, trace: &HcgTrace, seed: &Hash, offset: u32) -> PrefixPoint {
        let t = prefix::position(seed, offset);
        let pos = &trace.positions[t as usize];
        let n_ubatch = layout_at(t, trace.n_prompt).0;
        let e = self.entry(0);
        let x = pos.leaves[0].clone();
        let block = chain::link_block(seed, prefix::PREFIX_POINT, &x, crate::verify::layout_for(n_ubatch, e.wtype), e.k).expect("link block");
        let (b0, n) = chain::norm_fragment(block, e.k);
        PrefixPoint {
            n_ubatch,
            pos_path: b3_path(&trace.pos_roots, t as usize),
            meta_path: b3_path(&pos.hashes, chain::meta_leaf(N_PRODUCTS as u64, N_LAYERS as u64, 0) as usize),
            entry: self.entry_opening(0),
            x,
            x_path: b3_path(&pos.hashes, 0),
            embd: (self.entry_opening(EMBD), self.row_range(EMBD, pos.tok as usize)),
            norm: (self.entry_opening(NORMS), self.range(NORMS, 4 * 32 * b0 as usize, 4 * 32 * n as usize)),
            pre_norm: Default::default(),
        }
    }
}

pub fn response(trace: &HcgTrace) -> ResponseCtx {
    ResponseCtx { trace_root: trace.trace_root, n_prompt: trace.n_prompt, n_pos: trace.positions.len() as u32 }
}

fn leaf_bytes(pos: &Position, i: u64) -> LeafBytes {
    LeafBytes { bytes: pos.leaves[i as usize].clone(), leaf_path: b3_path(&pos.hashes, i as usize) }
}

fn leaf_chunk(pos: &Position, i: u64, c: u64) -> LeafChunk {
    let b = &pos.leaves[i as usize];
    let cvs: Vec<Hash> = b.chunks(B3_CHUNK).enumerate().map(|(k, b)| b3_chunk_cv(b, k as u64)).collect();
    LeafChunk {
        total_len: b.len() as u32,
        index: c as u32,
        chunk: b.chunks(B3_CHUNK).nth(c as usize).unwrap().to_vec(),
        chunk_path: if cvs.len() == 1 { Vec::new() } else { b3_path(&cvs, c as usize) },
        leaf_path: b3_path(&pos.hashes, i as usize),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{verify_chain_point, verify_resid_opening};
    use crate::opening::{MAX_BODY_LEN, Opening};
    use crate::verify::Fail;
    use std::collections::{BTreeMap, BTreeSet};

    fn tokens() -> Vec<u32> {
        (0..12u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect()
    }

    fn seeds() -> impl Iterator<Item = Hash> {
        (0..64u32).map(|s| *blake3::hash(&s.to_le_bytes()).as_bytes())
    }

    /// Refused and checked openings per link, and residual openings under key 0.
    fn outcomes(tier: &HcgTier, fault: Fault) -> BTreeMap<u8, (usize, usize)> {
        let trace = tier.trace(&tokens(), 8, fault);
        let (tc, cc, rc) = (tier.tier(), tier.chain_ctx(), response(&trace));
        let mut out: BTreeMap<u8, (usize, usize)> = BTreeMap::new();
        let mut count = |k: u8, r: Result<(), Fail>| {
            let e = out.entry(k).or_default();
            e.1 += 1;
            match r {
                Ok(()) => {}
                Err(Fail::Mismatch) => e.0 += 1,
                Err(f) => panic!("link {k}: {f:?}"),
            }
        };
        for seed in seeds() {
            for i in 0..draw::POINTS {
                let (p, tok, link) = tier.open_point(&trace, &seed, i);
                let Chain::Product(pl) = tier.entry(p.entry.index as usize).chain else { unreachable!() };
                count(pl.link, verify_chain_point(&tc, &cc, &rc, &seed, i, &p, tok, &link, None).map(|_| ()));
            }
            count(0, verify_resid_opening(&tc, &cc, &rc, &seed, &tier.open_resid(&trace, &seed)));
        }
        out
    }

    #[test]
    fn an_honest_trace_passes_every_draw() {
        let out = outcomes(&HcgTier::new(), Fault::None);
        assert!(out.values().all(|v| v.0 == 0), "{out:?}");
        let links: BTreeSet<u8> = out.keys().copied().collect();
        assert_eq!(links, [0].into_iter().chain(manifest::LINK_HCG_ATTN_IN..=manifest::LINK_HCG_HEAD_PRE).collect());
    }

    #[test]
    fn the_residual_draws_cover_both_halves_of_every_layer_and_every_stream() {
        let tier = HcgTier::new();
        let trace = tier.trace(&tokens(), 8, Fault::None);
        let (mut sites, mut streams) = (BTreeSet::new(), BTreeSet::new());
        for seed in seeds() {
            let op = tier.open_resid(&trace, &seed);
            sites.insert(op.resid.product.index);
            streams.insert(op.resid.dst.index as usize / (4 * D / B3_CHUNK));
        }
        assert_eq!((sites.len(), streams.len()), (2 * N_LAYERS, N_HC));
    }

    #[test]
    fn every_fault_is_refused_where_it_shows() {
        let tier = HcgTier::new();
        let pre = [manifest::LINK_HCG_ATTN_PRE, manifest::LINK_HCG_FFN_PRE, manifest::LINK_HCG_HEAD_PRE];
        for (fault, caught) in [
            (Fault::Ungated, &pre[..]),
            (Fault::UnscaledUp, &[manifest::LINK_HCG_UP]),
            (Fault::Unweighted, &pre[..]),
            (Fault::PlainResidual, &[0]),
            (Fault::SwappedStreams, &[0]),
        ] {
            for (link, (refused, n)) in outcomes(&tier, fault) {
                if caught.contains(&link) {
                    assert!(refused * 10 >= n * 9, "{fault:?} on link {link}: {refused} / {n}");
                } else {
                    assert_eq!(refused, 0, "{fault:?} on link {link}");
                }
            }
        }
    }

    #[test]
    fn openings_round_trip_and_fit() {
        let tier = HcgTier::new();
        let trace = tier.trace(&tokens(), 8, Fault::None);
        for seed in seeds().take(16) {
            let drawn: Vec<_> = (0..draw::POINTS).map(|i| tier.open_point(&trace, &seed, i)).collect();
            for (p, tok, link) in drawn {
                let op = Opening { response_txid: [0; 32], points: vec![p], prefix: Some(Default::default()), links: vec![(tok, link)], experts: vec![None], resid: None, roots: None };
                let b = op.encode();
                assert!(b.len() < MAX_BODY_LEN);
                assert_eq!(Opening::decode(&b), Some(op));
            }
            let op = tier.open_resid(&trace, &seed);
            assert_eq!(ResidOpening::decode(&op.encode()), Some(op));
        }
    }

    #[test]
    fn a_stream_weight_taken_from_another_chunk_is_refused() {
        let tier = HcgTier::new();
        let trace = tier.trace(&tokens(), 8, Fault::None);
        let (tc, cc, rc) = (tier.tier(), tier.chain_ctx(), response(&trace));
        for seed in seeds().take(8) {
            let mut op = tier.open_resid(&trace, &seed);
            let ResidAdd::Hcg(h) = &mut op.resid.add else { unreachable!() };
            h.inject = h.o.clone();
            assert!(verify_resid_opening(&tc, &cc, &rc, &seed, &op).is_err());
            let mut op = tier.open_resid(&trace, &seed);
            let ResidAdd::Hcg(h) = &mut op.resid.add else { unreachable!() };
            h.shexp_gate = Some(Default::default());
            assert_eq!(verify_resid_opening(&tc, &cc, &rc, &seed, &op), Err(Fail::Shape));
        }
    }

    #[test]
    fn the_prefix_binds_the_first_mix_input_to_the_token() {
        let tier = HcgTier::new();
        let txid = [7u8; 32];
        let ctx = tier.prefix_ctx(0);
        let n = prefix::PREFIX_LEN as u64;
        let toks: Vec<u32> = (0..n + 4).map(|t| if t < n { prefix::expected_token(&ctx, &txid, t).unwrap() } else { 9 }).collect();
        let check = |toks: &[u32]| {
            let trace = tier.trace(toks, toks.len() as u32, Fault::None);
            seeds().take(24).map(|s| chain::verify_chain_prefix_point(&tier.tier(), &tier.chain_ctx(), &ctx, &response(&trace), &s, &txid, &tier.open_prefix(&trace, &s, 0))).collect::<Vec<_>>()
        };
        assert!(check(&toks).iter().all(|r| r.is_ok()));
        let other: Vec<u32> = toks.iter().map(|t| (t + 1) % VOCAB as u32).collect();
        assert!(check(&other).iter().all(|r| r.is_err()));
    }

    #[test]
    fn the_descriptor_round_trips() {
        let tier = HcgTier::new();
        let Chain::Layer(ll) = tier.entry(LAYERS).chain else { unreachable!() };
        let e = &tier.entries[LAYERS].1;
        assert_eq!(Entry::parse(e).unwrap().0.chain, Chain::Layer(ll));
        assert!(Entry::parse(&e[..e.len() - 1]).is_none());
    }
}
