//! Model manifest entries.

use crate::merkle::{self, Hash};

pub const ROLE_PRODUCT: u8 = 0;
pub const ROLE_BIAS: u8 = 1;
pub const ROLE_OUTPUT: u8 = 2;
/// Token embedding table: `m` rows of `k` values.
pub const ROLE_EMBD: u8 = 3;
/// Layer-0 input norm weights: `k` F32 values.
pub const ROLE_NORM: u8 = 4;
pub const FORM_NONE: u8 = 0;
pub const FORM_SPLIT: u8 = 1;
pub const FORM_PAIR_GATE: u8 = 2;
pub const FORM_PAIR_UP: u8 = 3;
pub const GLU_SWIGLU: u8 = 1;
pub const GLU_GEGLU: u8 = 2;
/// SwiGLU with the gate clamped above and the up clamped on both sides at `SWIGLU_CLAMP_LIMIT`.
pub const GLU_SWIGLU_CLAMP: u8 = 7;
pub const SWIGLU_CLAMP_LIMIT: f64 = 10.0;
/// `beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb)` with `beta = SITU_BETA`, `lb = SITU_LINEAR_BETA`.
pub const GLU_SITU: u8 = 8;
/// `min(silu(g), L) * clamp(u, -L, L)`, the limit `L = op - GLU_SWIGLU_LIMIT_BASE` (1 to 15).
pub const GLU_SWIGLU_LIMIT_BASE: u8 = 16;

/// The limit of a `GLU_SWIGLU_LIMIT_BASE` op, `None` for any other op.
pub fn swiglu_limit(op: u8) -> Option<f64> {
    (op > GLU_SWIGLU_LIMIT_BASE && op < GLU_SWIGLU_LIMIT_BASE + 16).then(|| (op - GLU_SWIGLU_LIMIT_BASE) as f64)
}
pub const SITU_BETA: f64 = 4.0;
pub const SITU_LINEAR_BETA: f64 = 25.0;
pub const NONE: u32 = u32::MAX;
pub const ROLE_LAYER: u8 = 5;
/// F32 router weights: `m` rows (experts) of `k` values.
pub const ROLE_ROUTER: u8 = 6;
/// One product per head: `n_exp` heads of `m` rows of `k` weights, head `h` reads input slice `h`.
pub const ROLE_HEADS: u8 = 7;
/// A matrix a check reads whole (no committed product leaves).
pub const ROLE_MATRIX: u8 = 10;

pub const LINK_NONE: u8 = 0;
pub const LINK_ATTN_IN: u8 = 1;
pub const LINK_FFN_IN: u8 = 2;
pub const LINK_GLU: u8 = 3;
pub const LINK_HEAD: u8 = 4;
pub const LINK_DIRECT: u8 = 5;
/// Per-head input: head `h` reads `[h * stride, h * stride + k)` of the source output, `stride` = source rows / heads.
pub const LINK_HEAD_SLICE: u8 = 6;
/// Input of a hyper-connection mix product: the layer's input streams, normed without weight.
pub const LINK_HC_ATTN_IN: u8 = 16;
/// Input of the FFN mix product: the streams after the attention half.
pub const LINK_HC_FFN_IN: u8 = 17;
/// First input of the attention half: `rms_norm(sum pre_i R_i) * norm`, `src` = the mix product.
pub const LINK_HC_ATTN_PRE: u8 = 18;
/// First input of the FFN half, as [`LINK_HC_ATTN_PRE`].
pub const LINK_HC_FFN_PRE: u8 = 19;
/// Input `rms_norm(y) * norm` with `y` the output of product `src` at the same position.
pub const LINK_NORMED: u8 = 20;
/// Head input `rms_norm(mean_s R_s) * norm` over the streams of the last layer; `src` = stream count.
pub const LINK_HC_HEAD: u8 = 21;
/// Input of the n-gram lookup product: the table rows the position's n-gram hashes to.
pub const LINK_ENGRAM: u8 = 22;
/// Attention input `src` (0 = query, 1 = key, 2 = value) of a block-residual layer: the mix of
/// its earlier block outputs and its input, through the pass controller when it has one, normed.
pub const LINK_MIX_ATTN: u8 = 23;
/// FFN input of a block-residual layer, as [`LINK_MIX_ATTN`].
pub const LINK_MIX_FFN: u8 = 24;
/// Input of the down product of pass controller `src` (0..4): the mixed layer input and the
/// message of the previous pass, each RMS-normalized without weight, concatenated.
pub const LINK_LOOP_CTRL: u8 = 25;
/// Head input of a block-residual model: the mix of the last blocks and the last layer output
/// with the output query `src`, normed.
pub const LINK_MIX_HEAD: u8 = 26;
/// Input `y[h * d + j] * sigmoid(g[h])`: `y` the output of the per-head product `src` (`d` rows per
/// head), `g` the output of the gate product `norm` (one value per head), at the same position.
pub const LINK_HEAD_GATED: u8 = 27;
/// Head input `rms_norm(sum pre_i R_i) * norm` of a single-pass hyper-connection model: `R` the
/// streams of the last layer, `pre` from its FFN mix, product `src`.
pub const LINK_HC_HEAD_PRE: u8 = 28;

/// Input of the down product of a gated hyper-connection half: the streams, each RMS-normed, times
/// the stream norm weights `norm`.
pub const LINK_HCG_ATTN_IN: u8 = 29;
pub const LINK_HCG_FFN_IN: u8 = 30;
/// The same for the output mix, over the streams of the last layer.
pub const LINK_HCG_HEAD_IN: u8 = 31;
/// Input of an up product: `silu(y / n)` with `y` the first outputs of the down product `src`, `n` =
/// the field `norm`, the stream count.
pub const LINK_HCG_UP: u8 = 32;
/// First input of a half: the mean over the streams of the normed stream times the sigmoid of its
/// gate, the output of the up product `src`.
pub const LINK_HCG_ATTN_PRE: u8 = 33;
pub const LINK_HCG_FFN_PRE: u8 = 34;
pub const LINK_HCG_HEAD_PRE: u8 = 35;

const TAG_NONE: u8 = 0;
const TAG_PRODUCT: u8 = 1;
const TAG_LAYER: u8 = 2;
const TAG_MOE_LAYER: u8 = 3;
const TAG_ATTN_LAYER: u8 = 4;
const TAG_ATTN_MOE_LAYER: u8 = 5;
const TAG_RECUR_LAYER: u8 = 6;
const TAG_RECUR_MOE_LAYER: u8 = 7;
const TAG_MOEG_LAYER: u8 = 10;
const TAG_ATTN_MOEG_LAYER: u8 = 11;
const TAG_RECUR_MOEG_LAYER: u8 = 12;
/// A layer of hyper-connection streams, wrapping its residual links.
const TAG_HC: u8 = 14;
/// An attention layer restricted to the cells an indexer selects, wrapping its links.
const TAG_DSA: u8 = 15;
const DSA_FIELDS: usize = 12;
/// An attention layer reading compressed rows of blocks of tokens, wrapping its links.
const TAG_COMP: u8 = 16;
/// A layer whose input streams receive an n-gram table lookup first, wrapping its links.
const TAG_ENGRAM: u8 = 17;
const ENGRAM_HEAD: usize = 27;
/// Largest n-gram length and head count of an n-gram lookup.
pub const ENGRAM_MAX_GRAM: usize = 8;
pub const ENGRAM_MAX_COLS: usize = 64;
const COMP_FIELDS: usize = 28;
const HC_FIELDS: usize = 13;
/// A layer of single-pass hyper-connection streams: each half's input is mixed with the `pre` of
/// the mix before it (the FFN mix of the layer before for the attention half, the attention mix
/// of the layer for the FFN half).
const TAG_HC1: u8 = 18;
const HC1_FIELDS: usize = HC_FIELDS + 6;
/// A layer whose routed experts are gated by another function than the bias implies.
const TAG_GATING: u8 = 19;
/// An execution slot of a looped block-residual model, wrapping its links.
const TAG_LOOP: u8 = 20;
/// An attention layer with a relative-position bias, per-query sinks, clipped queries and keys and
/// convolved keys and values, wrapping its links.
const TAG_REL: u8 = 21;
pub const GATING_SQRT_SOFTPLUS: u32 = 4;
/// Softmax gating; the router reads the attention residual normed with the layer's router norm,
/// scaled by `1 / sqrt(dim)`.
pub const GATING_SOFTMAX_UNIT: u32 = 5;
/// Bits of `MoeLinks::gating` holding the gating function; above them, the expert group count
/// (bits 16-23) and the groups kept per token (bits 24-31), 0 = no groups.
pub const GATING_FUNC_MASK: u32 = 0xffff;

/// `gating` with routing limited to the best `n_used` of `n_groups` expert groups.
pub const fn gating_with_groups(gating: u32, n_groups: u32, n_used: u32) -> u32 {
    (gating & GATING_FUNC_MASK) | (n_groups & 0xff) << 16 | (n_used & 0xff) << 24
}

/// Expert groups and groups kept per token of `gating`.
pub const fn gating_groups(gating: u32) -> (u32, u32) {
    ((gating >> 16) & 0xff, gating >> 24)
}
const TAG_SPLIT_FFN: u8 = 22;
/// A layer of gated hyper-connection streams, wrapping its residual links.
const TAG_HCG: u8 = 23;
const HCG_FIELDS: usize = 7;
/// [`TAG_DSA`] with pools keyed by the mean of their members.
const TAG_QSA: u8 = 24;
const QSA_FIELDS: usize = 11;
/// [`TAG_ENGRAM`] with separate key and value products and a convolution.
const TAG_PLE: u8 = 25;
const PLE_FIELDS: usize = 8;
/// Fields of a split FFN descriptor.
pub const SPLIT_FFN_FIELDS: usize = 3;

/// Source of a product's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProductLink {
    pub layer: u32,
    pub link: u8,
    pub norm: u32,
    pub src: u32,
}

/// Residual additions of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerLinks {
    pub layer: u32,
    pub proj: u32,
    pub down: u32,
    pub post_attn: u32,
    pub post_ffn: u32,
    pub scale: u32,
    pub moe: Option<MoeLinks>,
    pub attn: Option<AttnLinks>,
    pub recur: Option<RecurLinks>,
    pub hc: Option<HcLinks>,
    pub hcg: Option<HcgLinks>,
    pub dsa: Option<DsaLinks>,
    pub comp: Option<CompLinks>,
    pub engram: Option<EngramLinks>,
    pub looped: Option<LoopLinks>,
    pub rel: Option<RelLinks>,
    /// Dense FFN and routed experts side by side, each normed before their sum.
    pub split: Option<SplitFfnLinks>,
}

/// Relative-position attention of a layer (no rotary embedding). The query of head `h` is
/// `clip(q_h * q_clip_h, qk_clip)`, the key `clip(conv(k), qk_clip)`, the value
/// `rms_norm(conv(v))`; the score of key `j` gets `bias_h(t, j) = (rel_bias . r_h)[dist] - sink_h`
/// with `r_h = clip(rel_h * rel_clip_h, rel_clip_t)`, `dist = t - j` below `extent` and `extent`
/// (a zero column) beyond; a zero sink logit joins the softmax. On full-attention layers
/// (`swa_window == 0`) the query and `r` are scaled by `tau(t) = 1 + alpha log(max(1, (t + 1) / floor))`.
/// `clip(x, c)` scales a row down to an L2 norm of at most `c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelLinks {
    /// Products of the relative projection, the per-head sink logit and the output gate.
    pub rel: u32,
    pub sink: u32,
    pub gate: u32,
    /// F32 entries of the query clip scale (`head_dim` per head), the relative clip scale
    /// (`n_rel` per head) and the bias table (`n_rel` per distance, `extent` distances).
    pub q_clip: u32,
    pub rel_clip: u32,
    pub rel_bias: u32,
    /// f32 bits of the L2 clip thresholds.
    pub qk_clip: u32,
    pub rel_clip_t: u32,
    pub n_rel: u32,
    pub extent: u32,
    /// `tau` floor and f32 bits of its alpha.
    pub log_floor: u32,
    pub log_alpha: u32,
    /// F32 entries of the key and value convolutions (`CONV_LEN` taps per channel).
    pub k_conv: u32,
    pub v_conv: u32,
    /// Products of the per-head input-dependent taps of the key and value convolutions; `NONE` =
    /// static taps only.
    pub k_dyn: u32,
    pub v_dyn: u32,
}

/// Fields of a relative-attention descriptor.
pub const REL_FIELDS: usize = 16;

impl RelLinks {
    pub fn fields(&self) -> [u32; REL_FIELDS] {
        [
            self.rel, self.sink, self.gate, self.q_clip, self.rel_clip, self.rel_bias, self.qk_clip, self.rel_clip_t, self.n_rel, self.extent,
            self.log_floor, self.log_alpha, self.k_conv, self.v_conv, self.k_dyn, self.v_dyn,
        ]
    }

    pub fn from_fields(f: [u32; REL_FIELDS]) -> Self {
        let [rel, sink, gate, q_clip, rel_clip, rel_bias, qk_clip, rel_clip_t, n_rel, extent, log_floor, log_alpha, k_conv, v_conv, k_dyn, v_dyn] = f;
        Self { rel, sink, gate, q_clip, rel_clip, rel_bias, qk_clip, rel_clip_t, n_rel, extent, log_floor, log_alpha, k_conv, v_conv, k_dyn, v_dyn }
    }

    /// `tau(t)`.
    pub fn tau(&self, t: u64) -> f64 {
        let x = ((t + 1) as f64 / self.log_floor.max(1) as f64).max(1.0);
        1.0 + f32::from_bits(self.log_alpha) as f64 * libm::log(x)
    }
}

/// Largest number of states a block-residual mix reads (earlier block outputs and the input).
pub const MIX_MAX: usize = 6;
/// Block state standing for the normed token embedding.
pub const STATE_EMBD: u32 = NONE - 1;
/// Pass controllers of a looped layer: query, key, value and FFN inputs.
pub const LOOP_CTRLS: usize = 4;

/// Execution slot of a looped block-residual model. Layer `layer` of the chain is the slot; its
/// weights are those of physical layer `phys`. States name the output (`Resid::Out` leaf) of a
/// slot, or [`STATE_EMBD`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopLinks {
    pub phys: u32,
    /// 0 for the first pass and the layers outside the loop.
    pub pass: u32,
    /// Slot executed just before, whose output is this slot's input; [`STATE_EMBD`] for the first.
    pub prev: u32,
    /// 1 = the layer opens a residual block: its input joins the blocks and its attention output
    /// starts the stream alone.
    pub block_start: u32,
    /// F32 entry of the attention mix queries and their count (1, or 3 for query, key and
    /// value); `NONE` = the input is used as is.
    pub attn_query: u32,
    pub n_attn_query: u32,
    /// F32 entry of the FFN mix query.
    pub ffn_query: u32,
    /// Earlier block outputs the attention mix reads, oldest first.
    pub n_blocks: u32,
    pub blocks: [u32; MIX_MAX],
    /// F32 entry of the message queries of the pass controllers; `NONE` = no controller.
    pub msg_query: u32,
    /// States of the previous pass the messages mix, oldest first, its output last.
    pub n_bank: u32,
    pub bank: [u32; MIX_MAX],
    /// Ranks of the down, gain and forget products of each controller.
    pub ctrl_down: [u32; LOOP_CTRLS],
    pub ctrl_gain: [u32; LOOP_CTRLS],
    pub ctrl_forget: [u32; LOOP_CTRLS],
    /// F32 entry of the token embedding norm, giving [`STATE_EMBD`].
    pub embd_norm: u32,
    /// F32 entry of the output mix query on the last slot executed; `NONE` elsewhere.
    pub out_query: u32,
    /// F32 entries of the causal convolutions on the attention and FFN outputs: `CONV_LEN` taps
    /// per channel.
    pub attn_conv: u32,
    pub ffn_conv: u32,
}

/// Taps of a block-residual output convolution.
pub const CONV_LEN: usize = 4;

/// Fields of a loop descriptor.
pub const LOOP_FIELDS: usize = 14 + 2 * MIX_MAX + 3 * LOOP_CTRLS;

impl LoopLinks {
    pub fn fields(&self) -> [u32; LOOP_FIELDS] {
        let mut f = [0u32; LOOP_FIELDS];
        f[..8].copy_from_slice(&[self.phys, self.pass, self.prev, self.block_start, self.attn_query, self.n_attn_query, self.ffn_query, self.n_blocks]);
        f[8..8 + MIX_MAX].copy_from_slice(&self.blocks);
        f[8 + MIX_MAX] = self.msg_query;
        f[9 + MIX_MAX] = self.n_bank;
        let b = 10 + MIX_MAX;
        f[b..b + MIX_MAX].copy_from_slice(&self.bank);
        let c = b + MIX_MAX;
        f[c..c + LOOP_CTRLS].copy_from_slice(&self.ctrl_down);
        f[c + LOOP_CTRLS..c + 2 * LOOP_CTRLS].copy_from_slice(&self.ctrl_gain);
        f[c + 2 * LOOP_CTRLS..c + 3 * LOOP_CTRLS].copy_from_slice(&self.ctrl_forget);
        f[c + 3 * LOOP_CTRLS] = self.embd_norm;
        f[c + 3 * LOOP_CTRLS + 1] = self.out_query;
        f[c + 3 * LOOP_CTRLS + 2] = self.attn_conv;
        f[c + 3 * LOOP_CTRLS + 3] = self.ffn_conv;
        f
    }

    pub fn from_fields(f: [u32; LOOP_FIELDS]) -> Option<Self> {
        let b = 10 + MIX_MAX;
        let c = b + MIX_MAX;
        let l = Self {
            phys: f[0],
            pass: f[1],
            prev: f[2],
            block_start: f[3],
            attn_query: f[4],
            n_attn_query: f[5],
            ffn_query: f[6],
            n_blocks: f[7],
            blocks: f[8..8 + MIX_MAX].try_into().unwrap(),
            msg_query: f[8 + MIX_MAX],
            n_bank: f[9 + MIX_MAX],
            bank: f[b..b + MIX_MAX].try_into().unwrap(),
            ctrl_down: f[c..c + LOOP_CTRLS].try_into().unwrap(),
            ctrl_gain: f[c + LOOP_CTRLS..c + 2 * LOOP_CTRLS].try_into().unwrap(),
            ctrl_forget: f[c + 2 * LOOP_CTRLS..c + 3 * LOOP_CTRLS].try_into().unwrap(),
            embd_norm: f[c + 3 * LOOP_CTRLS],
            out_query: f[c + 3 * LOOP_CTRLS + 1],
            attn_conv: f[c + 3 * LOOP_CTRLS + 2],
            ffn_conv: f[c + 3 * LOOP_CTRLS + 3],
        };
        let unused_none = |a: &[u32; MIX_MAX], n: u32| a[n as usize..].iter().all(|&v| v == NONE);
        let ok = l.block_start <= 1
            && matches!(l.n_attn_query, 0 | 1 | 3)
            && (l.attn_query == NONE) == (l.n_attn_query == 0)
            // the mix reads at most MIX_MAX states: the blocks and the input
            && (l.n_blocks as usize) < MIX_MAX
            && unused_none(&l.blocks, l.n_blocks)
            && (l.n_bank as usize) <= MIX_MAX
            && unused_none(&l.bank, l.n_bank)
            && (l.msg_query == NONE) == (l.n_bank == 0)
            && (l.msg_query == NONE) == (l.pass == 0)
            && [l.ctrl_down, l.ctrl_gain, l.ctrl_forget].iter().all(|r| r.iter().all(|&v| (v == NONE) == (l.msg_query == NONE)));
        ok.then_some(l)
    }

    /// States the FFN mix reads before its input: the attention blocks, plus this layer's input
    /// when it opens a block.
    pub fn ffn_blocks(&self) -> Vec<u32> {
        let mut v = self.blocks[..self.n_blocks as usize].to_vec();
        if self.block_start == 1 {
            v.push(self.prev);
        }
        v
    }
}

/// N-gram table lookup added to a layer's input streams: each token hashes itself and its
/// `n_gram - 1` predecessors (through the committed token map) into one table row per head, the
/// rows feed product `kv` (a key per stream and a value), and the value is added to each stream
/// gated by its key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramLinks {
    /// Module index (n-gram layers in order).
    pub module: u32,
    pub kv: u32,
    /// F32 entry of the per-stream gate weights.
    pub gate: u32,
    pub n_gram: u32,
    /// Heads per n-gram length: `(n_gram - 1) * n_head` rows per token.
    pub n_head: u32,
    pub head_dim: u32,
    /// Type and weight root of the table file, its chunk count.
    pub table_type: u32,
    pub table_root: [u8; 32],
    pub table_chunks: u64,
    /// Root of the token map (u32 per token, 32 B chunks) and its token count.
    pub map_root: [u8; 32],
    pub map_len: u32,
    /// Mapped id standing for a blocked token.
    pub pad: u32,
    /// Residual leaf of the streams after the lookup.
    pub out_leaf: u32,
    pub mult: [u64; ENGRAM_MAX_GRAM],
    pub primes: [u32; ENGRAM_MAX_COLS],
    pub offsets: [u32; ENGRAM_MAX_COLS],
    /// Lookup with its own key and value products and a causal convolution; there is no token map:
    /// `pad` is the end-of-sequence token, which hides the tokens before it.
    pub ple: Option<PleLinks>,
}

/// Rest of an n-gram lookup whose value also joins the streams through a dilated convolution.
/// Product `kv` of the [`EngramLinks`] gives one key per stream, `gate` is unused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleLinks {
    pub value: u32,
    /// Stream norm entries of the key, the streams and the convolution input.
    pub key_norm: u32,
    pub query_norm: u32,
    pub conv_norm: u32,
    /// Convolution entry: `conv_len` taps per channel, `dilation` positions apart.
    pub conv: u32,
    pub conv_len: u32,
    pub dilation: u32,
    /// Selection leaf holding the gate of each stream.
    pub gates: u32,
}

impl PleLinks {
    fn fields(&self) -> [u32; PLE_FIELDS] {
        [self.value, self.key_norm, self.query_norm, self.conv_norm, self.conv, self.conv_len, self.dilation, self.gates]
    }

    fn from_fields(f: [u32; PLE_FIELDS]) -> Option<Self> {
        let [value, key_norm, query_norm, conv_norm, conv, conv_len, dilation, gates] = f;
        ((1..=8).contains(&conv_len) && (1..=16).contains(&dilation)).then_some(Self { value, key_norm, query_norm, conv_norm, conv, conv_len, dilation, gates })
    }
}

impl EngramLinks {
    /// Heads (table rows) per token.
    pub fn n_cols(&self) -> usize {
        (self.n_gram as usize).saturating_sub(1) * self.n_head as usize
    }

    fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        for v in [self.module, self.kv, self.gate, self.n_gram, self.n_head, self.head_dim, self.table_type] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.table_root);
        b.extend_from_slice(&self.table_chunks.to_le_bytes());
        b.extend_from_slice(&self.map_root);
        for v in [self.map_len, self.pad, self.out_leaf] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for m in &self.mult[..self.n_gram as usize] {
            b.extend_from_slice(&m.to_le_bytes());
        }
        for v in self.primes[..self.n_cols()].iter().chain(&self.offsets[..self.n_cols()]) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    /// Parsed from `b`, and the bytes it takes.
    fn parse(b: &[u8]) -> Option<(Self, usize)> {
        let u = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
        let h = |o: usize| b.get(o..o + 32).map(|s| <[u8; 32]>::try_from(s).unwrap());
        let mut e = EngramLinks {
            module: u(0)?, kv: u(4)?, gate: u(8)?, n_gram: u(12)?, n_head: u(16)?, head_dim: u(20)?, table_type: u(24)?, table_root: h(28)?,
            table_chunks: u64::from_le_bytes(b.get(60..68)?.try_into().ok()?), map_root: h(68)?, map_len: u(100)?, pad: u(104)?, out_leaf: u(108)?,
            mult: [0; ENGRAM_MAX_GRAM], primes: [0; ENGRAM_MAX_COLS], offsets: [0; ENGRAM_MAX_COLS], ple: None,
        };
        let (g, c) = (e.n_gram as usize, e.n_cols());
        if !(2..=ENGRAM_MAX_GRAM).contains(&g) || c == 0 || c > ENGRAM_MAX_COLS {
            return None;
        }
        let mut o = 4 * ENGRAM_HEAD + 4;
        for m in e.mult.iter_mut().take(g) {
            *m = u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?);
            o += 8;
        }
        for i in 0..c {
            e.primes[i] = u(o + 4 * i)?;
            e.offsets[i] = u(o + 4 * (c + i))?;
        }
        Some((e, o + 8 * c))
    }
}

/// Compressed rows a layer attends: block `k` of `ratio` tokens pooled by the compressor products
/// of layer `src`, normed, and its indexer key appended; the rotary parts use the YaRN fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompLinks {
    pub src: u32,
    /// Compressed row leaf of the source layer.
    pub slot: u32,
    pub ratio: u32,
    /// Compressor value and gate products (gate `NONE` at ratio 1).
    pub kv: u32,
    pub gate: u32,
    pub norm: u32,
    /// Indexer key matrix (`ROLE_MATRIX`, `NONE` without an indexer key) and its norm.
    pub ik: u32,
    pub k_norm: u32,
    pub n_rot: u32,
    /// f32 bits.
    pub rope_base: u32,
    pub freq_scale: u32,
    pub ext_factor: u32,
    pub attn_factor: u32,
    pub beta_fast: u32,
    pub beta_slow: u32,
    pub n_ctx_orig: u32,
    pub eps: u32,
    /// Sink logits of the heads (f32 entry), the selection leaf the layer reads (`NONE` at ratio 0)
    /// and the rows it keeps.
    pub sinks: u32,
    pub sel: u32,
    pub n_top: u32,
    /// Values per compressed row (latent and indexer key).
    pub row_len: u32,
    /// Indexer query and head weight products of the layer computing the selection (`NONE` on a
    /// layer reading another layer's selection), and that layer.
    pub iq: u32,
    pub iw: u32,
    pub topk_src: u32,
    /// Candidate block leaf the selection is restricted to (`NONE` without one), the blocks it
    /// keeps, rows per block, and whether this layer picks them.
    pub cand: u32,
    pub cand_n: u32,
    pub cand_bs: u32,
    pub pick: u32,
}

impl CompLinks {
    fn fields(&self) -> [u32; COMP_FIELDS] {
        [
            self.src, self.slot, self.ratio, self.kv, self.gate, self.norm, self.ik, self.k_norm, self.n_rot, self.rope_base, self.freq_scale,
            self.ext_factor, self.attn_factor, self.beta_fast, self.beta_slow, self.n_ctx_orig, self.eps, self.sinks, self.sel, self.n_top, self.row_len,
            self.iq, self.iw, self.topk_src, self.cand, self.cand_n, self.cand_bs, self.pick,
        ]
    }

    fn from_fields(f: [u32; COMP_FIELDS]) -> Self {
        Self {
            src: f[0], slot: f[1], ratio: f[2], kv: f[3], gate: f[4], norm: f[5], ik: f[6], k_norm: f[7], n_rot: f[8], rope_base: f[9],
            freq_scale: f[10], ext_factor: f[11], attn_factor: f[12], beta_fast: f[13], beta_slow: f[14], n_ctx_orig: f[15], eps: f[16], sinks: f[17], sel: f[18], n_top: f[19], row_len: f[20],
            iq: f[21], iw: f[22], topk_src: f[23], cand: f[24], cand_n: f[25], cand_bs: f[26], pick: f[27],
        }
    }

    /// The YaRN scaling of the rotary parts.
    pub fn yarn(&self) -> crate::attn::Yarn {
        let f = |b: u32| f32::from_bits(b) as f64;
        crate::attn::Yarn {
            freq_scale: f(self.freq_scale),
            ext_factor: f(self.ext_factor),
            attn_factor: f(self.attn_factor),
            beta_fast: f(self.beta_fast),
            beta_slow: f(self.beta_slow),
            n_ctx_orig: self.n_ctx_orig,
        }
    }
}

/// Sparse attention of a layer: the query attends the cells of `n_top` pools of `kpool`
/// consecutive cells, chosen by an indexer, and the incomplete pool before it when `tail`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaLinks {
    /// Selection leaf of a position the layer reads (one per layer with a full indexer).
    pub sel: u32,
    pub kpool: u32,
    pub n_top: u32,
    pub tail: u32,
    /// Products of the indexer query, key, pool gate and head weights.
    pub iq: u32,
    pub ik: u32,
    pub ig: u32,
    pub w: u32,
    /// Entries of the key norm weight and bias and of the pool position bias.
    pub k_norm: u32,
    pub k_bias: u32,
    pub ape: u32,
    /// Key norm epsilon (f32 bits).
    pub k_eps: u32,
    /// Pools keyed by the plain mean of their members (no gate, head weight, bias nor pool bias).
    pub mean: Option<MeanPool>,
}

/// Norm and rotation of an indexer whose pool key is `rope(rms_norm(mean(k)) * k_norm)` at the
/// first member and whose query heads are `rope(rms_norm(q) * q_norm)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeanPool {
    pub q_norm: u32,
    pub n_rot: u32,
    /// f32 bits.
    pub rope_base: u32,
}

impl DsaLinks {
    fn fields(&self) -> [u32; DSA_FIELDS] {
        [self.sel, self.kpool, self.n_top, self.tail, self.iq, self.ik, self.ig, self.w, self.k_norm, self.k_bias, self.ape, self.k_eps]
    }

    fn from_fields(f: [u32; DSA_FIELDS]) -> Self {
        Self { sel: f[0], kpool: f[1], n_top: f[2], tail: f[3], iq: f[4], ik: f[5], ig: f[6], w: f[7], k_norm: f[8], k_bias: f[9], ape: f[10], k_eps: f[11], mean: None }
    }

    fn mean_fields(&self, m: &MeanPool) -> [u32; QSA_FIELDS] {
        [self.sel, self.kpool, self.n_top, self.tail, self.iq, self.ik, self.k_norm, self.k_eps, m.q_norm, m.n_rot, m.rope_base]
    }

    fn from_mean_fields(f: [u32; QSA_FIELDS]) -> Self {
        let [sel, kpool, n_top, tail, iq, ik, k_norm, k_eps, q_norm, n_rot, rope_base] = f;
        Self { sel, kpool, n_top, tail, iq, ik, ig: NONE, w: NONE, k_norm, k_bias: NONE, ape: NONE, k_eps, mean: Some(MeanPool { q_norm, n_rot, rope_base }) }
    }
}

/// Hyper-connection mix of a layer: `n_hc` residual streams combined by `pre`, `post`, `comb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcLinks {
    /// Ranks of the mix products of the attention and FFN halves.
    pub attn_fn: u32,
    pub ffn_fn: u32,
    /// The 3 scales of each half, f32 bits (too short to be committed by the weight root).
    pub attn_scale: [u32; 3],
    pub ffn_scale: [u32; 3],
    /// F32 entries of the `(2 + n_hc) * n_hc` biases of each half.
    pub attn_base: u32,
    pub ffn_base: u32,
    pub n_hc: u32,
    pub sinkhorn_iters: u32,
    /// f32 bits.
    pub eps: u32,
    /// Single pass (1): the mix whose `pre` the attention half reads is the FFN mix of the layer
    /// before, product `prev_fn` with its scales and bias entry (`NONE` at layer 0: stream 0).
    pub lag: u32,
    pub prev_fn: u32,
    pub prev_scale: [u32; 3],
    pub prev_base: u32,
}

impl HcLinks {
    /// The mix whose `pre` the input of half `attn` reads: product, scales and bias entry;
    /// `None` for the attention half of the first single-pass layer.
    pub fn pre_source(&self, attn: bool) -> Option<(u32, [u32; 3], u32)> {
        match (self.lag, attn) {
            (0, true) => Some((self.attn_fn, self.attn_scale, self.attn_base)),
            (0, false) => Some((self.ffn_fn, self.ffn_scale, self.ffn_base)),
            (_, true) => (self.prev_fn != NONE).then_some((self.prev_fn, self.prev_scale, self.prev_base)),
            (_, false) => Some((self.attn_fn, self.attn_scale, self.attn_base)),
        }
    }

    fn fields1(&self) -> [u32; HC1_FIELDS] {
        let mut f = [0u32; HC1_FIELDS];
        f[..HC_FIELDS].copy_from_slice(&self.fields());
        let p = self.prev_scale;
        f[HC_FIELDS..].copy_from_slice(&[self.prev_fn, p[0], p[1], p[2], self.prev_base, 0]);
        f
    }

    fn from_fields1(f: [u32; HC1_FIELDS]) -> Option<Self> {
        let base = Self::from_fields(f[..HC_FIELDS].try_into().unwrap());
        let x = &f[HC_FIELDS..];
        (x[5] == 0).then_some(Self { lag: 1, prev_fn: x[0], prev_scale: [x[1], x[2], x[3]], prev_base: x[4], ..base })
    }
    fn fields(&self) -> [u32; HC_FIELDS] {
        let (a, f) = (self.attn_scale, self.ffn_scale);
        [self.attn_fn, self.ffn_fn, a[0], a[1], a[2], f[0], f[1], f[2], self.attn_base, self.ffn_base, self.n_hc, self.sinkhorn_iters, self.eps]
    }

    fn from_fields(f: [u32; HC_FIELDS]) -> Self {
        Self {
            attn_fn: f[0],
            ffn_fn: f[1],
            attn_scale: [f[2], f[3], f[4]],
            ffn_scale: [f[5], f[6], f[7]],
            attn_base: f[8],
            ffn_base: f[9],
            n_hc: f[10],
            sinkhorn_iters: f[11],
            eps: f[12],
            lag: 0,
            prev_fn: NONE,
            prev_scale: [0; 3],
            prev_base: NONE,
        }
    }
}

/// Gated hyper-connection mixes of a layer: each half reads the gated mean of its `n_hc` normed
/// streams, and adds its output to stream `s` times `2 sigmoid(y[rank + s] / n_hc)`, `y` the output
/// of the down product (`rank` inputs of the up product, then one value per stream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcgLinks {
    pub n_hc: u32,
    /// Down and up products and stream norm entry of the attention half.
    pub attn_down: u32,
    pub attn_up: u32,
    pub attn_norm: u32,
    /// The same of the FFN half.
    pub ffn_down: u32,
    pub ffn_up: u32,
    pub ffn_norm: u32,
}

impl HcgLinks {
    fn fields(&self) -> [u32; HCG_FIELDS] {
        [self.n_hc, self.attn_down, self.attn_up, self.attn_norm, self.ffn_down, self.ffn_up, self.ffn_norm]
    }

    fn from_fields(f: [u32; HCG_FIELDS]) -> Self {
        let [n_hc, attn_down, attn_up, attn_norm, ffn_down, ffn_up, ffn_norm] = f;
        Self { n_hc, attn_down, attn_up, attn_norm, ffn_down, ffn_up, ffn_norm }
    }

    /// Down product, up product and norm entry of a half.
    pub fn half(&self, attn: bool) -> (u32, u32, u32) {
        if attn { (self.attn_down, self.attn_up, self.attn_norm) } else { (self.ffn_down, self.ffn_up, self.ffn_norm) }
    }
}

/// Norms of a layer whose dense FFN and routed experts run side by side: `l_out = (norm(norm(mlp)
/// post_mlp + norm(moe) post_moe) post_ffn + attn) scale`, each expert output scaled by its entry
/// of `exp_scale` before the routed sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitFfnLinks {
    pub post_mlp: u32,
    pub post_moe: u32,
    pub exp_scale: u32,
}

impl SplitFfnLinks {
    pub fn fields(&self) -> [u32; SPLIT_FFN_FIELDS] {
        [self.post_mlp, self.post_moe, self.exp_scale]
    }
}

/// Routed experts of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeLinks {
    pub down_exps: u32,
    pub router: u32,
    pub probs_bias: u32,
    /// f32 bits.
    pub w_scale: u32,
    pub ffn_norm: u32,
    /// Rank of the gate product of the routed experts, whose input is the router input.
    pub gate_exps: u32,
    /// F32 gate of the shared expert, whose output is scaled by its sigmoid; `NONE` = ungated.
    pub shexp_gate: u32,
    /// Expert gating function: 0 as the bias implies (sigmoid with a selection bias, softmax
    /// without), `GATING_SQRT_SOFTPLUS` or `GATING_SOFTMAX_UNIT` otherwise; expert groups above
    /// `GATING_FUNC_MASK`.
    pub gating: u32,
}

/// Attention of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnLinks {
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub q_norm: u32,
    pub k_norm: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub rope_kind: u32,
    pub n_rot: u32,
    /// f32 bits.
    pub rope_base: u32,
    /// f32 bits.
    pub kq_scale: u32,
    /// 0 = full attention.
    pub swa_window: u32,
    /// f32 bits; 0 = none.
    pub softcap: u32,
    /// Norm-role entry of the per-pair RoPE frequency divisors.
    pub rope_freqs: u32,
    /// 1 = unweighted RMS normalization of the value.
    pub v_norm: u32,
    /// 1 = each query head is followed by its output gate, the output scaled by its sigmoid.
    pub gated: u32,
    /// Rank of the layer among the attention layers.
    pub slot: u32,
    /// Latent width of a latent-cache layer (the cache row is the normed latent then the
    /// unrotated shared key part, the value its latent); 0 = per-head cache.
    pub mla_rank: u32,
    /// Per-head product giving the latent part of each query (latent-cache layers).
    pub absorb: u32,
    /// Product whose input is the attention output; NONE = the layer's output projection.
    pub out: u32,
}

/// Fields of an attention descriptor.
pub const ATTN_FIELDS: usize = 21;

impl AttnLinks {
    fn fields(&self) -> [u32; ATTN_FIELDS] {
        [
            self.q, self.k, self.v, self.q_norm, self.k_norm, self.n_head, self.n_head_kv, self.head_dim, self.rope_kind, self.n_rot,
            self.rope_base, self.kq_scale, self.swa_window, self.softcap, self.rope_freqs, self.v_norm, self.gated, self.slot, self.mla_rank, self.absorb, self.out,
        ]
    }

    fn from_fields(f: [u32; ATTN_FIELDS]) -> Self {
        let [q, k, v, q_norm, k_norm, n_head, n_head_kv, head_dim, rope_kind, n_rot, rope_base, kq_scale, swa_window, softcap, rope_freqs, v_norm, gated, slot, mla_rank, absorb, out] = f;
        Self { q, k, v, q_norm, k_norm, n_head, n_head_kv, head_dim, rope_kind, n_rot, rope_base, kq_scale, swa_window, softcap, rope_freqs, v_norm, gated, slot, mla_rank, absorb, out }
    }
}

/// Gated delta rule with one decay per head.
pub const RECUR_GDA: u32 = 0;
/// Gated delta rule with one decay per key dimension.
pub const RECUR_KDA: u32 = 1;
/// [`RECUR_KDA`] with the decay bounded below: `KDA_GATE_LOWER_BOUND * sigmoid(-a x)` instead of
/// `a * softplus(x)`.
pub const RECUR_KDA_BOUNDED: u32 = 2;
/// [`RECUR_KDA_BOUNDED`] with a positive decay scale: `KDA_GATE_LOWER_BOUND * sigmoid(a x)`.
pub const RECUR_KDA_BOUNDED_POS: u32 = 3;
/// [`RECUR_GDA`] with a sigmoid output gate and merged products: the gate rows follow the value
/// rows of one product, the decay rows the write strength rows of another.
pub const RECUR_GDA_PACKED: u32 = 4;
pub const KDA_GATE_LOWER_BOUND: f64 = -5.0;

/// Whether a recurrent kind is known.
pub fn recur_kind_known(kind: u32) -> bool {
    matches!(kind, RECUR_GDA | RECUR_KDA | RECUR_KDA_BOUNDED | RECUR_KDA_BOUNDED_POS | RECUR_GDA_PACKED)
}

/// Whether the output gate of a recurrent kind is a sigmoid, not a SiLU.
pub fn sigmoid_gate(kind: u32) -> bool {
    per_key_decay(kind) || kind == RECUR_GDA_PACKED
}

/// Whether a recurrent kind decays per key dimension, not per head.
pub fn per_key_decay(kind: u32) -> bool {
    matches!(kind, RECUR_KDA | RECUR_KDA_BOUNDED | RECUR_KDA_BOUNDED_POS)
}

/// Recurrent layer: inputs of the per-head delta rule and its gated output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurLinks {
    pub kind: u32,
    /// Rank of the layer among the recurrent layers.
    pub slot: u32,
    pub n_v_heads: u32,
    pub n_k_heads: u32,
    pub head_dim: u32,
    /// Products whose outputs feed the query, key and value convolutions (one shared product:
    /// query heads, then key heads, then value heads).
    pub q: u32,
    pub k: u32,
    pub v: u32,
    /// Norm-role entries of the convolution weights.
    pub conv_q: u32,
    pub conv_k: u32,
    pub conv_v: u32,
    pub beta: u32,
    /// Product whose output gives the decay before softplus, before its bias unless the product
    /// entry carries it.
    pub decay: u32,
    /// Norm-role entries of the decay bias, the decay scale and the output norm.
    pub dt: u32,
    pub a: u32,
    pub norm: u32,
    /// Product whose output gates the normed output.
    pub gate: u32,
    /// Positions between state checkpoints.
    pub interval: u32,
    pub conv_len: u32,
}

/// Where the values of a recurrent layer are in the outputs of its products, in values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurOutputs {
    /// Outputs of the products feeding the convolutions.
    pub qkv: u64,
    /// First gate value, and outputs of the gate product.
    pub gate: (u64, u64),
    pub beta: u64,
    /// First decay value, and outputs of the decay product.
    pub decay: (u64, u64),
}

/// Fields of a recurrent descriptor.
pub const RECUR_FIELDS: usize = 19;

impl RecurLinks {
    /// Output layout of the layer's products; `None` when a merged layer names separate products.
    pub fn outputs(&self) -> Option<RecurOutputs> {
        let (hd, nv, nk) = (self.head_dim as u64, self.n_v_heads as u64, self.n_k_heads as u64);
        let z = nv * hd;
        if self.kind == RECUR_GDA_PACKED {
            let qkv = (2 * nk + nv) * hd;
            let merged = self.q == self.k && self.k == self.v && self.v == self.gate && self.beta == self.decay;
            return merged.then_some(RecurOutputs { qkv: qkv + z, gate: (qkv, qkv + z), beta: 2 * nv, decay: (nv, 2 * nv) });
        }
        let kda = per_key_decay(self.kind);
        Some(RecurOutputs { qkv: if kda { z } else { (2 * nk + nv) * hd }, gate: (0, z), beta: nv, decay: (0, if kda { z } else { nv }) })
    }

    fn fields(&self) -> [u32; RECUR_FIELDS] {
        [
            self.kind, self.slot, self.n_v_heads, self.n_k_heads, self.head_dim, self.q, self.k, self.v, self.conv_q, self.conv_k,
            self.conv_v, self.beta, self.decay, self.dt, self.a, self.norm, self.gate, self.interval, self.conv_len,
        ]
    }

    fn from_fields(f: [u32; RECUR_FIELDS]) -> Self {
        let [kind, slot, n_v_heads, n_k_heads, head_dim, q, k, v, conv_q, conv_k, conv_v, beta, decay, dt, a, norm, gate, interval, conv_len] = f;
        Self { kind, slot, n_v_heads, n_k_heads, head_dim, q, k, v, conv_q, conv_k, conv_v, beta, decay, dt, a, norm, gate, interval, conv_len }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum Chain {
    None,
    Product(ProductLink),
    Layer(LayerLinks),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub name: String,
    pub wtype: u32,
    pub k: u64,
    pub m: u64,
    pub n_exp: u32,
    pub chunk_base: u64,
    pub n_bytes: u64,
    pub row_bytes: u32,
    pub role: u8,
    pub glu_op: u8,
    pub glu_form: u8,
    pub partner: u32,
    pub bias: u32,
    pub chain: Chain,
}

fn parse_chain(b: &[u8]) -> Option<(Chain, usize)> {
    let u32a = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
    match b.first() {
        None => None,
        Some(&TAG_NONE) => Some((Chain::None, 1)),
        Some(&TAG_ENGRAM) => {
            let (e, n) = EngramLinks::parse(b.get(1..)?)?;
            match parse_chain(b.get(1 + n..)?)? {
                (Chain::Layer(l), len) if l.engram.is_none() => Some((Chain::Layer(LayerLinks { engram: Some(e), ..l }), 1 + n + len)),
                _ => None,
            }
        }
        Some(&TAG_PLE) => {
            let mut f = [0u32; PLE_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let at = 1 + 4 * PLE_FIELDS;
            let (e, n) = EngramLinks::parse(b.get(at..)?)?;
            let e = EngramLinks { ple: Some(PleLinks::from_fields(f)?), ..e };
            match parse_chain(b.get(at + n..)?)? {
                (Chain::Layer(l), len) if l.engram.is_none() && l.hcg.is_some() && e.map_len == 0 && e.gate == NONE => Some((Chain::Layer(LayerLinks { engram: Some(e), ..l }), at + n + len)),
                _ => None,
            }
        }
        Some(&TAG_COMP) => {
            let mut f = [0u32; COMP_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * COMP_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.comp.is_none() && l.dsa.is_none() && l.hc.is_none() && l.attn.is_some() => {
                    Some((Chain::Layer(LayerLinks { comp: Some(CompLinks::from_fields(f)), ..l }), head + len))
                }
                _ => None,
            }
        }
        Some(&TAG_DSA) => {
            let mut f = [0u32; DSA_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * DSA_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.dsa.is_none() && l.hc.is_none() && l.attn.is_some() => {
                    Some((Chain::Layer(LayerLinks { dsa: Some(DsaLinks::from_fields(f)), ..l }), head + len))
                }
                _ => None,
            }
        }
        Some(&TAG_QSA) => {
            let mut f = [0u32; QSA_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * QSA_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.dsa.is_none() && l.hc.is_none() && l.hcg.is_none() && l.attn.is_some() => {
                    Some((Chain::Layer(LayerLinks { dsa: Some(DsaLinks::from_mean_fields(f)), ..l }), head + len))
                }
                _ => None,
            }
        }
        Some(&TAG_LOOP) => {
            let mut f = [0u32; LOOP_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * LOOP_FIELDS;
            let lp = LoopLinks::from_fields(f)?;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.looped.is_none() && l.hc.is_none() && l.engram.is_none() => {
                    Some((Chain::Layer(LayerLinks { looped: Some(lp), ..l }), head + len))
                }
                _ => None,
            }
        }
        Some(&TAG_REL) => {
            let mut f = [0u32; REL_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * REL_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.rel.is_none() && l.attn.is_some() && l.hc.is_none() => Some((Chain::Layer(LayerLinks { rel: Some(RelLinks::from_fields(f)), ..l }), head + len)),
                _ => None,
            }
        }
        Some(&TAG_SPLIT_FFN) => {
            let f = [u32a(1)?, u32a(5)?, u32a(9)?];
            let head = 1 + 4 * SPLIT_FFN_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.split.is_none() && l.moe.is_some() && l.hc.is_none() && l.looped.is_none() => {
                    Some((Chain::Layer(LayerLinks { split: Some(SplitFfnLinks { post_mlp: f[0], post_moe: f[1], exp_scale: f[2] }), ..l }), head + len))
                }
                _ => None,
            }
        }
        Some(&TAG_GATING) => {
            let g = u32a(1)?;
            let (f, (ng, nu)) = (g & GATING_FUNC_MASK, gating_groups(g));
            let groups_ok = (ng == 0 && nu == 0) || (ng >= 2 && (1..ng).contains(&nu));
            match parse_chain(b.get(5..)?)? {
                (Chain::Layer(l), len)
                    if g != 0
                        && groups_ok
                        && (f == 0 || f == GATING_SQRT_SOFTPLUS || (f == GATING_SOFTMAX_UNIT && l.moe.is_some_and(|m| m.probs_bias == NONE)))
                        && l.moe.is_some_and(|m| m.gating == 0) =>
                {
                    Some((Chain::Layer(LayerLinks { moe: l.moe.map(|m| MoeLinks { gating: g, ..m }), ..l }), 5 + len))
                }
                _ => None,
            }
        }
        Some(&TAG_HC1) => {
            let mut f = [0u32; HC1_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * HC1_FIELDS;
            let hc = HcLinks::from_fields1(f)?;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.hc.is_none() => Some((Chain::Layer(LayerLinks { hc: Some(hc), ..l }), head + len)),
                _ => None,
            }
        }
        Some(&TAG_HCG) => {
            let mut f = [0u32; HCG_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * HCG_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len)
                    if l.hcg.is_none() && l.hc.is_none() && l.looped.is_none() && l.engram.is_none() && l.post_attn == NONE && l.post_ffn == NONE && l.scale == NONE && (2..=16).contains(&f[0]) =>
                {
                    Some((Chain::Layer(LayerLinks { hcg: Some(HcgLinks::from_fields(f)), ..l }), head + len))
                }
                _ => None,
            }
        }
        Some(&TAG_HC) => {
            let mut f = [0u32; HC_FIELDS];
            for (i, v) in f.iter_mut().enumerate() {
                *v = u32a(1 + 4 * i)?;
            }
            let head = 1 + 4 * HC_FIELDS;
            match parse_chain(b.get(head..)?)? {
                (Chain::Layer(l), len) if l.hc.is_none() => Some((Chain::Layer(LayerLinks { hc: Some(HcLinks::from_fields(f)), ..l }), head + len)),
                _ => None,
            }
        }
        Some(&TAG_PRODUCT) => {
            let link = *b.get(5)?;
            Some((Chain::Product(ProductLink { layer: u32a(1)?, link, norm: u32a(6)?, src: u32a(10)? }), 14))
        }
        Some(
            &tag @ (TAG_LAYER | TAG_MOE_LAYER | TAG_ATTN_LAYER | TAG_ATTN_MOE_LAYER | TAG_RECUR_LAYER | TAG_RECUR_MOE_LAYER
            | TAG_MOEG_LAYER | TAG_ATTN_MOEG_LAYER | TAG_RECUR_MOEG_LAYER),
        ) => {
            let gated = matches!(tag, TAG_MOEG_LAYER | TAG_ATTN_MOEG_LAYER | TAG_RECUR_MOEG_LAYER);
            let moe = if gated || matches!(tag, TAG_MOE_LAYER | TAG_ATTN_MOE_LAYER | TAG_RECUR_MOE_LAYER) {
                let shexp_gate = if gated { u32a(49)? } else { NONE };
                if gated && shexp_gate == NONE {
                    return None;
                }
                Some(MoeLinks { down_exps: u32a(25)?, router: u32a(29)?, probs_bias: u32a(33)?, w_scale: u32a(37)?, ffn_norm: u32a(41)?, gate_exps: u32a(45)?, shexp_gate, gating: 0 })
            } else {
                None
            };
            let base = match (moe.is_some(), gated) {
                (_, true) => 53,
                (true, false) => 49,
                (false, false) => 25,
            };
            let attn = if matches!(tag, TAG_ATTN_LAYER | TAG_ATTN_MOE_LAYER | TAG_ATTN_MOEG_LAYER) {
                let mut f = [0u32; ATTN_FIELDS];
                for (i, v) in f.iter_mut().enumerate() {
                    *v = u32a(base + 4 * i)?;
                }
                Some(AttnLinks::from_fields(f))
            } else {
                None
            };
            let recur = if matches!(tag, TAG_RECUR_LAYER | TAG_RECUR_MOE_LAYER | TAG_RECUR_MOEG_LAYER) {
                let mut f = [0u32; RECUR_FIELDS];
                for (i, v) in f.iter_mut().enumerate() {
                    *v = u32a(base + 4 * i)?;
                }
                Some(RecurLinks::from_fields(f))
            } else {
                None
            };
            Some((
                Chain::Layer(LayerLinks {
                    layer: u32a(1)?,
                    proj: u32a(5)?,
                    down: u32a(9)?,
                    post_attn: u32a(13)?,
                    post_ffn: u32a(17)?,
                    scale: u32a(21)?,
                    moe,
                    attn,
                    recur,
                    hc: None, hcg: None,
                    dsa: None, comp: None, engram: None, looped: None, rel: None, split: None,
                }),
                base + if attn.is_some() { 4 * ATTN_FIELDS } else { 0 } + if recur.is_some() { 4 * RECUR_FIELDS } else { 0 },
            ))
        }
        _ => None,
    }
}

/// Serialized chain extension of an entry.
pub fn chain_bytes(c: &Chain) -> Vec<u8> {
    let mut b = Vec::new();
    match c {
        Chain::None => b.push(TAG_NONE),
        Chain::Product(p) => {
            b.push(TAG_PRODUCT);
            b.extend_from_slice(&p.layer.to_le_bytes());
            b.push(p.link);
            b.extend_from_slice(&p.norm.to_le_bytes());
            b.extend_from_slice(&p.src.to_le_bytes());
        }
        Chain::Layer(l) if l.looped.is_some() => {
            b.push(TAG_LOOP);
            for v in l.looped.unwrap().fields() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { looped: None, ..*l })));
        }
        Chain::Layer(l) if l.rel.is_some() => {
            b.push(TAG_REL);
            for v in l.rel.unwrap().fields() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { rel: None, ..*l })));
        }
        Chain::Layer(l) if l.split.is_some() => {
            b.push(TAG_SPLIT_FFN);
            for v in l.split.unwrap().fields() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { split: None, ..*l })));
        }
        Chain::Layer(l) if l.moe.is_some_and(|m| m.gating != 0) => {
            b.push(TAG_GATING);
            b.extend_from_slice(&l.moe.unwrap().gating.to_le_bytes());
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { moe: l.moe.map(|m| MoeLinks { gating: 0, ..m }), ..*l })));
        }
        Chain::Layer(l) if l.engram.is_some() => {
            let e = l.engram.unwrap();
            match &e.ple {
                Some(p) => {
                    b.push(TAG_PLE);
                    p.fields().iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
                }
                None => b.push(TAG_ENGRAM),
            }
            b.extend_from_slice(&e.bytes());
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { engram: None, ..*l })));
        }
        Chain::Layer(l) if l.hcg.is_some() => {
            b.push(TAG_HCG);
            for v in l.hcg.unwrap().fields() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { hcg: None, ..*l })));
        }
        Chain::Layer(l) if l.hc.is_some_and(|h| h.lag != 0) => {
            b.push(TAG_HC1);
            for v in l.hc.unwrap().fields1() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { hc: None, ..*l })));
        }
        Chain::Layer(l) if l.hc.is_some() => {
            b.push(TAG_HC);
            for v in l.hc.unwrap().fields() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { hc: None, ..*l })));
        }
        Chain::Layer(l) if l.dsa.is_some() => {
            let d = l.dsa.unwrap();
            let fields = match &d.mean {
                Some(m) => (TAG_QSA, d.mean_fields(m).to_vec()),
                None => (TAG_DSA, d.fields().to_vec()),
            };
            b.push(fields.0);
            for v in fields.1 {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { dsa: None, comp: None, engram: None, ..*l })));
        }
        Chain::Layer(l) if l.comp.is_some() => {
            b.push(TAG_COMP);
            for v in l.comp.unwrap().fields() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&chain_bytes(&Chain::Layer(LayerLinks { comp: None, engram: None, ..*l })));
        }
        Chain::Layer(l) => {
            let gated = l.moe.is_some_and(|m| m.shexp_gate != NONE);
            b.push(match (l.moe.is_some(), gated, l.attn.is_some(), l.recur.is_some()) {
                (false, _, false, false) => TAG_LAYER,
                (true, false, false, false) => TAG_MOE_LAYER,
                (true, true, false, false) => TAG_MOEG_LAYER,
                (false, _, true, _) => TAG_ATTN_LAYER,
                (true, false, true, _) => TAG_ATTN_MOE_LAYER,
                (true, true, true, _) => TAG_ATTN_MOEG_LAYER,
                (false, _, false, true) => TAG_RECUR_LAYER,
                (true, false, false, true) => TAG_RECUR_MOE_LAYER,
                (true, true, false, true) => TAG_RECUR_MOEG_LAYER,
            });
            for v in [l.layer, l.proj, l.down, l.post_attn, l.post_ffn, l.scale] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            if let Some(m) = l.moe {
                for v in [m.down_exps, m.router, m.probs_bias, m.w_scale, m.ffn_norm, m.gate_exps] {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                if m.shexp_gate != NONE {
                    b.extend_from_slice(&m.shexp_gate.to_le_bytes());
                }
            }
            if let Some(a) = l.attn {
                for v in a.fields() {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            } else if let Some(r) = l.recur {
                for v in r.fields() {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    b
}

impl Entry {
    /// Parse one whole serialized entry (`b` holds exactly one entry); returns the entry and its
    /// byte length. A stage-1 entry has no chain extension.
    pub fn parse(b: &[u8]) -> Option<(Entry, usize)> {
        let (mut e, len) = Self::parse_base(b)?;
        if len == b.len() {
            return Some((e, len));
        }
        let (c, n) = parse_chain(&b[len..])?;
        e.chain = c;
        Some((e, len + n))
    }

    /// Parse the entry at the start of `b` inside a manifest file; `chain` = the file carries a
    /// chain extension after every entry.
    pub fn parse_in_file(b: &[u8], chain: bool) -> Option<(Entry, usize)> {
        let (mut e, len) = Self::parse_base(b)?;
        if !chain {
            return Some((e, len));
        }
        let (c, n) = parse_chain(&b[len..])?;
        e.chain = c;
        Some((e, len + n))
    }

    fn parse_base(b: &[u8]) -> Option<(Entry, usize)> {
        let nl = u16::from_le_bytes(b.get(0..2)?.try_into().ok()?) as usize;
        let name = String::from_utf8(b.get(2..2 + nl)?.to_vec()).ok()?;
        let r = b.get(2 + nl..2 + nl + 55)?;
        let u32a = |o: usize| u32::from_le_bytes(r[o..o + 4].try_into().unwrap());
        let u64a = |o: usize| u64::from_le_bytes(r[o..o + 8].try_into().unwrap());
        let e = Entry {
            name,
            wtype: u32a(0),
            k: u64a(4),
            m: u64a(12),
            n_exp: u32a(20),
            chunk_base: u64a(24),
            n_bytes: u64a(32),
            row_bytes: u32a(40),
            role: r[44],
            glu_op: r[45],
            glu_form: r[46],
            partner: u32a(47),
            bias: u32a(51),
            chain: Chain::None,
        };
        Some((e, 2 + nl + 55))
    }

    pub fn leaf(bytes: &[u8]) -> Hash {
        *blake3::hash(bytes).as_bytes()
    }

    /// Chunk range covering a weight row, and the row offset in its first chunk.
    pub fn row_chunks(&self, exp: u64, row: u64) -> Option<(u64, u64, usize)> {
        if row >= self.m || exp >= self.n_exp as u64 {
            return None;
        }
        let start = (exp * self.m + row) * self.row_bytes as u64;
        let end = start + self.row_bytes as u64;
        if end > self.n_bytes / 32 * 32 {
            return None;
        }
        Some((self.chunk_base + start / 32, self.chunk_base + (end - 1) / 32, (start % 32) as usize))
    }
}

/// Inclusion of an entry in the manifest.
pub fn verify_entry(m_t: &Hash, n_entries: u64, index: u64, entry_bytes: &[u8], path: &[Hash]) -> bool {
    merkle::rt_verify_leaf(m_t, n_entries, index, &Entry::leaf(entry_bytes), path)
}

/// Entries with their serialized bytes, and the product count.
pub type Manifest = (Vec<(Entry, Vec<u8>)>, u32);

/// Entries of a serialized manifest and its product count. `KXMANIF2` carries a chain
/// extension after every entry.
pub fn read_file(data: &[u8]) -> Option<Manifest> {
    let chain = match data.get(0..8)? {
        b"KXMANIF1" => false,
        b"KXMANIF2" => true,
        _ => return None,
    };
    let n = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let n_products = u32::from_le_bytes(data[12..16].try_into().ok()?);
    let mut o = 16;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let (e, len) = Entry::parse_in_file(&data[o..], chain)?;
        out.push((e, data[o..o + len].to_vec()));
        o += len;
    }
    Some((out, n_products))
}

#[cfg(test)]
mod tests {
    #[test]
    fn swiglu_limit_reads_its_op() {
        assert_eq!(swiglu_limit(GLU_SWIGLU_LIMIT_BASE + 4), Some(4.0));
        assert_eq!(swiglu_limit(GLU_SWIGLU_LIMIT_BASE + 7), Some(7.0));
        for op in [0, GLU_SWIGLU, GLU_GEGLU, GLU_SWIGLU_CLAMP, GLU_SITU, GLU_SWIGLU_LIMIT_BASE, GLU_SWIGLU_LIMIT_BASE + 16] {
            assert_eq!(swiglu_limit(op), None);
        }
    }

    #[test]
    fn a_gated_moe_layer_round_trips_and_ungated_layers_keep_their_bytes() {
        let moe = MoeLinks { down_exps: 1, router: 2, probs_bias: 3, w_scale: 1.5f32.to_bits(), ffn_norm: 4, gate_exps: 5, shexp_gate: NONE, gating: 0 };
        let l = LayerLinks { layer: 0, proj: 0, down: 1, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: Some(moe), attn: None, recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None };
        let plain = chain_bytes(&Chain::Layer(l));
        let gated = Chain::Layer(LayerLinks { moe: Some(MoeLinks { gating: GATING_SQRT_SOFTPLUS, ..moe }), ..l });
        let b = chain_bytes(&gated);
        assert_eq!(b[0], TAG_GATING);
        assert_eq!(&b[5..], &plain[..]);
        assert_eq!(parse_chain(&b), Some((gated, b.len())));
        let mut bad = b.clone();
        bad[1] = 7;
        assert_eq!(parse_chain(&bad), None);
    }

    use super::*;

    fn loop_slot(pass: u32) -> LoopLinks {
        let ctrl = |base: u32| if pass == 0 { [NONE; LOOP_CTRLS] } else { [base, base + 1, base + 2, base + 3] };
        let mut blocks = [NONE; MIX_MAX];
        blocks[..2].copy_from_slice(&[STATE_EMBD, 5]);
        let mut bank = [NONE; MIX_MAX];
        if pass > 0 {
            bank[..2].copy_from_slice(&[11, 17]);
        }
        LoopLinks {
            phys: 7,
            pass,
            prev: if pass == 0 { 6 } else { 24 },
            block_start: 0,
            attn_query: 40,
            n_attn_query: 1,
            ffn_query: 41,
            n_blocks: 2,
            blocks,
            msg_query: if pass == 0 { NONE } else { 42 },
            n_bank: if pass == 0 { 0 } else { 2 },
            bank,
            ctrl_down: ctrl(100),
            ctrl_gain: ctrl(200),
            ctrl_forget: ctrl(300),
            embd_norm: 43,
            out_query: NONE,
            attn_conv: 44,
            ffn_conv: 45,
        }
    }

    #[test]
    fn a_loop_slot_round_trips_around_a_gated_moe_layer() {
        let moe = MoeLinks { down_exps: 1, router: 2, probs_bias: 3, w_scale: 8f32.to_bits(), ffn_norm: 4, gate_exps: 5, shexp_gate: NONE, gating: 0 };
        let inner = LayerLinks { layer: 25, proj: 0, down: 1, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: Some(moe), attn: None, recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None };
        for pass in [0, 1] {
            let l = Chain::Layer(LayerLinks { looped: Some(loop_slot(pass)), ..inner });
            let b = chain_bytes(&l);
            assert_eq!(b[0], TAG_LOOP);
            assert_eq!(&b[1 + 4 * LOOP_FIELDS..], &chain_bytes(&Chain::Layer(inner))[..]);
            assert_eq!(parse_chain(&b), Some((l, b.len())));
        }
        assert_eq!(loop_slot(0).ffn_blocks(), vec![STATE_EMBD, 5]);
        assert_eq!(LoopLinks { block_start: 1, ..loop_slot(0) }.ffn_blocks(), vec![STATE_EMBD, 5, 6]);
    }

    #[test]
    fn grouped_gating_round_trips() {
        let moe = MoeLinks { down_exps: 1, router: 2, probs_bias: 3, w_scale: 2.5f32.to_bits(), ffn_norm: 4, gate_exps: 5, shexp_gate: NONE, gating: gating_with_groups(0, 8, 4) };
        let l = Chain::Layer(LayerLinks { layer: 3, proj: 0, down: 9, post_attn: 10, post_ffn: 11, scale: 0, moe: Some(moe), attn: None, recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        let b = chain_bytes(&l);
        assert_eq!(b[0], TAG_GATING);
        assert_eq!(parse_chain(&b), Some((l, b.len())));
        assert_eq!(gating_groups(moe.gating), (8, 4));
        for bad in [gating_with_groups(0, 8, 8), gating_with_groups(0, 8, 0), gating_with_groups(0, 1, 0), gating_with_groups(9, 8, 4)] {
            let l = Chain::Layer(LayerLinks { moe: Some(MoeLinks { gating: bad, ..moe }), ..match l { Chain::Layer(x) => x, _ => unreachable!() } });
            assert!(parse_chain(&chain_bytes(&l)).is_none(), "{bad:#x}");
        }
    }

    #[test]
    fn a_split_ffn_layer_round_trips_with_unit_gating() {
        let moe = MoeLinks { down_exps: 1, router: 2, probs_bias: NONE, w_scale: 1f32.to_bits(), ffn_norm: 4, gate_exps: 5, shexp_gate: NONE, gating: GATING_SOFTMAX_UNIT };
        let split = SplitFfnLinks { post_mlp: 6, post_moe: 7, exp_scale: 8 };
        let l = Chain::Layer(LayerLinks { layer: 3, proj: 0, down: 9, post_attn: 10, post_ffn: 11, scale: 0.5f32.to_bits(), moe: Some(moe), attn: None, recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: Some(split) });
        let b = chain_bytes(&l);
        assert_eq!((b[0], b[1 + 4 * SPLIT_FFN_FIELDS]), (TAG_SPLIT_FFN, TAG_GATING));
        assert_eq!(parse_chain(&b), Some((l, b.len())));
        // unit gating needs routed experts without a selection bias
        let biased = Chain::Layer(LayerLinks { moe: Some(MoeLinks { probs_bias: 3, ..moe }), split: None, ..match l { Chain::Layer(x) => x, _ => unreachable!() } });
        assert!(parse_chain(&chain_bytes(&biased)).is_none());
        // a split descriptor needs routed experts
        let mut no_moe = chain_bytes(&Chain::Layer(LayerLinks { moe: None, split: None, ..match l { Chain::Layer(x) => x, _ => unreachable!() } }));
        let mut head = vec![TAG_SPLIT_FFN];
        for v in split.fields() {
            head.extend_from_slice(&v.to_le_bytes());
        }
        head.append(&mut no_moe);
        assert!(parse_chain(&head).is_none());
    }

    #[test]
    fn inconsistent_loop_slots_are_rejected() {
        let ok = loop_slot(1).fields();
        assert!(LoopLinks::from_fields(ok).is_some());
        let bad = |f: &dyn Fn(&mut LoopLinks)| {
            let mut l = loop_slot(1);
            f(&mut l);
            LoopLinks::from_fields(l.fields()).is_none()
        };
        assert!(bad(&|l| l.block_start = 2));
        assert!(bad(&|l| l.n_attn_query = 2));
        assert!(bad(&|l| l.n_blocks = MIX_MAX as u32));
        assert!(bad(&|l| l.blocks[3] = 9));
        assert!(bad(&|l| l.msg_query = NONE));
        assert!(bad(&|l| l.ctrl_gain[2] = NONE));
        assert!(bad(&|l| l.pass = 0));
    }

    /// A built manifest with attention descriptors, at `KERYX_ATTN_MANIFEST` (skipped when unset):
    /// attention and recurrent slots follow the layer order and the root matches `KERYX_ATTN_MANIFEST_ROOT`.
    #[test]
    fn built_attention_manifest_reads_back() {
        let (Ok(path), Ok(root)) = (std::env::var("KERYX_ATTN_MANIFEST"), std::env::var("KERYX_ATTN_MANIFEST_ROOT")) else { return };
        let data = std::fs::read(path).unwrap();
        let (entries, _) = read_file(&data).unwrap();
        let layers: Vec<&LayerLinks> = entries.iter().filter_map(|(e, _)| if let Chain::Layer(l) = &e.chain { Some(l) } else { None }).collect();
        let slots: Vec<u32> = layers.iter().filter_map(|l| l.attn.map(|a| a.slot)).collect();
        assert!(!slots.is_empty() && slots.iter().enumerate().all(|(i, &s)| s as usize == i));
        let recur: Vec<u32> = layers.iter().filter_map(|l| l.recur.map(|r| r.slot)).collect();
        assert!(recur.iter().enumerate().all(|(i, &s)| s as usize == i));
        assert!(layers.iter().all(|l| l.attn.is_none() || l.recur.is_none()));
        let leaves: Vec<crate::merkle::Hash> = entries.iter().map(|(_, b)| Entry::leaf(b)).collect();
        let m_t = crate::merkle::rt_range_proof(&leaves, 0, 1).0;
        let hex: String = m_t.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, root);
    }

    fn base_bytes(name: &str, role: u8) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(name.len() as u16).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&[0u8; 44]);
        b.extend_from_slice(&[role, 0, FORM_NONE]);
        b.extend_from_slice(&NONE.to_le_bytes());
        b.extend_from_slice(&NONE.to_le_bytes());
        b
    }

    #[test]
    fn stage1_entry_parses_without_chain() {
        let b = base_bytes("blk.0.attn_q.weight", ROLE_PRODUCT);
        let (e, len) = Entry::parse(&b).unwrap();
        assert_eq!((len, e.chain), (b.len(), Chain::None));
    }

    #[test]
    fn chain_extensions_round_trip() {
        let p = Chain::Product(ProductLink { layer: 3, link: LINK_FFN_IN, norm: 17, src: NONE });
        let l = Chain::Layer(LayerLinks { layer: 3, proj: 4, down: 9, post_attn: 20, post_ffn: 21, scale: NONE, moe: None, attn: None, recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        let moe = MoeLinks { down_exps: 12, router: 30, probs_bias: 31, w_scale: 2.446f32.to_bits(), ffn_norm: 29, gate_exps: 13, shexp_gate: NONE, gating: 0 };
        let lm = Chain::Layer(LayerLinks { layer: 4, proj: 5, down: 11, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: Some(moe), attn: None, recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        let attn = AttnLinks {
            q: 1, k: 2, v: 3, q_norm: NONE, k_norm: NONE, n_head: 32, n_head_kv: 2, head_dim: 128, rope_kind: 0, n_rot: 128,
            rope_base: 10_000f32.to_bits(), kq_scale: (1.0f32 / 128f32.sqrt()).to_bits(), swa_window: 0, softcap: 0, rope_freqs: NONE, v_norm: 0, gated: 0, slot: 0, mla_rank: 0, absorb: NONE, out: NONE,
        };
        let la = Chain::Layer(LayerLinks { layer: 5, proj: 6, down: 12, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: None, attn: Some(attn), recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        let lma = Chain::Layer(LayerLinks { layer: 6, proj: 7, down: 13, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: Some(moe), attn: Some(attn), recur: None, hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        assert_eq!(chain_bytes(&l).len(), 25);
        assert_eq!(chain_bytes(&lm).len(), 49);
        assert_eq!(chain_bytes(&la).len(), 25 + 84);
        assert_eq!(chain_bytes(&lma).len(), 49 + 84);
        let recur = RecurLinks {
            kind: RECUR_KDA, slot: 2, n_v_heads: 32, n_k_heads: 32, head_dim: 128, q: 40, k: 41, v: 42, conv_q: 300, conv_k: 301,
            conv_v: 302, beta: 43, decay: 44, dt: 303, a: 304, norm: 305, gate: 45, interval: 48, conv_len: 4,
        };
        let lr = Chain::Layer(LayerLinks { layer: 7, proj: 8, down: 14, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: None, attn: None, recur: Some(recur), hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        let lmr = Chain::Layer(LayerLinks { layer: 8, proj: 9, down: 15, post_attn: NONE, post_ffn: NONE, scale: NONE, moe: Some(moe), attn: None, recur: Some(recur), hc: None, hcg: None, dsa: None, comp: None, engram: None, looped: None, rel: None, split: None });
        assert_eq!(chain_bytes(&lr).len(), 25 + 76);
        assert_eq!(chain_bytes(&lmr).len(), 49 + 76);
        let gated = MoeLinks { probs_bias: NONE, w_scale: 1f32.to_bits(), shexp_gate: 44, ..moe };
        let lg = Chain::Layer(LayerLinks { moe: Some(gated), ..match lm { Chain::Layer(x) => x, _ => unreachable!() } });
        let lga = Chain::Layer(LayerLinks { moe: Some(gated), ..match lma { Chain::Layer(x) => x, _ => unreachable!() } });
        let lgr = Chain::Layer(LayerLinks { moe: Some(gated), ..match lmr { Chain::Layer(x) => x, _ => unreachable!() } });
        assert_eq!(chain_bytes(&lg).len(), 53);
        assert_eq!(chain_bytes(&lga).len(), 53 + 84);
        assert_eq!(chain_bytes(&lgr).len(), 53 + 76);
        assert_eq!(chain_bytes(&lm).len(), 49);
        let hc = HcLinks { attn_fn: 1, ffn_fn: 2, attn_scale: [3, 4, 5], ffn_scale: [6, 7, 8], attn_base: 9, ffn_base: 10, n_hc: 4, sinkhorn_iters: 20, eps: 1e-6f32.to_bits() , lag: 0, prev_fn: NONE, prev_scale: [0; 3], prev_base: NONE};
        let dsa = DsaLinks { sel: 3, kpool: 4, n_top: 512, tail: 0, iq: 50, ik: 51, ig: 52, w: 53, k_norm: 60, k_bias: 61, ape: 62, k_eps: 1e-6f32.to_bits(), mean: None };
        let inner = match lga { Chain::Layer(x) => x, _ => unreachable!() };
        let ld = Chain::Layer(LayerLinks { dsa: Some(dsa), ..inner });
        let lhd = Chain::Layer(LayerLinks { hc: Some(hc), hcg: None, dsa: Some(dsa), ..inner });
        assert_eq!(chain_bytes(&ld).len(), 1 + 4 * DSA_FIELDS + 53 + 84);
        assert_eq!(chain_bytes(&lhd).len(), 1 + 4 * HC_FIELDS + 1 + 4 * DSA_FIELDS + 53 + 84);
        let mut no_attn = vec![TAG_DSA];
        no_attn.extend((0..DSA_FIELDS).flat_map(|_| 0u32.to_le_bytes()));
        no_attn.extend_from_slice(&chain_bytes(&l));
        assert!(parse_chain(&no_attn).is_none());
        let comp = CompLinks {
            src: 2, slot: 0, ratio: 2, kv: 70, gate: 71, norm: 80, ik: 81, k_norm: 82, n_rot: 64, rope_base: 160_000f32.to_bits(), freq_scale: (1.0f32 / 16.0).to_bits(),
            ext_factor: 1f32.to_bits(), attn_factor: 0.78f32.to_bits(), beta_fast: 32f32.to_bits(), beta_slow: 1f32.to_bits(), n_ctx_orig: 65_536, eps: 1e-20f32.to_bits(),
            sinks: 83, sel: 0, n_top: 512, row_len: 640, iq: 90, iw: 91, topk_src: 2, cand: NONE, cand_n: 0, cand_bs: 0, pick: 0,
        };
        let lc = Chain::Layer(LayerLinks { comp: Some(comp), ..inner });
        let lhc = Chain::Layer(LayerLinks { hc: Some(hc), comp: Some(comp), ..inner });
        assert_eq!(chain_bytes(&lhc).len(), 1 + 4 * HC_FIELDS + 1 + 4 * COMP_FIELDS + 53 + 84);
        assert_eq!(CompLinks::from_fields(comp.fields()).yarn().n_ctx_orig, 65_536);
        for c in [Chain::None, p, l, lm, la, lma, lr, lmr, lg, lga, lgr, ld, lhd, lc, lhc] {
            let mut b = base_bytes("x", ROLE_PRODUCT);
            b.extend_from_slice(&chain_bytes(&c));
            let (e, len) = Entry::parse(&b).unwrap();
            assert_eq!((len, e.chain), (b.len(), c));
        }
        let mut bad = base_bytes("x", ROLE_PRODUCT);
        bad.push(13);
        assert!(Entry::parse(&bad).is_none());
        let mut ungated = base_bytes("x", ROLE_PRODUCT);
        let mut g = chain_bytes(&lg);
        g[49..53].copy_from_slice(&NONE.to_le_bytes());
        ungated.extend_from_slice(&g);
        assert!(Entry::parse(&ungated).is_none());
    }

    #[test]
    fn manifest2_file_reads_every_entry() {
        let link = Chain::Product(ProductLink { layer: 0, link: LINK_ATTN_IN, norm: 2, src: NONE });
        let mut f = b"KXMANIF2".to_vec();
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&1u32.to_le_bytes());
        let mut want = Vec::new();
        for (name, role, c) in [("blk.0.attn_q.weight", ROLE_PRODUCT, link), ("token_embd.weight", ROLE_EMBD, Chain::None), ("blk.0.attn_norm.weight", ROLE_NORM, Chain::None)] {
            let mut b = base_bytes(name, role);
            b.extend_from_slice(&chain_bytes(&c));
            f.extend_from_slice(&b);
            want.push((b, c));
        }
        let (entries, n_products) = read_file(&f).unwrap();
        assert_eq!(n_products, 1);
        for ((e, bytes), (wb, c)) in entries.iter().zip(&want) {
            assert_eq!((bytes, e.chain), (wb, *c));
        }
    }

    /// Cross-references of a deepseek41 manifest (`VI_DSV41_MANIFEST`): each descriptor field names
    /// an entry of the role and size the checks read.
    #[test]
    #[ignore]
    fn dsv41_manifest_from_env() {
        let path = std::env::var("VI_DSV41_MANIFEST").expect("VI_DSV41_MANIFEST");
        let (entries, n_products) = read_file(&std::fs::read(path).unwrap()).unwrap();
        let e = |i: u32| &entries[i as usize].0;
        let named = |i: u32, role: u8, suffix: &str| {
            assert_ne!(i, NONE, "{suffix}");
            let x = e(i);
            assert!(x.role == role && x.name.ends_with(suffix), "{} (role {}) is not {suffix}", x.name, x.role);
            x
        };
        let layers: Vec<LayerLinks> = entries.iter().filter_map(|(x, _)| if let Chain::Layer(l) = x.chain { Some(l) } else { None }).collect();
        let n_layers = layers.len() as u64;
        let n_sel = layers.iter().filter_map(|l| l.comp).flat_map(|c| [c.sel, c.cand]).filter(|&v| v != NONE).max().unwrap() as u64 + 1;
        let (mut n_comp, mut n_engram) = (0, 0);
        for (li, l) in layers.iter().enumerate() {
            let pre = |x: &str| format!("blk.{li}.{x}");
            assert_eq!(l.layer as usize, li);
            let moe = l.moe.unwrap();
            assert_eq!(moe.gating, GATING_SQRT_SOFTPLUS);
            assert!(matches!(e(moe.router).wtype, crate::quant::BF16) && e(moe.router).role == ROLE_ROUTER);
            named(l.proj, ROLE_PRODUCT, &pre("attn_output_b.weight"));
            let hc = l.hc.unwrap();
            assert_eq!(hc.lag, 1);
            named(hc.attn_fn, ROLE_PRODUCT, &pre("hc_attn_fn.weight"));
            named(hc.ffn_fn, ROLE_PRODUCT, &pre("hc_ffn_fn.weight"));
            if li == 0 {
                assert_eq!(hc.prev_fn, NONE);
            } else {
                assert_eq!(hc.prev_fn, layers[li - 1].hc.unwrap().ffn_fn);
                assert_eq!(hc.prev_base, layers[li - 1].hc.unwrap().ffn_base);
                assert_eq!(hc.prev_scale, layers[li - 1].hc.unwrap().ffn_scale);
            }
            let a = l.attn.unwrap();
            named(a.q, ROLE_PRODUCT, &pre("attn_q_b.weight"));
            named(a.k, ROLE_PRODUCT, &pre("attn_kv.weight"));
            named(a.k_norm, ROLE_NORM, &pre("attn_kv_a_norm.weight"));
            let out = named(a.out, ROLE_HEADS, &pre("attn_output_a.weight"));
            assert_eq!(out.k * out.n_exp as u64, a.n_head as u64 * a.head_dim as u64);
            assert_eq!(a.slot as usize, li);
            let c = l.comp.unwrap();
            assert_eq!(named(c.sinks, ROLE_NORM, &pre("attn_sinks.weight")).k, a.n_head as u64);
            if c.ratio == 0 {
                assert!(c.src == NONE && c.sel == NONE && c.n_top == 0);
            } else {
                let src = &layers[c.src as usize];
                let sc = src.comp.unwrap();
                assert!(c.src as usize <= li && sc.src == c.src && sc.slot == c.slot && sc.ratio == c.ratio);
                if c.src as usize == li {
                    n_comp += 1;
                    named(c.kv, ROLE_PRODUCT, &pre("attn_compressor_kv.weight"));
                    if c.ratio > 1 {
                        named(c.gate, ROLE_PRODUCT, &pre("attn_compressor_gate.weight"));
                    } else {
                        assert_eq!(c.gate, NONE);
                    }
                    named(c.norm, ROLE_NORM, &pre("attn_compressor_norm.weight"));
                    let ik = named(c.ik, ROLE_MATRIX, &pre("indexer.attn_k.weight"));
                    assert_eq!(ik.wtype, crate::quant::Q8_0);
                    assert_eq!(ik.k + named(c.k_norm, ROLE_NORM, &pre("indexer.k_norm.weight")).k, c.row_len as u64);
                } else {
                    assert!(c.kv == NONE && c.ik == NONE);
                }
                let t = &layers[c.topk_src as usize].comp.unwrap();
                assert!(c.topk_src as usize <= li && t.topk_src == c.topk_src && t.sel == c.sel && c.n_top > 0);
                if c.topk_src as usize == li {
                    named(c.iq, ROLE_PRODUCT, &pre("indexer.attn_q_b.weight"));
                    named(c.iw, ROLE_PRODUCT, &pre("indexer.proj.weight"));
                } else {
                    assert!(c.iq == NONE && c.iw == NONE && c.cand == NONE);
                }
                if c.cand != NONE {
                    assert!(c.cand_n > 0 && c.cand_bs > 0 && (c.pick == 1) == (li as u32 == layers.iter().position(|x| x.comp.is_some_and(|y| y.pick == 1)).unwrap() as u32));
                }
            }
            if let Some(g) = l.engram {
                assert_eq!(g.module, n_engram);
                named(g.kv, ROLE_PRODUCT, &pre("engram_kv.weight"));
                assert_eq!(named(g.gate, ROLE_NORM, &pre("engram_gate.weight")).k % hc.n_hc as u64, 0);
                assert_eq!(g.out_leaf as u64, crate::chain::engram_leaf(n_products as u64, n_layers, n_layers, n_sel, g.module as u64));
                assert!(g.primes[..g.n_cols()].iter().all(|&p| p > 1) && g.map_len > g.pad);
                n_engram += 1;
            }
        }
        for (x, _) in &entries {
            if let Chain::Product(p) = x.chain {
                if p.link == LINK_HC_ATTN_PRE {
                    let want = if p.layer == 0 { NONE } else { layers[p.layer as usize - 1].hc.unwrap().ffn_fn };
                    assert_eq!(p.src, want, "{}", x.name);
                }
                if p.link == LINK_HC_FFN_PRE {
                    assert_eq!(p.src, layers[p.layer as usize].hc.unwrap().attn_fn, "{}", x.name);
                }
            }
        }
        println!("{n_layers} layers, {n_products} products, {n_comp} compressed row sources, {n_sel} selection leaves, {n_engram} n-gram modules");
    }

    /// `VI_QWEN4_MANIFEST=<bin>`: every descriptor names entries of the right role, name and shape.
    #[test]
    #[ignore = "needs a manifest file"]
    fn qwen4_manifest_from_env() {
        let (entries, np) = read_file(&std::fs::read(std::env::var("VI_QWEN4_MANIFEST").unwrap()).unwrap()).unwrap();
        let at = |i: u32| &entries[i as usize].0;
        let layer_base = entries.iter().position(|(e, _)| e.role == ROLE_LAYER).unwrap() as u32;
        let layers: Vec<LayerLinks> = entries.iter().filter_map(|(e, _)| if let Chain::Layer(l) = e.chain { Some(l) } else { None }).collect();
        let (n_attn, n_ple) = (layers.iter().filter(|l| l.attn.is_some()).count() as u32, layers.iter().filter(|l| l.engram.is_some()).count() as u32);
        let last = layers.len() as u32 - 1;
        let named = |i: u32, l: u32, name: &str, role: u8| {
            let e = at(i);
            assert_eq!(e.name, format!("blk.{l}.{name}"));
            assert!(e.role == role || (role == ROLE_PRODUCT && l == last && e.role == ROLE_OUTPUT), "{} role {}", e.name, e.role);
            e
        };
        let ctx = crate::chain::ChainCtx {
            output_role_feed: false, recur_out_f16: true, n_sel: n_attn + n_ple, n_comp: 0, n_engram: n_ple, n_moe_out: 0, n_layers: layers.len() as u32, layer_base,
            embd_entry: np, eps: 1e-6, embd_scale: 1.0, trim_last: true, n_used: 8, n_attn, n_recur: layers.len() as u32 - n_attn,
            seq_heads: layers.iter().filter_map(|l| l.recur).map(|r| r.n_v_heads).max().unwrap(),
        };
        assert_eq!(at(np).role, ROLE_EMBD);
        let (mut attn, mut recur) = (0, 0);
        for (i, l) in (0u32..).zip(&layers) {
            assert_eq!(l.layer, i);
            assert!(l.hc.is_none());
            let (h, m) = (l.hcg.unwrap(), l.moe.unwrap());
            let dim = at(np).k;
            for (half, (down, up, norm)) in [("attn", h.half(true)), ("ffn", h.half(false))] {
                let (d, u) = (named(down, i, &format!("hc_{half}_down_inject.weight"), ROLE_PRODUCT), named(up, i, &format!("hc_{half}_up.weight"), ROLE_PRODUCT));
                assert_eq!((d.k, d.m, u.m), (h.n_hc as u64 * dim, u.k + h.n_hc as u64, d.k));
                assert_eq!(named(norm, i, &format!("hc_{half}_norm.weight"), ROLE_NORM).k, d.k);
            }
            named(l.down, i, "ffn_down_shexp.weight", ROLE_PRODUCT);
            named(m.down_exps, i, "ffn_down_exps.weight", ROLE_PRODUCT);
            named(m.gate_exps, i, "ffn_gate_exps.weight", ROLE_PRODUCT);
            assert_eq!((named(m.router, i, "ffn_gate_inp.weight", ROLE_ROUTER).k, named(m.shexp_gate, i, "ffn_gate_inp_shexp.weight", ROLE_ROUTER).m), (dim, 1));
            assert_eq!((m.probs_bias, m.gating, m.w_scale), (NONE, 0, 1f32.to_bits()));
            match (l.attn, l.recur) {
                (Some(a), None) => {
                    let d = l.dsa.unwrap();
                    let mean = d.mean.unwrap();
                    assert_eq!((a.slot, d.sel), (attn, attn));
                    attn += 1;
                    named(l.proj, i, "attn_output.weight", ROLE_PRODUCT);
                    for (x, n, role) in [
                        (a.q, "attn_q", ROLE_PRODUCT), (a.k, "attn_k", ROLE_PRODUCT), (a.v, "attn_v", ROLE_PRODUCT), (a.q_norm, "attn_q_norm", ROLE_NORM),
                        (a.k_norm, "attn_k_norm", ROLE_NORM), (d.iq, "indexer.q_proj", ROLE_PRODUCT), (d.ik, "indexer.k_proj", ROLE_PRODUCT),
                        (mean.q_norm, "indexer.q_norm", ROLE_NORM), (d.k_norm, "indexer.k_norm", ROLE_NORM),
                    ] {
                        named(x, i, &format!("{n}.weight"), role);
                    }
                }
                (None, Some(r)) => {
                    assert_eq!((r.kind, r.slot), (RECUR_GDA_PACKED, recur));
                    recur += 1;
                    named(l.proj, i, "ssm_out.weight", ROLE_PRODUCT);
                    for (x, n, role) in [
                        (r.q, "attn_qkv_gate.weight", ROLE_PRODUCT), (r.beta, "ssm_beta_alpha.weight", ROLE_PRODUCT), (r.conv_q, "ssm_conv1d.weight", ROLE_NORM),
                        (r.dt, "ssm_dt.bias", ROLE_NORM), (r.a, "ssm_a", ROLE_NORM), (r.norm, "ssm_norm.weight", ROLE_NORM),
                    ] {
                        named(x, i, n, role);
                    }
                }
                _ => panic!("layer {i}"),
            }
            if let Some(e) = l.engram {
                let p = e.ple.unwrap();
                assert_eq!((e.out_leaf as u64, p.gates), (crate::chain::engram_leaf(np as u64, ctx.n_layers as u64, ctx.n_layers as u64, ctx.n_sel as u64, e.module as u64), n_attn + e.module));
                let k = named(e.kv, i, "ple_key.weight", ROLE_PRODUCT);
                let v = named(p.value, i, "ple_value.weight", ROLE_PRODUCT);
                assert_eq!((k.k, v.k, k.m, v.m), (e.n_cols() as u64 * e.head_dim as u64, k.k, h.n_hc as u64 * dim, dim));
                for (x, n) in [(p.key_norm, "ple_norm_key"), (p.query_norm, "ple_norm_query"), (p.conv_norm, "ple_norm_conv"), (p.conv, "ple_conv1d")] {
                    let w = named(x, i, &format!("{n}.weight"), ROLE_NORM);
                    assert_eq!(w.k * w.m, if x == p.conv { p.conv_len as u64 * k.m } else { k.m });
                }
            }
        }
        for (e, _) in &entries[..np as usize] {
            let Chain::Product(pl) = e.chain else { panic!("{} has no link", e.name) };
            let l = layers[pl.layer as usize];
            let (h, l_in) = (l.hcg.unwrap(), e.name.rsplit_once(&format!("blk.{}.", pl.layer)).map(|x| x.1));
            match pl.link {
                LINK_HCG_ATTN_PRE | LINK_HCG_FFN_PRE => {
                    let (_, up, norm) = h.half(pl.link == LINK_HCG_ATTN_PRE);
                    assert_eq!((pl.src, pl.norm), (up, norm), "{}", e.name);
                    assert_eq!(pl.link == LINK_HCG_ATTN_PRE, !l_in.unwrap().starts_with("ffn_"), "{}", e.name);
                }
                LINK_HCG_UP => assert_eq!((at(pl.src).m, pl.norm), (if l_in.is_some() { e.k + 4 } else { e.k }, 4), "{}", e.name),
                LINK_HCG_HEAD_IN | LINK_HCG_HEAD_PRE => assert!(pl.layer == last && at(pl.norm).name == "output_hc_norm.weight"),
                LINK_HCG_ATTN_IN | LINK_HCG_FFN_IN | LINK_ENGRAM | LINK_GLU => {}
                LINK_NONE => assert!(l.proj == entries.iter().position(|x| x.0.name == e.name).unwrap() as u32),
                k => panic!("{}: link {k}", e.name),
            }
        }
        crate::support::check_manifest(&entries.iter().map(|e| e.0.clone()).collect::<Vec<_>>(), &ctx, 262_144).unwrap();
        println!("{} layers, {attn} attention, {recur} recurrent, {np} products", layers.len());
    }

    #[test]
    #[ignore]
    fn manifest2_files_from_env() {
        let dir = std::env::var("VI_MANIFEST_DIR").expect("VI_MANIFEST_DIR");
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "bin") {
                continue;
            }
            let data = std::fs::read(&path).unwrap();
            let (entries, n_products) = read_file(&data).unwrap();
            let leaves: Vec<Hash> = entries.iter().map(|(_, b)| Entry::leaf(b)).collect();
            let m_t = crate::merkle::rt_range_proof(&leaves, 0, 1).0;
            let links = entries.iter().filter(|(e, _)| matches!(e.chain, Chain::Product(_))).count();
            let layers = entries.iter().filter(|(e, _)| matches!(e.chain, Chain::Layer(_))).count();
            for (i, (e, b)) in entries.iter().enumerate() {
                let (p, len) = Entry::parse(b).unwrap();
                assert_eq!((&p, len), (e, b.len()));
                let path = crate::merkle::rt_range_proof(&leaves, i as u64, 1).1;
                assert!(verify_entry(&m_t, entries.len() as u64, i as u64, b, &path));
            }
            println!("{} entries {} products {} links {} layers {} M_T {}", path.display(), entries.len(), n_products, links, layers,
                m_t.iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
    }
}
