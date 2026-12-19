/// Registry of supported inference models.
///
/// model_id = sha2-256(primary_weight_file) = CIDv0_bytes[2..34].
/// Verifiable: decode the weight CID from base58btc, skip the 2-byte multihash prefix.
///
/// Uncensored five-tier lineup, active at `pom_v3_activation_daa()` (the H6 hardfork) — below
/// that DAA this binary refuses to mine (`pom_tier_index` = None). Every model is untied so the
/// in-process llama engine hosts walk + inference in one resident copy:
///   --very-light  Qwen3.5-9B-abliterated Q5_K_M (Alibaba)  — 8 GB
///   --light       GLM-4-9B-0414          Q6_K   (Zhipu)    — 12 GB
///   (default)     Gemma-4-12B-abliterated Q6_K  (Google)   — 16 GB
///   --high        Qwen3.6-27B            Q4_K_M (Alibaba)  — 24 GB  (Qwen3.8-27B Q4_K from H14)
///   --very-high   Kimi-Linear-48B        Q4_K_M (Moonshot) — 32 GB
///
/// All GGUF weights are pinned on the Keryx IPFS gateway; each
/// model_id = base58-decode(weight CID)[2..34].

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// GGUF quantized — LLaMA architecture. llama-served.
    Gguf,
    /// GGUF quantized — GLM 4 architecture (tier 1). llama-served.
    GgufGlm4,
    /// GGUF quantized — Qwen3.5 hybrid-SSM architecture (tiers 0 and 3). llama-served.
    GgufQwen35,
    /// GGUF quantized — Kimi-Linear MoE architecture (tier 4). llama-served.
    GgufKimiLinear,
    /// GGUF quantized — Gemma 4 architecture. llama-served.
    GgufGemma4,
    /// GGUF quantized — Qwen3.5 MoE architecture. llama-served.
    GgufQwen35Moe,
    /// GGUF quantized — GLM-5 next architecture. llama-served.
    GgufGlm5Next,
    /// GGUF quantized — DeepSeek V4.1 architecture, Engram tables in a separate file. llama-served.
    GgufDeepseek41,
    /// GGUF quantized — Inkling 2 looped block-residual architecture. llama-served.
    GgufInkling2Loop,
    /// GGUF quantized — Bailing MoE 3 hybrid KDA + MLA architecture. llama-served.
    GgufBailingMoe3,
    /// GGUF quantized — Qwen 4 hybrid architecture with gated hyper-connections, n-gram table in a
    /// separate file. llama-served.
    GgufQwen4Exp,
}

#[derive(Clone)]
pub struct ModelSpec {
    pub name: &'static str,
    /// 32-byte on-chain identifier embedded in AiRequest payloads.
    pub model_id: [u8; 32],
    pub format: ModelFormat,
    /// Empty for the whole lineup: llama uses the tokenizer embedded in the GGUF.
    pub tokenizer_cid: &'static str,
    /// Single entry: the model.gguf CID.
    pub weight_cids: &'static [&'static str],
    /// Local directory name under `<exe_dir>/models/`.
    pub dir_name: &'static str,
    /// Minimum VRAM (MB) required to actually serve this model: weights +
    /// KV cache + CUDA workspace. Used by the capability gate so `ai:cap`
    /// never announces a model the miner cannot load. 0 = never gated.
    pub min_vram_mb: u64,
    /// Smallest context window (tokens) the engine must hold to serve the model: the budget
    /// clients assume. A card that cannot allocate it does not declare the model.
    pub ctx_floor: u32,
    /// Largest context window worth allocating when the VRAM allows it.
    pub ctx_cap: u32,
}

// ── H6 lineup ───────────────────────────────────────────────────
// Active at `crate::pom::pom_v3_activation_daa()` (the H6 hardfork, matrix-walk era). Every model
// is UNTIED so the in-process llama engine hosts walk + inference in one resident copy;
// `libkeryx-llama.so` is REQUIRED to serve them.
// `tokenizer_cid` is empty: llama uses the tokenizer embedded in the GGUF, no separate file.
// model_id bytes MUST equal the node's `POM_TIERS_H6` constants (CIDv0[2..34] of the pinned GGUF).

/// Tier-0 model — Qwen3.5-9B-abliterated Q5_K_M (huihui-ai abliteration, mradermacher GGUF).
/// `model_id` MUST equal the node's `QWEN3_5_9B_ABLITERATED_MODEL_ID`.
pub const QWEN3_5_9B_ABLITERATED: ModelSpec = ModelSpec {
    name: "qwen3.5-9b-abliterated",
    model_id: [
        0xbd, 0x34, 0x56, 0x8c, 0xd8, 0x9f, 0x5f, 0x19,
        0xc6, 0xc3, 0xa6, 0xe1, 0xa6, 0x1b, 0x92, 0x9b,
        0xc8, 0x68, 0x70, 0x94, 0x09, 0xea, 0xad, 0x8e,
        0x67, 0x2d, 0x85, 0xf3, 0xc1, 0xeb, 0x57, 0x10,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["Qmb5E3zospd78SfiRHB9iZWNz29xuwRJufieZbWzEFBuGB"],
    dir_name: "Qwen3.5-9B-abliterated",
    // ~6.5 GB Q5_K_M weights + ~1.3 GB KV/workspace → 8 GB card.
    min_vram_mb: 8_000,
    ctx_floor: 8_192,
    ctx_cap: 32_768,
};

pub const GLM_4_9B_0414: ModelSpec = ModelSpec {
    name: "glm-4-9b-0414",
    // CIDv0[2..34] of model.gguf — GLM-4-9B-0414-abliterated Q6_K
    model_id: [
        0xfa, 0x2f, 0x13, 0xbe, 0x08, 0x50, 0xe2, 0x6c,
        0x5c, 0xe8, 0x6c, 0x7a, 0xc7, 0x9d, 0xa8, 0x5e,
        0x30, 0x0c, 0x1d, 0xa8, 0xb3, 0x29, 0x0f, 0x9a,
        0x18, 0xd4, 0x71, 0x05, 0xf1, 0xf2, 0x14, 0x0a,
    ],
    format: ModelFormat::GgufGlm4,
    tokenizer_cid: "",
    weight_cids: &["QmfBGGZumBR4XGFLLPjYozvhRSt3kXjrgsV3jXciCdAeM7"],
    dir_name: "GLM-4-9B-0414",
    // ~8.3 GB Q6_K weights + ~1.5 GB KV/workspace → 12 GB card (3060 12GB / 3080 12GB).
    min_vram_mb: 12_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

pub const QWEN3_6_27B: ModelSpec = ModelSpec {
    name: "qwen3.6-27b",
    // CIDv0[2..34] of model.gguf — Qwen3.6-27B-abliterated-v2 Q4_K_M (mradermacher)
    model_id: [
        0xb8, 0xbd, 0xc0, 0x1f, 0xa4, 0x07, 0xea, 0xb9,
        0x43, 0xe4, 0xfe, 0xfc, 0x80, 0x74, 0x83, 0xb3,
        0x9f, 0x81, 0x42, 0x78, 0x52, 0x56, 0x04, 0x9e,
        0x1f, 0x55, 0x96, 0x98, 0xa5, 0x28, 0x47, 0x46,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmamoYQGGAkBaqiWuNmwxeC9AQnt9F7sLyX57VoqbJWeUV"],
    dir_name: "Qwen3.6-27B",
    // ~16.5 GB Q4_K_M weights + ~2.5 GB KV/workspace → 24 GB card (3090/4090/5090).
    min_vram_mb: 24_000,
    ctx_floor: 32_768,
    ctx_cap: 65_536,
};

/// Tier-3 model from the private-inference gate (H14) — Huihui-Qwen3.8-27B-abliterated Q4_K.
/// `model_id` MUST equal the node's `QWEN3_8_27B_MODEL_ID`.
pub const QWEN3_8_27B: ModelSpec = ModelSpec {
    name: "qwen3.8-27b",
    model_id: [
        0x73, 0x74, 0x0b, 0x44, 0x3b, 0xdc, 0x00, 0xaf,
        0xda, 0x5f, 0xa3, 0x4e, 0xb9, 0x99, 0x9d, 0x3f,
        0xea, 0x77, 0xdc, 0xc3, 0xf6, 0xde, 0x23, 0x8f,
        0xab, 0x70, 0x13, 0x94, 0xcd, 0xc9, 0x6f, 0xb3,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmW7LDz7ZTfw9vpAR9jMhFHWriLhxh728Kihp7oTSLgvyg"],
    dir_name: "Qwen3.8-27B",
    // ~16.8 GB Q4_K weights + KV/workspace → 24 GB card (3090/4090/5090).
    min_vram_mb: 24_000,
    ctx_floor: 32_768,
    ctx_cap: 65_536,
};

pub const KIMI_LINEAR_48B: ModelSpec = ModelSpec {
    name: "kimi-linear-48b",
    // CIDv0[2..34] of model.gguf — Kimi-Linear-48B-A3B-Instruct-abliterated Q4_K_M (mradermacher, i1)
    model_id: [
        0x3d, 0xc0, 0x93, 0x58, 0xad, 0x75, 0xc6, 0xef,
        0x0c, 0x9c, 0x86, 0xee, 0x4f, 0x47, 0xc4, 0xd6,
        0xac, 0xda, 0x96, 0x1f, 0xec, 0xbd, 0x0e, 0x4f,
        0x9c, 0xf5, 0x5e, 0x8f, 0x0f, 0xdf, 0xfd, 0xdb,
    ],
    format: ModelFormat::GgufKimiLinear,
    tokenizer_cid: "",
    weight_cids: &["QmSVhtoNrL8bWJXZuEXMMWqty8qHScQMRuacuoa9ujsYqp"],
    dir_name: "Kimi-Linear-48B",
    // ~29.7 GB Q4_K_M weights (MoE, 3B active) + KV/workspace → needs a 32 GB card (5090),
    // so the top tier stays 5090-class.
    min_vram_mb: 30_000,
    ctx_floor: 32_768,
    ctx_cap: 131_072,
};

/// Tier-2 model — gemma-4-12B-it-abliterated Q6_K (huihui-ai abliteration, mradermacher
/// GGUF). `model_id` MUST equal the node's `GEMMA_4_12B_ABLITERATED_MODEL_ID`.
pub const GEMMA_4_12B_ABLITERATED: ModelSpec = ModelSpec {
    name: "gemma-4-12b-abliterated",
    model_id: [
        0x39, 0x99, 0x84, 0x04, 0x56, 0x00, 0xf7, 0xd5,
        0x8d, 0x1b, 0x2c, 0xf0, 0x1e, 0x6a, 0x4b, 0xf4,
        0x66, 0xfa, 0x15, 0xc7, 0xac, 0x31, 0xbd, 0x0d,
        0xd1, 0xa7, 0x1e, 0x00, 0x3b, 0x61, 0x7c, 0xc6,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    weight_cids: &["QmSDVicqRDwitecBaPitHsAePLUEamgL4KfrBWYHVWQyx9"],
    dir_name: "Gemma-4-12B-abliterated",
    // ~9.8 GB Q6_K weights + ~2 GB KV/workspace → 16 GB card (fills the 12→24 GB gap).
    min_vram_mb: 16_000,
    ctx_floor: 32_768,
    ctx_cap: 131_072,
};

// ── H18 lineup ──────────────────────────────────────────────────
// Active at `crate::pom::h18_activation_daa()`. Tiers are added as they are pinned; model_id bytes
// MUST equal the node's `POM_TIERS_H18` constants.

/// H18 tier-0 model — Kev-4B Q8_0 (ggml-org GGUF, decision model).
/// `model_id` MUST equal the node's `KEV_4B_MODEL_ID`.
pub const KEV_4B: ModelSpec = ModelSpec {
    name: "kev-4b",
    model_id: [
        0xd3, 0x25, 0x75, 0xe6, 0x1a, 0xf4, 0x9d, 0x71,
        0xfa, 0x6c, 0x31, 0x0f, 0x6d, 0x6b, 0xef, 0xe1,
        0xfe, 0x4b, 0xa9, 0xe3, 0x84, 0xbc, 0x03, 0xa1,
        0x61, 0x81, 0x94, 0x0e, 0x5c, 0xeb, 0x52, 0x51,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmcYss4ww73a1FGPWPJUpXyyrvHucX84ebGPV955pVp1uJ"],
    dir_name: "Kev-4B",
    min_vram_mb: 8_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-1 model — GLiDE-9B Q8_0 (decision model, `pplx-decider`).
/// `model_id` MUST equal the node's `GLIDE_9B_MODEL_ID`.
pub const GLIDE_9B: ModelSpec = ModelSpec {
    name: "glide-9b",
    model_id: [
        0xd5, 0xa0, 0x88, 0x0f, 0x9f, 0x32, 0x92, 0x33,
        0xf2, 0xe2, 0x1d, 0xcf, 0x1d, 0xc9, 0xcc, 0x43,
        0x81, 0x04, 0x80, 0x03, 0x20, 0x09, 0x61, 0xbb,
        0x9c, 0x47, 0xcd, 0x67, 0x99, 0x5f, 0x71, 0x81,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmciZXM4qf2b73krJvibAsn3CeTH4HxVnW3VPTvcbU4N9N"],
    dir_name: "GLiDE-9B-Q8_0",
    min_vram_mb: 12_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-2 model — Gemma-4-26B-A4B abliterated IQ4_XS (Huihui, mradermacher i1 GGUF).
/// `model_id` MUST equal the node's `GEMMA_4_26B_A4B_MODEL_ID`.
pub const GEMMA_4_26B_A4B: ModelSpec = ModelSpec {
    name: "gemma-4-26b-a4b",
    model_id: [
        0x01, 0xe3, 0x2f, 0xef, 0x39, 0x7f, 0x94, 0xef,
        0x3e, 0x04, 0x72, 0x72, 0x0f, 0xad, 0x5a, 0x56,
        0xdc, 0x39, 0x59, 0x52, 0x9d, 0x10, 0x4a, 0x35,
        0x4a, 0xae, 0xb3, 0x9b, 0x84, 0xe0, 0xb5, 0xf0,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    weight_cids: &["QmNU23SBh466V5pBQNxq2nmmu3iKBohVxkoXeMo3XHt46j"],
    dir_name: "Gemma-4-26B-A4B",
    min_vram_mb: 16_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-3 model — Inkling-2-Mini Uncensored Q5_K (AtomicChat GGUF), loop controllers as Q8_0.
/// `model_id` MUST equal the node's `INKLING_2_MINI_MODEL_ID`.
pub const INKLING_2_MINI: ModelSpec = ModelSpec {
    name: "inkling-2-mini",
    model_id: [
        0x2a, 0x75, 0xde, 0x62, 0xc3, 0x85, 0xb4, 0xe1,
        0x34, 0x08, 0x07, 0x7f, 0x38, 0x7d, 0x1c, 0x09,
        0x61, 0x88, 0xf6, 0x48, 0x29, 0xe3, 0xce, 0xc4,
        0x31, 0xa9, 0x28, 0xbe, 0x54, 0x45, 0xad, 0x8a,
    ],
    format: ModelFormat::GgufInkling2Loop,
    tokenizer_cid: "",
    weight_cids: &["QmRCQ5PebPtWqhvRo5kCeNuCdz5Cr4KvLNVLKQgbU66u6Z"],
    dir_name: "Inkling-2-Mini",
    min_vram_mb: 24_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-4 model — Qwen3.8-27B TURBO Q8_0 (DavidAU GGUF, no MTP layer).
/// `model_id` MUST equal the node's `QWEN3_8_27B_TURBO_MODEL_ID`.
pub const QWEN3_8_27B_TURBO: ModelSpec = ModelSpec {
    name: "qwen3.8-27b-turbo",
    model_id: [
        0x7b, 0x14, 0xb0, 0xb4, 0xaa, 0xc3, 0x01, 0x69,
        0x2a, 0x39, 0x3d, 0x5c, 0x07, 0x46, 0xa8, 0xb7,
        0x3c, 0xc5, 0x50, 0xd1, 0xfb, 0x5f, 0xde, 0x4a,
        0xa9, 0x9f, 0xe9, 0x45, 0xbb, 0x26, 0x7c, 0x15,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmWd79wSS5aTJST51mNx1LuuQJ46HA662xLhWhKppz5GfE"],
    dir_name: "Qwen3.8-27B-TURBO-Q8_0",
    min_vram_mb: 32_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-5 model — Ling-3.2-air abliterated IQ4_XS (mrfakename GGUF), F32 products as Q8_0.
/// `model_id` MUST equal the node's `LING_3_2_AIR_MODEL_ID`.
pub const LING_3_2_AIR: ModelSpec = ModelSpec {
    name: "ling-3.2-air",
    model_id: [
        0x75, 0x0e, 0x12, 0xbe, 0xd0, 0x7f, 0xd6, 0xc4,
        0x97, 0x5f, 0x67, 0x06, 0x7a, 0x8d, 0xfd, 0x3c,
        0xc3, 0x56, 0xb4, 0x2a, 0x4e, 0xa7, 0x0a, 0x7c,
        0x36, 0x18, 0xf1, 0xba, 0xa9, 0xf8, 0x29, 0x31,
    ],
    format: ModelFormat::GgufBailingMoe3,
    tokenizer_cid: "",
    weight_cids: &["QmWDardst1FKK1uiYAdY9HiPLrALxxaLGXpEomwTbNUHRz"],
    dir_name: "Ling-3.2-air",
    min_vram_mb: 76_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-6 model — GLM-5.3-Flash Uncensored IQ2_XXS (BoldingBuilds GGUF), BF16 and `indexer.proj` as Q8_0.
/// `model_id` MUST equal the node's `GLM_5_3_FLASH_MODEL_ID`.
pub const GLM_5_3_FLASH: ModelSpec = ModelSpec {
    name: "glm-5.3-flash",
    model_id: [
        0x36, 0x60, 0x76, 0x06, 0x59, 0xdf, 0x7f, 0x17,
        0x26, 0xc0, 0x47, 0xde, 0x0b, 0x30, 0x54, 0x62,
        0xdc, 0xd4, 0xb2, 0x29, 0x11, 0x62, 0x2c, 0x03,
        0xbe, 0xee, 0x10, 0xcd, 0x29, 0x46, 0x99, 0x67,
    ],
    format: ModelFormat::GgufGlm5Next,
    tokenizer_cid: "",
    weight_cids: &["QmRzv32qPfEb7G3Be3ZCPr5rDJoRb5fQE1bouYdv7R2SYv"],
    dir_name: "GLM-5.3-Flash",
    min_vram_mb: 93_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-6 model — DeepSeek-V4.1-Flash-1017 Uncensored IQ2_XXS (ISTA-DASLab GSQ-RCO, Abiray
/// abliteration), mixes, compressor and indexer in Q8_0; Engram tables in `companion`. `model_id` MUST equal
/// the node's `DEEPSEEK_V4_1_FLASH_MODEL_ID`.
pub const DEEPSEEK_V4_1_FLASH: ModelSpec = ModelSpec {
    name: "deepseek-v4.1-flash",
    model_id: [
        0x5b, 0x58, 0x14, 0x5d, 0xac, 0xfc, 0x85, 0x65,
        0x25, 0x4f, 0x25, 0x6b, 0xa0, 0x0e, 0x9e, 0xe9,
        0x91, 0xd9, 0x99, 0x58, 0xae, 0xb1, 0x33, 0x87,
        0x67, 0x68, 0xb1, 0x37, 0x76, 0xcc, 0xbd, 0x75,
    ],
    format: ModelFormat::GgufDeepseek41,
    tokenizer_cid: "",
    weight_cids: &["QmUVDi26TQFWwTdsiyXkRT5spb2poP7LYTmNEKeQDaLuBS"],
    dir_name: "DeepSeek-V4.1-Flash",
    min_vram_mb: 135_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H19 tier-8 model — DeepSeek-V4.1-Flash-1214 Uncensored IQ2_XXS (AtomicChat GSQ-RCO), mixes,
/// compressor and indexer in Q8_0, routers in BF16; Engram tables in `companion`. `model_id` MUST
/// equal the node's `DEEPSEEK_V4_1_FLASH_1214_MODEL_ID`.
pub const DEEPSEEK_V4_1_FLASH_1214: ModelSpec = ModelSpec {
    name: "deepseek-v4.1-flash-1214",
    model_id: [
        0xe8, 0x53, 0x04, 0xce, 0xd8, 0xa8, 0x6a, 0x04,
        0x99, 0x89, 0x92, 0x2a, 0xd4, 0x9b, 0x0a, 0xd2,
        0xdd, 0xd5, 0x52, 0x29, 0x16, 0x60, 0xaf, 0x67,
        0x35, 0xc0, 0x2b, 0xe3, 0x73, 0x20, 0x1d, 0x67,
    ],
    format: ModelFormat::GgufDeepseek41,
    tokenizer_cid: "",
    weight_cids: &["QmdyYiaRf9zpNpFVAegYoMrbM5u9ADxDjJRveMNw1fsbo4"],
    dir_name: "DeepSeek-V4.1-Flash-1214",
    min_vram_mb: 135_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// CID of the Engram tables of `DEEPSEEK_V4_1_FLASH_1214` (IQ4_NL GGUF, read from host memory).
pub const DEEPSEEK_V4_1_FLASH_1214_ENGRAM_CID: &str = "QmdcCuAYTKWMKUhE4JJQZoYnvS1Cw8714VJyuTLuyxWc9m";

/// CID of the Engram tables of `DEEPSEEK_V4_1_FLASH` (IQ4_NL GGUF, read from host memory).
pub const DEEPSEEK_V4_1_FLASH_ENGRAM_CID: &str = "QmXxL7hkDj98hi66pJz6h4u5wF8MrFeNdmT3XzXasi5GXd";

/// A second weight file a model reads next to its `model.gguf`: n-gram tables, committed by the
/// manifest under their own weight root.
#[derive(Clone, Copy, Debug)]
pub struct Companion {
    pub cid: &'static str,
    /// File name in the model directory; the engine loads it with the model.
    pub file: &'static str,
    pub root: [u8; 32],
    /// Architecture whose `<arch>.engram.token_map` the body stores; `None` = no token map.
    pub token_map_arch: Option<&'static str>,
}

/// File name of the n-gram tables next to a model.
pub const ENGRAM_FILE: &str = "engram.gguf";

/// The second weight file of `spec`, if it has one.
pub fn companion(spec: &ModelSpec) -> Option<Companion> {
    if spec.model_id == DEEPSEEK_V4_1_FLASH.model_id {
        return Some(Companion {
            cid: DEEPSEEK_V4_1_FLASH_ENGRAM_CID,
            file: ENGRAM_FILE,
            root: [
                0x3b, 0xc5, 0x06, 0xf3, 0xa9, 0x28, 0xe2, 0x3d, 0x11, 0xe5, 0x0c, 0xfd, 0xeb, 0x25, 0x94, 0x20,
                0xe1, 0x19, 0x1c, 0x18, 0x6e, 0x1b, 0xcd, 0x2c, 0x07, 0xd3, 0x50, 0xcc, 0x21, 0xa0, 0x79, 0x13,
            ],
            token_map_arch: Some("deepseek41"),
        });
    }
    if spec.model_id == DEEPSEEK_V4_1_FLASH_1214.model_id {
        return Some(Companion {
            cid: DEEPSEEK_V4_1_FLASH_1214_ENGRAM_CID,
            file: ENGRAM_FILE,
            root: [
                0xaf, 0x66, 0x45, 0x00, 0xbc, 0x9f, 0x23, 0xb0, 0xcb, 0x5b, 0x0f, 0x54, 0x5d, 0x72, 0x36, 0x1a,
                0xfa, 0x88, 0xf8, 0x8a, 0x25, 0xb7, 0x44, 0x3b, 0x9a, 0xaa, 0x10, 0x6f, 0x2f, 0x0c, 0x9e, 0x0b,
            ],
            token_map_arch: Some("deepseek41"),
        });
    }
    (spec.model_id == QWEN4_35B_A3B.model_id).then_some(Companion {
        cid: QWEN4_35B_A3B_TABLE_CID,
        file: ENGRAM_FILE,
        root: [
            0xfe, 0x3c, 0xbd, 0x9f, 0xe0, 0xd2, 0x5d, 0x41, 0x01, 0x1e, 0x02, 0xf0, 0x1f, 0xb5, 0x40, 0xbb,
            0xa5, 0x84, 0xb0, 0x2f, 0x57, 0xaf, 0x12, 0xfc, 0xf8, 0x9c, 0x28, 0x24, 0xf8, 0x8b, 0x07, 0x8d,
        ],
        token_map_arch: None,
    })
}

/// H19 tier-2 model — Gemma-4-26B-A4B abliterated IQ3_M (Huihui, mradermacher i1 GGUF).
/// `model_id` MUST equal the node's `GEMMA_4_26B_A4B_SMALL_MODEL_ID`.
pub const GEMMA_4_26B_A4B_SMALL: ModelSpec = ModelSpec {
    name: "gemma-4-26b-a4b-iq3m",
    model_id: [
        0x6c, 0xff, 0x8b, 0x8a, 0xda, 0x12, 0x90, 0xd6,
        0x9d, 0x8c, 0xa1, 0x64, 0x02, 0xac, 0xde, 0x29,
        0x4a, 0xc4, 0x56, 0xaa, 0x9c, 0xff, 0x9f, 0x92,
        0xcf, 0x61, 0x02, 0x48, 0x4c, 0x6a, 0xea, 0xaa,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    weight_cids: &["QmVg8kEhGKwVGjxg6K8if9BvPpR2DDrTXazx4gR7ATgBny"],
    dir_name: "Gemma-4-26B-A4B-IQ3_M",
    min_vram_mb: 16_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// H19 tier-4 model — Inkling-2-Mini Uncensored Q6_K (AtomicChat GGUF), loop controllers as Q8_0.
/// `model_id` MUST equal the node's `INKLING_2_MINI_Q6_MODEL_ID`.
pub const INKLING_2_MINI_Q6: ModelSpec = ModelSpec {
    name: "inkling-2-mini-q6k",
    model_id: [
        0x0e, 0x30, 0x98, 0x2f, 0xcb, 0xbd, 0xca, 0x3b,
        0x38, 0x82, 0x96, 0xe9, 0x12, 0xfa, 0xc5, 0x62,
        0xad, 0xd3, 0xea, 0x48, 0x4a, 0xa2, 0xe5, 0xd2,
        0x96, 0x28, 0xf6, 0x5f, 0xe0, 0x14, 0xbd, 0xf2,
    ],
    format: ModelFormat::GgufInkling2Loop,
    tokenizer_cid: "",
    weight_cids: &["QmPJ3PqPM5MkjoPnCQMPRGT75Pv3neo22c4hBZeE5wdsS1"],
    dir_name: "Inkling-2-Mini-Q6_K",
    min_vram_mb: 32_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// H19 tier-3 model — Cerno-27B v1.1 Q4_K_M (decision model).
/// `model_id` MUST equal the node's `CERNO_27B_MODEL_ID`.
pub const CERNO_27B: ModelSpec = ModelSpec {
    name: "cerno-27b",
    model_id: [
        0xf5, 0x58, 0x36, 0x73, 0x2d, 0xaa, 0x1f, 0x6a,
        0xe8, 0x30, 0x68, 0x06, 0x21, 0x9c, 0x87, 0xff,
        0x05, 0xee, 0x27, 0x63, 0x15, 0xa0, 0x6b, 0x25,
        0xf3, 0xe8, 0x98, 0x04, 0x42, 0x5c, 0x61, 0x2a,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmerNcQUgMJEGS7V9w3MAr7GpmWkK7eaA6D8JX3XbXWcEd"],
    dir_name: "Cerno-27B",
    min_vram_mb: 24_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// H19 tier-5 model — Qwen4-35B-A3B Uncensored Q8_0 (AtomicChat GGUF), indexer projections as
/// Q8_0; n-gram table in `companion`. `model_id` MUST equal the node's `QWEN4_35B_A3B_MODEL_ID`.
pub const QWEN4_35B_A3B: ModelSpec = ModelSpec {
    name: "qwen4-35b-a3b",
    model_id: [
        0x24, 0xb2, 0x9f, 0x57, 0x68, 0xb3, 0x4e, 0x65,
        0x3c, 0x22, 0x93, 0xc9, 0x2f, 0x98, 0x53, 0x34,
        0xba, 0x00, 0x4a, 0xc5, 0x09, 0x42, 0x45, 0x1f,
        0x19, 0x63, 0xc3, 0x94, 0x89, 0x6d, 0xef, 0x2d,
    ],
    format: ModelFormat::GgufQwen4Exp,
    tokenizer_cid: "",
    weight_cids: &["QmQouMuTSeHadVX4we1fqYJ4S3h1n7b6NJVkUzfAhWnRMn"],
    dir_name: "Qwen4-35B-A3B",
    min_vram_mb: 42_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// CID of the n-gram table of `QWEN4_35B_A3B` (Q8_0 GGUF, read from host memory).
pub const QWEN4_35B_A3B_TABLE_CID: &str = "Qmf98exw3NkuYSwwvy1ukQMvr2kWHMTdf22AFggq7DJPgh";

/// H19 models new to the lineup or replacing an H18 one, with their tier.
pub const H19_MODELS: &[(&ModelSpec, u8)] = &[(&GEMMA_4_26B_A4B_SMALL, 2), (&INKLING_2_MINI_Q6, 4), (&CERNO_27B, 3), (&QWEN4_35B_A3B, 5), (&DEEPSEEK_V4_1_FLASH_1214, 8)];

/// H19 models by tier. Mirror of the node's `POM_TIERS_H19`.
pub const H19_LINEUP: &[&ModelSpec] =
    &[&KEV_4B, &GLIDE_9B, &GEMMA_4_26B_A4B_SMALL, &CERNO_27B, &INKLING_2_MINI_Q6, &QWEN4_35B_A3B, &LING_3_2_AIR, &GLM_5_3_FLASH, &DEEPSEEK_V4_1_FLASH_1214];

/// Number of tiers of the H19 lineup. MUST equal the node's `H19_TIER_COUNT`.
pub const H19_TIER_COUNT: usize = 9;

/// Context floor of each H19 tier, in tokens. MUST equal the node's `CONTEXT_FLOORS_H19`.
pub const CONTEXT_FLOORS_H19: &[u32] = &[65_536; H19_TIER_COUNT];

/// Context floor and cap `spec` is loaded with: the H19 floor of its tier once that gate is
/// scheduled, since a resident model keeps its context across the crossing.
pub fn ctx_window(spec: &ModelSpec) -> (u32, u32) {
    if crate::pom::h19_activation_daa() != u64::MAX {
        if let Some(t) = H19_LINEUP.iter().position(|m| m.model_id == spec.model_id) {
            let floor = CONTEXT_FLOORS_H19[t];
            return (floor, spec.ctx_cap.max(floor));
        }
    }
    (spec.ctx_floor, spec.ctx_cap)
}

/// H18 models by tier. Mirror of the node's `POM_TIERS_H18`.
pub const H18_LINEUP: &[&ModelSpec] = &[&KEV_4B, &GLIDE_9B, &GEMMA_4_26B_A4B, &INKLING_2_MINI, &QWEN3_8_27B_TURBO, &LING_3_2_AIR, &GLM_5_3_FLASH, &DEEPSEEK_V4_1_FLASH];

/// Number of tiers of the H18 lineup. MUST equal the node's `H18_TIER_COUNT`.
pub const H18_TIER_COUNT: usize = 8;

/// Whether `model_id` is a decision model. MUST equal the node's `DECISION_MODELS_H19`.
pub fn is_decision_model(model_id: &[u8; 32]) -> bool {
    *model_id == KEV_4B.model_id || *model_id == GLIDE_9B.model_id || *model_id == CERNO_27B.model_id
}

/// Whether `model_id` is traced with its last layer run over every row.
pub fn full_last_layer(model_id: &[u8; 32]) -> bool {
    *model_id == QWEN3_5_9B_ABLITERATED.model_id || *model_id == GEMMA_4_12B_ABLITERATED.model_id || *model_id == QWEN3_8_27B.model_id
}

/// Whether `model_id` is one of the Proof-of-Model tier models. DAA-independent — used at startup
/// to pick a mineable PoM model before any block DAA is known (the tier *index* is then computed
/// per block via `pom_tier_index`).
pub fn is_pom_model(model_id: &[u8; 32]) -> bool {
    *model_id == QWEN3_5_9B_ABLITERATED.model_id
        || *model_id == GLM_4_9B_0414.model_id
        || *model_id == GEMMA_4_12B_ABLITERATED.model_id
        || *model_id == QWEN3_6_27B.model_id
        || *model_id == QWEN3_8_27B.model_id
        || *model_id == KIMI_LINEAR_48B.model_id
        || H18_LINEUP.iter().any(|m| m.model_id == *model_id)
        || H19_MODELS.iter().any(|(m, _)| m.model_id == *model_id)
}

/// Mirror of the node's per-block tier table (`POM_TIERS_H6`, `POM_TIERS_H14` from the
/// private-inference gate, `POM_TIERS_H18` from the H18 gate), recomputed from the block DAA.
/// Below the H6 gate this binary refuses to mine (None) — it never produces a pre-H6-era block.
pub fn pom_tier_index(model_id: &[u8; 32], daa: u64) -> Option<u8> {
    if daa < crate::pom::pom_v3_activation_daa() {
        return None;
    }
    if daa >= crate::pom::h19_activation_daa() {
        return H19_LINEUP.iter().position(|m| m.model_id == *model_id).map(|t| t as u8);
    }
    if daa >= crate::pom::h18_activation_daa() {
        return H18_LINEUP.iter().position(|m| m.model_id == *model_id).map(|t| t as u8);
    }
    if *model_id == QWEN3_5_9B_ABLITERATED.model_id {
        Some(0)
    } else if *model_id == GLM_4_9B_0414.model_id {
        Some(1)
    } else if *model_id == GEMMA_4_12B_ABLITERATED.model_id {
        Some(2)
    } else if *model_id == QWEN3_6_27B.model_id {
        (daa < crate::pom::private_inference_activation_daa()).then_some(3)
    } else if *model_id == QWEN3_8_27B.model_id {
        (daa >= crate::pom::private_inference_activation_daa()).then_some(3)
    } else if *model_id == KIMI_LINEAR_48B.model_id {
        Some(4)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    VeryLight,
    Light,
    Default,
    High,
    VeryHigh,
    /// 48 GB class: tier 5 from the H19 gate, the tier-4 model before it.
    Ultra,
    /// 80 GB class, from the H18 gate.
    VeryUltra,
    /// 96 GB class, from the H18 gate.
    Max,
    /// 141 GB class, from the H18 gate.
    VeryMax,
}

/// Lineup tier a hardware `tier` mines at `daa`. Before the H19 gate the 48 GB class mines tier 4
/// and the larger classes the tier below their own.
pub fn lineup_index(tier: Tier, daa: u64) -> u8 {
    let t = tier as u8;
    if daa >= crate::pom::h19_activation_daa() || t < Tier::Ultra as u8 {
        t
    } else {
        t - 1
    }
}

/// True once the H6 hardfork has a scheduled DAA — startup staging (lineup + VRAM ladder) then
/// targets the H6 lineup.
pub fn h6_staged() -> bool {
    crate::pom::pom_v3_activation_daa() != u64::MAX
}

/// DAA marking the latest scheduled era for startup staging (VRAM ladder + initial mining model).
/// The miner does NOT idle until the crossing — it stages against the latest scheduled lineup,
/// prefetches every scheduled era (`pom_models_all_eras`), and hot-swaps the resident model at
/// the crossing (`pom_gpu::advance_mining_tier_if_due`).
pub fn staging_daa() -> u64 {
    [crate::pom::private_inference_activation_daa(), crate::pom::h18_activation_daa(), crate::pom::h19_activation_daa()]
        .into_iter()
        .filter(|g| *g != u64::MAX)
        .fold(crate::pom::pom_v3_activation_daa(), u64::max)
}

/// The hardware tier that mines lineup tier `index` at `daa`.
pub fn tier_from_index(index: u8, daa: u64) -> Option<Tier> {
    let h19 = daa >= crate::pom::h19_activation_daa();
    Some(match (index, h19) {
        (0, _) => Tier::VeryLight,
        (1, _) => Tier::Light,
        (2, _) => Tier::Default,
        (3, _) => Tier::High,
        (4, _) => Tier::VeryHigh,
        (5, true) => Tier::Ultra,
        (5, false) | (6, true) => Tier::VeryUltra,
        (6, false) | (7, true) => Tier::Max,
        (7, false) | (8, true) => Tier::VeryMax,
        _ => return None,
    })
}

/// The single model a hardware `tier` mines AND serves at `daa` — matching the node's per-block
/// tier table (`pom_tiers`). The hardware tier is fixed; the model it must mine flips at a gate,
/// which is what arms `advance_mining_tier_if_due`.
/// `None` when the tier has no consensus-valid model in that era: it mines nothing there and
/// idles until its gate, rather than downloading and mining a model the node would reject. The
/// retirement of a crossed era is expressed by returning `None` for it.
pub fn pom_model_for_tier(daa: u64, tier: Tier) -> Option<&'static ModelSpec> {
    if daa < crate::pom::pom_v3_activation_daa() {
        return None;
    }
    if daa >= crate::pom::h19_activation_daa() {
        return H19_LINEUP.get(tier as usize).copied();
    }
    if daa >= crate::pom::h18_activation_daa() {
        return H18_LINEUP.get(lineup_index(tier, daa) as usize).copied();
    }
    Some(match tier {
        Tier::VeryLight => &QWEN3_5_9B_ABLITERATED,
        Tier::Light => &GLM_4_9B_0414,
        Tier::Default => &GEMMA_4_12B_ABLITERATED,
        Tier::High if daa >= crate::pom::private_inference_activation_daa() => &QWEN3_8_27B,
        Tier::High => &QWEN3_6_27B,
        Tier::VeryHigh | Tier::Ultra => &KIMI_LINEAR_48B,
        Tier::VeryUltra | Tier::Max | Tier::VeryMax => return None,
    })
}

/// Every PoM model a `tier` may still mine — the current-era model and, once a later era is
/// scheduled, its model too. Prefetched together at startup so the era crossing hot-swaps the
/// resident mining model without stalling on a mid-run download.
///
/// `chain_daa` is the network's virtual DAA score. An era spans `[gate, next_gate)`, and nothing
/// below the tip can still be mined, so an era the chain has already left needs no model. `None`
/// (height unknown) falls back to [`chain_daa_floor`].
pub fn pom_models_all_eras(tier: Tier, chain_daa: Option<u64>) -> Vec<&'static ModelSpec> {
    let chain_daa = Some(chain_daa.unwrap_or_else(chain_daa_floor));
    let mut gates = vec![crate::pom::pom_v3_activation_daa(), staging_daa()];
    for gate in [crate::pom::private_inference_activation_daa(), crate::pom::h18_activation_daa(), crate::pom::h19_activation_daa()] {
        if gate != u64::MAX {
            gates.push(gate);
        }
    }
    let mut out: Vec<&'static ModelSpec> = Vec::new();
    for gate in reachable_gates(gates, chain_daa) {
        let Some(s) = pom_model_for_tier(gate, tier) else { continue };
        if !out.iter().any(|x| x.model_id == s.model_id) {
            out.push(s);
        }
    }
    out
}

/// Lowest DAA the chain had reached when this build shipped: the last mainnet gate behind it.
fn chain_daa_floor() -> u64 {
    if crate::pom::is_testnet() { 0 } else { crate::pom::H18_ACTIVATION_DAA }
}

/// The era gates whose models can still be mined, sorted. An era spans `[gate, next_gate)`, so it
/// is dropped once the chain has passed `next_gate`. The last era is open-ended and always kept.
fn reachable_gates(mut gates: Vec<u64>, chain_daa: Option<u64>) -> Vec<u64> {
    gates.sort_unstable();
    gates.dedup();
    let Some(daa) = chain_daa else { return gates };
    let last = gates.len().saturating_sub(1);
    gates
        .iter()
        .enumerate()
        .filter(|(i, _)| *i == last || gates[i + 1] > daa)
        .map(|(_, gate)| *gate)
        .collect()
}

/// The single model a hardware tier mines AND serves at **startup staging** (the latest scheduled
/// era). A PoM GPU is bound to its tier; the era crossing swaps the resident model in place.
///
/// Infallible by construction: the latest scheduled era always carries a model for all five
/// tiers. Retiring a tier outright would have to shrink the VRAM ladder in the same change, and
/// this panic is where a half-done retirement would surface.
pub fn spec_for_tier(tier: Tier) -> &'static ModelSpec {
    pom_model_for_tier(staging_daa(), tier).expect("the staging era carries every tier")
}

/// Resolves a model name/id.
pub const REGISTRY: &[&ModelSpec] = &[
    &QWEN3_5_9B_ABLITERATED,
    &GLM_4_9B_0414,
    &GEMMA_4_12B_ABLITERATED,
    &QWEN3_6_27B,
    &QWEN3_8_27B,
    &KIMI_LINEAR_48B,
    &KEV_4B,
    &GLIDE_9B,
    &GEMMA_4_26B_A4B,
    &INKLING_2_MINI,
    &QWEN3_8_27B_TURBO,
    &LING_3_2_AIR,
    &GLM_5_3_FLASH,
    &DEEPSEEK_V4_1_FLASH,
    &GEMMA_4_26B_A4B_SMALL,
    &INKLING_2_MINI_Q6,
    &CERNO_27B,
    &QWEN4_35B_A3B,
    &DEEPSEEK_V4_1_FLASH_1214,
];

pub fn find(name: &str) -> Option<&'static ModelSpec> {
    REGISTRY.iter().copied().find(|m| m.name == name)
}

/// The lineup model a GGUF path belongs to, by its `models/<dir_name>/` component.
pub fn spec_for_gguf(path: &str) -> Option<&'static ModelSpec> {
    let normalized = path.replace('\\', "/");
    REGISTRY.iter().copied().find(|m| normalized.contains(&format!("/{}/", m.dir_name)))
}

pub fn available_names() -> Vec<&'static str> {
    REGISTRY.iter().map(|m| m.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h18_gate_waits_for_the_full_lineup() {
        assert!(crate::pom::h18_activation_daa() == u64::MAX || H18_LINEUP.len() == H18_TIER_COUNT);
    }

    /// From the H19 gate nine tiers, each hardware class on its own tier.
    #[test]
    fn h19_table_mirrors_node() {
        assert!(crate::pom::h19_activation_daa() == u64::MAX || H19_LINEUP.len() == H19_TIER_COUNT);
        assert_eq!((H19_LINEUP.len(), CONTEXT_FLOORS_H19.len(), crate::pom_v5::POM_V5_PAD_TILES_H19.len()), (H19_TIER_COUNT, H19_TIER_COUNT, H19_TIER_COUNT));
        let daa = crate::pom::h19_activation_daa();
        for (t, spec) in H19_LINEUP.iter().enumerate() {
            assert_eq!(pom_tier_index(&spec.model_id, daa), Some(t as u8), "{}", spec.name);
            assert_eq!(crate::pom_v5::pom_v5_pad_tiles(t as u8, daa), crate::pom_v5::POM_V5_PAD_TILES_H19[t]);
            let hw = tier_from_index(t as u8, daa).unwrap();
            assert_eq!((hw as u8, lineup_index(hw, daa)), (t as u8, t as u8));
            assert_eq!(pom_model_for_tier(daa, hw).unwrap().model_id, spec.model_id);
        }
        for (m, t) in H19_MODELS {
            assert_eq!(H19_LINEUP[*t as usize].model_id, m.model_id, "{}", m.name);
            assert_eq!(m.ctx_floor, CONTEXT_FLOORS_H19[*t as usize], "{}", m.name);
        }
        assert_eq!(pom_model_for_tier(daa, Tier::Ultra).unwrap().model_id, QWEN4_35B_A3B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryMax).unwrap().model_id, DEEPSEEK_V4_1_FLASH_1214.model_id);
        assert_eq!(pom_tier_index(&DEEPSEEK_V4_1_FLASH.model_id, daa), None);
        assert_eq!(pom_tier_index(&GEMMA_4_26B_A4B.model_id, daa), None);
        assert_eq!(pom_tier_index(&QWEN3_8_27B_TURBO.model_id, daa), None);
        assert_eq!(crate::trace::service_work_daa(5, 1_000, 100, daa), 50 + 35);
        assert_eq!(crate::trace::service_work_daa(0, 0, 20_000, daa), 90 * 16_384 / 100 + 1);
    }

    /// From the H18 gate the lineup models replace every H14 model, tier for tier.
    #[test]
    fn h18_table_mirrors_node() {
        let daa = crate::pom::h18_activation_daa();
        for (t, spec) in H18_LINEUP.iter().enumerate() {
            assert_eq!(pom_tier_index(&spec.model_id, daa), Some(t as u8));
            assert_eq!(pom_tier_index(&spec.model_id, daa - 1), None);
            assert_eq!(crate::pom_v5::pom_v5_pad_tiles(t as u8, daa), crate::pom_v5::POM_V5_PAD_TILES_H18[t]);
        }
        assert_eq!(pom_model_for_tier(daa, Tier::VeryLight).unwrap().model_id, KEV_4B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Light).unwrap().model_id, GLIDE_9B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Default).unwrap().model_id, GEMMA_4_26B_A4B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::High).unwrap().model_id, INKLING_2_MINI.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryHigh).unwrap().model_id, QWEN3_8_27B_TURBO.model_id);
        // the 48 GB class mines tier 4 until H19, the larger classes the tier below their own
        assert_eq!(pom_model_for_tier(daa, Tier::Ultra).unwrap().model_id, QWEN3_8_27B_TURBO.model_id);
        assert_eq!(pom_model_for_tier(daa - 1, Tier::Ultra).unwrap().model_id, KIMI_LINEAR_48B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryUltra).unwrap().model_id, LING_3_2_AIR.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::VeryUltra).is_none());
        assert_eq!(pom_model_for_tier(daa, Tier::Max).unwrap().model_id, GLM_5_3_FLASH.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::Max).is_none());
        assert_eq!(pom_model_for_tier(daa, Tier::VeryMax).unwrap().model_id, DEEPSEEK_V4_1_FLASH.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::VeryMax).is_none());
        for t in 0..H18_TIER_COUNT as u8 {
            let hw = tier_from_index(t, daa).unwrap();
            assert_eq!(lineup_index(hw, daa), t);
            assert_eq!(pom_model_for_tier(daa, hw).unwrap().model_id, H18_LINEUP[t as usize].model_id);
        }
        for old in [&QWEN3_5_9B_ABLITERATED, &GLM_4_9B_0414, &GEMMA_4_12B_ABLITERATED, &QWEN3_8_27B, &KIMI_LINEAR_48B] {
            assert_eq!(pom_tier_index(&old.model_id, daa), None, "{}", old.name);
        }
        assert_eq!(crate::pom_v5::POM_V5_PAD_TILES_H18.len(), H18_LINEUP.len());
        assert!(H18_LINEUP.len() <= H18_TIER_COUNT);
        assert_eq!(crate::trace::service_work_daa(1, 0, 100, daa), 208);
        assert_eq!(crate::trace::service_work_daa(1, 0, 100, daa - 1), 180);
    }

    /// Only the eras the chain can still reach are kept. Synthetic gates keep this independent of
    /// the network switch.
    #[test]
    fn eras_already_left_are_dropped() {
        // Testnet shape: H4/H5 born with the chain, H6 scheduled later.
        let testnet = vec![0, 0, 108_000];
        // Chain past the H6 gate: the pre-H6 era can never be mined again.
        assert_eq!(reachable_gates(testnet.clone(), Some(200_000)), vec![108_000]);
        // Chain still below it: both eras are live, the crossing must not stall on a download.
        assert_eq!(reachable_gates(testnet.clone(), Some(50_000)), vec![0, 108_000]);
        // Unknown tip (node unreachable, pool mining): keep everything.
        assert_eq!(reachable_gates(testnet, None), vec![0, 108_000]);

        // Mainnet shape, H6 armed ahead of the tip: the H4 era is gone, H5 and H6 are kept.
        let mainnet = vec![54_766_000, 59_009_037, 70_000_000];
        assert_eq!(reachable_gates(mainnet.clone(), Some(66_000_000)), vec![59_009_037, 70_000_000]);
        // Once the tip passes the H6 gate the H5 model retires on its own — no code change needed.
        assert_eq!(reachable_gates(mainnet, Some(70_000_001)), vec![70_000_000]);

        // Exactly at a gate: that era has just begun, the previous one is over.
        assert_eq!(reachable_gates(vec![0, 108_000], Some(108_000)), vec![108_000]);
        // H6 unscheduled: staging collapses onto the H5 gate, leaving a single live era.
        assert_eq!(reachable_gates(vec![54_766_000, 59_009_037, 59_009_037], Some(66_000_000)), vec![59_009_037]);
    }

    /// The per-block tier table just before H18 mirrors the node's `POM_TIERS_H14` order.
    #[test]
    fn pre_h18_tier_table_mirrors_node() {
        let daa = crate::pom::h18_activation_daa() - 1;
        assert_eq!(pom_tier_index(&QWEN3_5_9B_ABLITERATED.model_id, daa), Some(0));
        assert_eq!(pom_tier_index(&GLM_4_9B_0414.model_id, daa), Some(1));
        assert_eq!(pom_tier_index(&GEMMA_4_12B_ABLITERATED.model_id, daa), Some(2));
        assert_eq!(pom_tier_index(&QWEN3_8_27B.model_id, daa), Some(3));
        assert_eq!(pom_tier_index(&QWEN3_6_27B.model_id, daa), None);
        assert_eq!(pom_tier_index(&KIMI_LINEAR_48B.model_id, daa), Some(4));

        // The hardware-tier -> model map agrees with the table, tier for tier.
        assert_eq!(pom_model_for_tier(daa, Tier::VeryLight).unwrap().model_id, QWEN3_5_9B_ABLITERATED.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Light).unwrap().model_id, GLM_4_9B_0414.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Default).unwrap().model_id, GEMMA_4_12B_ABLITERATED.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::High).unwrap().model_id, QWEN3_8_27B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryHigh).unwrap().model_id, KIMI_LINEAR_48B.model_id);

        // Just below the H14 gate tier 3 is still Qwen3.6-27B.
        let pre_h14 = crate::pom::private_inference_activation_daa().saturating_sub(1);
        if pre_h14 >= crate::pom::pom_v3_activation_daa() {
            assert_eq!(pom_tier_index(&QWEN3_6_27B.model_id, pre_h14), Some(3));
            assert_eq!(pom_tier_index(&QWEN3_8_27B.model_id, pre_h14), None);
            assert_eq!(pom_model_for_tier(pre_h14, Tier::High).unwrap().model_id, QWEN3_6_27B.model_id);
        }

        // Every registry model is a mineable tier in some era.
        for spec in REGISTRY {
            assert!(is_pom_model(&spec.model_id), "{} is not a PoM model", spec.name);
            let tier = pom_tier_index(&spec.model_id, daa)
                .or_else(|| pom_tier_index(&spec.model_id, crate::pom::h18_activation_daa()))
                .or_else(|| pom_tier_index(&spec.model_id, pre_h14))
                .or_else(|| pom_tier_index(&spec.model_id, u64::MAX));
            assert!(tier.is_some(), "{} has no tier", spec.name);
        }

        // Below the gate the miner produces nothing rather than a block the node would reject.
        let gate = crate::pom::pom_v3_activation_daa();
        if gate > 0 {
            assert_eq!(pom_tier_index(&QWEN3_5_9B_ABLITERATED.model_id, gate - 1), None);
            assert!(pom_model_for_tier(gate - 1, Tier::Default).is_none());
        }
    }
}
