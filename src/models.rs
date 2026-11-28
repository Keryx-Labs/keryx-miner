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

/// H18 tier-1 model — Qwen3.5-9B-abliterated Q8_0 (huihui-ai abliteration, mradermacher GGUF).
/// `model_id` MUST equal the node's `QWEN3_5_9B_Q8_MODEL_ID`.
pub const QWEN3_5_9B_Q8: ModelSpec = ModelSpec {
    name: "qwen3.5-9b-q8",
    model_id: [
        0x25, 0xdd, 0x00, 0x1c, 0xa8, 0x01, 0x70, 0x8f,
        0xa8, 0x2a, 0x9d, 0x2a, 0x77, 0xe7, 0xba, 0xec,
        0x4f, 0x27, 0x43, 0xae, 0xbe, 0xe9, 0x9d, 0xc6,
        0x04, 0xc3, 0xbf, 0xbc, 0xf6, 0x71, 0x64, 0x57,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmQtTFMQYvnoZ1ZxNsuth8zzLWoBVKnCDVoW2ViCn8H6na"],
    dir_name: "Qwen3.5-9B-Q8_0",
    min_vram_mb: 12_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-2 model — MiniCPM-V-4.7-35B-A3B abliterated IQ3_XXS (mradermacher GGUF).
/// `model_id` MUST equal the node's `MINICPM_V_4_7_MODEL_ID`.
pub const MINICPM_V_4_7: ModelSpec = ModelSpec {
    name: "minicpm-v-4.7-35b",
    model_id: [
        0xe1, 0xba, 0x4a, 0xb2, 0xf8, 0xcf, 0xc6, 0xde,
        0x46, 0x57, 0x33, 0x45, 0x7f, 0xc1, 0x4c, 0x7e,
        0x3b, 0x9e, 0x58, 0x97, 0x06, 0xc8, 0x8b, 0x58,
        0x25, 0x1a, 0x8c, 0x2f, 0xbc, 0x90, 0x38, 0x17,
    ],
    format: ModelFormat::GgufQwen35Moe,
    tokenizer_cid: "",
    weight_cids: &["QmdXoCVVLhTxwo8DoG7uXJKsHA5rghaavLYh5tW3Rgob8S"],
    dir_name: "MiniCPM-V-4.7-35B",
    min_vram_mb: 16_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-3 model — Gemma-4-31B ARA heretic Q4_K_M (mradermacher GGUF).
/// `model_id` MUST equal the node's `GEMMA_4_31B_MODEL_ID`.
pub const GEMMA_4_31B: ModelSpec = ModelSpec {
    name: "gemma-4-31b",
    model_id: [
        0x8b, 0x83, 0x0f, 0x57, 0x7d, 0x1e, 0xae, 0x28,
        0x6b, 0xf8, 0x5f, 0x37, 0x5b, 0x8a, 0x69, 0x17,
        0x23, 0x22, 0x57, 0xf8, 0x7c, 0x64, 0x54, 0xb2,
        0x8c, 0xfb, 0xf4, 0x4c, 0xdd, 0xd1, 0x69, 0xb6,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    weight_cids: &["QmXjFHkSXBqcpUQpdgfv9aFRnQ679jaABs3czwDgVTunsF"],
    dir_name: "Gemma-4-31B",
    min_vram_mb: 24_000,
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

/// H18 tier-4 model — Qwen3.8-27B TURBO Q6_K (DavidAU GGUF, no MTP layer).
/// `model_id` MUST equal the node's `QWEN3_8_27B_TURBO_MODEL_ID`.
pub const QWEN3_8_27B_TURBO: ModelSpec = ModelSpec {
    name: "qwen3.8-27b-turbo",
    model_id: [
        0x7a, 0xb0, 0x48, 0x41, 0xbb, 0x0b, 0x92, 0xe2,
        0xbb, 0xec, 0xdd, 0x53, 0xf8, 0xcd, 0xb0, 0x86,
        0x51, 0xbd, 0x06, 0xe7, 0x06, 0x11, 0x08, 0xa9,
        0x8d, 0x05, 0x49, 0x62, 0x86, 0xdb, 0x4c, 0xb9,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    weight_cids: &["QmWbaMThue94PHhRpmmPbCr3Yq18QW46boZRcfcLBkm4At"],
    dir_name: "Qwen3.8-27B-TURBO",
    min_vram_mb: 32_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-5 model — GLM-5.3-Flash Uncensored IQ2_XXS (BoldingBuilds GGUF), BF16 and `indexer.proj` as Q8_0.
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
}

/// File name of the n-gram tables next to a model.
pub const ENGRAM_FILE: &str = "engram.gguf";

/// The second weight file of `spec`, if it has one.
pub fn companion(spec: &ModelSpec) -> Option<Companion> {
    (spec.model_id == DEEPSEEK_V4_1_FLASH.model_id).then_some(Companion {
        cid: DEEPSEEK_V4_1_FLASH_ENGRAM_CID,
        file: ENGRAM_FILE,
        root: [
            0x3b, 0xc5, 0x06, 0xf3, 0xa9, 0x28, 0xe2, 0x3d, 0x11, 0xe5, 0x0c, 0xfd, 0xeb, 0x25, 0x94, 0x20,
            0xe1, 0x19, 0x1c, 0x18, 0x6e, 0x1b, 0xcd, 0x2c, 0x07, 0xd3, 0x50, 0xcc, 0x21, 0xa0, 0x79, 0x13,
        ],
    })
}

/// H18 models by tier. Mirror of the node's `POM_TIERS_H18`.
pub const H18_LINEUP: &[&ModelSpec] = &[&KEV_4B, &QWEN3_5_9B_Q8, &GEMMA_4_26B_A4B, &INKLING_2_MINI, &QWEN3_8_27B_TURBO, &GLM_5_3_FLASH, &DEEPSEEK_V4_1_FLASH];

/// Number of tiers of the H18 lineup. MUST equal the node's `H18_TIER_COUNT`.
pub const H18_TIER_COUNT: usize = 7;

/// Whether `model_id` is a decision model. MUST equal the node's `DECISION_MODELS_H18`.
pub fn is_decision_model(model_id: &[u8; 32]) -> bool {
    *model_id == KEV_4B.model_id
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
}

/// Mirror of the node's per-block tier table (`POM_TIERS_H6`, `POM_TIERS_H14` from the
/// private-inference gate, `POM_TIERS_H18` from the H18 gate), recomputed from the block DAA.
/// Below the H6 gate this binary refuses to mine (None) — it never produces a pre-H6-era block.
pub fn pom_tier_index(model_id: &[u8; 32], daa: u64) -> Option<u8> {
    if daa < crate::pom::pom_v3_activation_daa() {
        return None;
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
    /// 96 GB class, from the H18 gate.
    Ultra,
    /// 141 GB class, from the H18 gate.
    Max,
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
    [crate::pom::private_inference_activation_daa(), crate::pom::h18_activation_daa()]
        .into_iter()
        .filter(|g| *g != u64::MAX)
        .fold(crate::pom::pom_v3_activation_daa(), u64::max)
}

/// The tier of a `pom_tier_index` value.
pub fn tier_from_index(index: u8) -> Option<Tier> {
    Some(match index {
        0 => Tier::VeryLight,
        1 => Tier::Light,
        2 => Tier::Default,
        3 => Tier::High,
        4 => Tier::VeryHigh,
        5 => Tier::Ultra,
        6 => Tier::Max,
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
    if daa >= crate::pom::h18_activation_daa() {
        return H18_LINEUP.get(tier as usize).copied();
    }
    Some(match tier {
        Tier::VeryLight => &QWEN3_5_9B_ABLITERATED,
        Tier::Light => &GLM_4_9B_0414,
        Tier::Default => &GEMMA_4_12B_ABLITERATED,
        Tier::High if daa >= crate::pom::private_inference_activation_daa() => &QWEN3_8_27B,
        Tier::High => &QWEN3_6_27B,
        Tier::VeryHigh => &KIMI_LINEAR_48B,
        Tier::Ultra | Tier::Max => return None,
    })
}

/// Every PoM model a `tier` may still mine — the current-era model and, once a later era is
/// scheduled, its model too. Prefetched together at startup so the era crossing hot-swaps the
/// resident mining model without stalling on a mid-run download.
///
/// `chain_daa` is the network's virtual DAA score. An era spans `[gate, next_gate)`, and nothing
/// below the tip can still be mined, so an era the chain has already left needs no model. `None`
/// (height unknown) keeps every scheduled era.
pub fn pom_models_all_eras(tier: Tier, chain_daa: Option<u64>) -> Vec<&'static ModelSpec> {
    let mut gates = vec![crate::pom::pom_v3_activation_daa(), staging_daa()];
    for gate in [crate::pom::private_inference_activation_daa(), crate::pom::h18_activation_daa()] {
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
    &QWEN3_5_9B_Q8,
    &GEMMA_4_26B_A4B,
    &INKLING_2_MINI,
    &QWEN3_8_27B_TURBO,
    &GLM_5_3_FLASH,
    &DEEPSEEK_V4_1_FLASH,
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
        assert_eq!(pom_model_for_tier(daa, Tier::Light).unwrap().model_id, QWEN3_5_9B_Q8.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Default).unwrap().model_id, GEMMA_4_26B_A4B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::High).unwrap().model_id, INKLING_2_MINI.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryHigh).unwrap().model_id, QWEN3_8_27B_TURBO.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Ultra).unwrap().model_id, GLM_5_3_FLASH.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::Ultra).is_none());
        assert_eq!(pom_model_for_tier(daa, Tier::Max).unwrap().model_id, DEEPSEEK_V4_1_FLASH.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::Max).is_none());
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

    /// The per-block tier table — mirror of the node's `POM_TIERS_H14` order. `u64::MAX - 1` sits
    /// at/after every scheduled gate on any network, so this exercises the table without touching
    /// the global testnet switch.
    #[test]
    fn tier_table_mirrors_node() {
        let daa = u64::MAX - 1;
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
