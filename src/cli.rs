use clap::Parser;
use log::LevelFilter;

use crate::Error;

#[derive(Parser, Debug)]
#[clap(name = "keryx-miner", version, about = "A Keryx high performance GPU miner with Proof-of-Model and on-chain inference\n\nModel tiers from First Contact — one model per tier (default: Gemma-4-26B-A4B):\n  --very-light Kev-4B (Q8_0) — 8GB+ VRAM, decision model\n  --light      GLiDE-9B (Q8_0) — 12GB+ VRAM, decision model\n  (default)    Gemma-4-26B-A4B (IQ3_M) — 16GB+ VRAM\n  --high       Cerno-27B (Q4_K_M) — 24GB+ VRAM, decision model\n  --very-high  Inkling-2-Mini (Q6_K) — 32GB+ VRAM\n  --ultra      Qwen4-35B-A3B (Q8_0) — 48GB+ VRAM\n  --very-ultra Ling-3.2-air (IQ4_XS) — 80GB+ VRAM\n  --max        GLM-5.3-Flash (IQ2_XXS) — 96GB+ VRAM\n  --very-max   DeepSeek-V4.1-Flash (IQ2_XXS) — 141GB+ VRAM\n\nBefore First Contact the H18 lineup applies (Gemma-4-26B-A4B IQ4_XS, Inkling-2-Mini Q5_K, Qwen3.8-27B-TURBO), and --ultra mines the --very-high model.", term_width = 0)]
pub struct Opt {
    // ── Inference ─────────────────────────────────────────────────────

    #[clap(
        long = "very-light",
        help = "Model tier 0: Kev-4B (Q8_0) — 8GB+ VRAM, decision model",
        help_heading = "Inference",
        conflicts_with_all = &["light", "high", "very-high", "ultra", "very-ultra", "max", "very-max"]
    )]
    pub very_light: bool,

    #[clap(
        long = "light",
        help = "Model tier 1: GLiDE-9B (Q8_0) — 12GB+ VRAM, decision model",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "high", "very-high", "ultra", "very-ultra", "max", "very-max"]
    )]
    pub light: bool,

    #[clap(
        long = "high",
        help = "Model tier 3: Cerno-27B (Q4_K_M) — 24GB+ VRAM, decision model",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "light", "very-high", "ultra", "very-ultra", "max", "very-max"]
    )]
    pub high: bool,

    #[clap(
        long = "very-high",
        help = "Model tier 4: Inkling-2-Mini (Q6_K) — 32GB+ VRAM",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "light", "high", "ultra", "very-ultra", "max", "very-max"]
    )]
    pub very_high: bool,

    #[clap(
        long = "ultra",
        help = "Model tier 5: Qwen4-35B-A3B (Q8_0) — 48GB+ VRAM; the tier-4 model before First Contact",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "very-ultra", "max", "very-max"]
    )]
    pub ultra: bool,

    #[clap(
        long = "very-ultra",
        help = "Model tier 6: Ling-3.2-air (IQ4_XS) — 80GB+ VRAM",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "max", "very-max"]
    )]
    pub very_ultra: bool,

    #[clap(
        long = "max",
        help = "Model tier 7: GLM-5.3-Flash (IQ2_XXS) — 96GB+ VRAM",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "very-ultra", "very-max"]
    )]
    pub max: bool,

    #[clap(
        long = "very-max",
        help = "Model tier 8: DeepSeek-V4.1-Flash (IQ2_XXS) — 141GB+ VRAM",
        help_heading = "Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "very-ultra", "max"]
    )]
    pub very_max: bool,

    #[clap(
        long = "force-model",
        value_name = "TIER[,TIER...]",
        help = "Force the model tier per GPU (CUDA-driver order, CSV): e.g. --force-model light,very-high \
                → GPU0=light, GPU1=very-high. Names: very-light|light|default|high|very-high|ultra|very-ultra|max|very-max. Bypasses the \
                per-card VRAM check (an undersized card will OOM); unlisted/extra cards keep auto best-fit.",
        help_heading = "Inference"
    )]
    pub force_model: Option<String>,

    #[clap(
        long = "ipfs-url",
        help = "IPFS Kubo API URL for uploading inference results",
        help_heading = "Inference",
        default_value = "http://127.0.0.1:5001"
    )]
    pub ipfs_url: String,

    #[clap(
        long = "models-dir",
        help = "Directory where model files are stored/downloaded (overrides default <exe_dir>/models)",
        help_heading = "Inference"
    )]
    pub models_dir: Option<String>,

    #[clap(
        long = "hiveos",
        help = "Enable HiveOS defaults (uses /hive/miners/custom/models when --models-dir is not set)",
        help_heading = "Inference"
    )]
    pub hiveos: bool,

    #[clap(
        long = "resident-tree",
        help = "Hold the full Merkle tree in RAM for faster proof build (needs ~2x model size of system RAM; falls back to disk if unavailable)",
        help_heading = "Inference"
    )]
    pub resident_tree: bool,

    #[clap(
        long = "escrow-key-file",
        help = "Path to the escrow private key file (auto-generated if absent)",
        help_heading = "Inference",
        default_value = "escrow.key"
    )]
    pub escrow_key_file: String,

    #[clap(
        long = "escrow-cert",
        help = "Escrow delegation cert as 128 hex chars, for setups that cannot drop a file (HiveOS). Wins over --escrow-cert-file",
        help_heading = "Inference"
    )]
    pub escrow_cert: Option<String>,

    #[clap(
        long = "escrow-cert-file",
        help = "Path to the escrow delegation cert produced by `keryx-cli delegate-escrow` (required from H6)",
        help_heading = "Inference",
        default_value = "escrow.cert"
    )]
    pub escrow_cert_file: String,

    #[clap(
        long = "escrow-state-file",
        help = "Path to the escrow claim state file",
        help_heading = "Inference",
        default_value = "escrow_state.json"
    )]
    pub escrow_state_file: String,

    #[clap(
        long = "recover-escrow",
        help = "Rebuild escrow_state.json by querying the Keryx public API. Exits after recovery.",
        help_heading = "Inference"
    )]
    pub recover_escrow: bool,

    #[clap(
        long = "skip-engine-probe",
        help = "Skip the startup check that the inference library has CUDA kernels for every mining GPU",
        help_heading = "Inference"
    )]
    pub skip_engine_probe: bool,

    #[clap(
        long = "exit-on-disconnect",
        help = "Exit instead of reconnecting when the node or pool connection drops while GPU workers are active (for supervised setups such as HiveOS)"
    )]
    pub exit_on_disconnect: bool,

    #[clap(
        long = "recover-escrow-api",
        help = "Base URL of the Keryx API to use for escrow recovery",
        help_heading = "Inference",
        default_value = "https://keryx-labs.com"
    )]
    pub recover_escrow_api: String,

    // ── Mining ────────────────────────────────────────────────────────────────

    #[clap(short, long, help = "Enable debug logging level")]
    pub debug: bool,

    #[clap(short = 'a', long = "mining-address", help = "The Keryx address for the miner reward")]
    pub mining_address: Option<String>,

    #[clap(short = 's', long = "keryxd-address", default_value = "127.0.0.1", help = "The IP of the keryxd instance")]
    pub keryxd_address: String,

    #[clap(long, default_value = "30", help = "Idle interval before a Stratum keepalive")]
    pub stratum_keepalive_seconds: u64,

    #[clap(long, default_value = "120", help = "Stratum keepalive response timeout in seconds")]
    pub stratum_keepalive_timeout_seconds: u64,

    #[clap(long = "pool-password", default_value = "x", help = "Password sent with mining.authorize (e.g. d=4 for a fixed difficulty)")]
    pub pool_password: String,

    #[clap(long = "pool-ca-file", help = "Extra PEM certificate authority trusted for stratum+ssl:// pools")]
    pub pool_ca_file: Option<String>,

    #[clap(short, long, help = "Keryxd port [default: Mainnet = 22110, Testnet = 22210]")]
    port: Option<u16>,

    #[clap(
        long,
        help = "Use testnet instead of mainnet: default port 22210 and testnet DAA activation gates (PoM/H3 from genesis, H4/H5 at 3000) [default: false]"
    )]
    testnet: bool,

    #[clap(short = 't', long = "threads", help = "Amount of CPU miner threads to launch [default: 0]")]
    pub num_threads: Option<u16>,

    #[clap(
        long = "mine-when-not-synced",
        help = "Mine even when keryxd says it is not synced",
        long_help = "Mine even when keryxd says it is not synced, only useful when passing `--allow-submit-block-when-not-synced` to keryxd  [default: false]"
    )]
    pub mine_when_not_synced: bool,

    #[clap(
        long = "serve-underpaid",
        help = "Also answer requests paid below the guaranteed price (the network does not require an answer to them)"
    )]
    pub serve_underpaid: bool,

    #[cfg(feature = "block-celebration")]
    #[clap(
        long = "block-celebration",
        help = "Enable the TUI block-accepted animation and sound (requires a build with the block-celebration feature)",
        help_heading = "Terminal UI"
    )]
    pub block_celebration: bool,

    #[clap(
        long = "stats-bind",
        help = "Stats API bind address (e.g. 0.0.0.0, 127.0.0.1)",
        help_heading = "Monitoring",
        default_value = "127.0.0.1"
    )]
    pub stats_bind: String,

    #[clap(
        long = "stats-port",
        help = "Stats API TCP port",
        help_heading = "Monitoring",
        default_value_t = 3338u16
    )]
    pub stats_port: u16,

    #[clap(
        long = "plain-log-file",
        help = "Write plain text logs to this file path (default keryx-miner.log, rotated at 64 MiB; empty to disable)",
        help_heading = "Monitoring"
    )]
    pub plain_log_file: Option<String>,
}

impl Opt {
    pub fn process(&mut self) -> Result<(), Error> {
        // Switch every DAA activation gate (PoM + PoW salts) to its testnet value before any
        // mining state is built — see `pom::set_testnet`.
        keryx_miner::pom::set_testnet(self.testnet);
        if self.recover_escrow {
            return Ok(());
        }
        if self.mining_address.is_none() {
            return Err("--mining-address is required".into());
        }
        if self.keryxd_address.is_empty() {
            self.keryxd_address = "127.0.0.1".to_string();
        }

        if !self.keryxd_address.contains("://") {
            let port_str = self.port().to_string();
            let (keryxd, port) = match self.keryxd_address.contains(':') {
                true => self.keryxd_address.split_once(':').expect("We checked for `:`"),
                false => (self.keryxd_address.as_str(), port_str.as_str()),
            };
            self.keryxd_address = format!("grpc://{}:{}", keryxd, port);
        }
        log::info!("keryxd address: {}", self.keryxd_address);

        if self.num_threads.is_none() {
            self.num_threads = Some(0);
        }

        Ok(())
    }

    fn port(&mut self) -> u16 {
        *self.port.get_or_insert(if self.testnet { 22210 } else { 22110 })
    }

    pub fn log_level(&self) -> LevelFilter {
        if self.debug {
            LevelFilter::Debug
        } else {
            LevelFilter::Info
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn model_tier_conflicts_reference_valid_arguments() {
        Opt::command().debug_assert();
        assert!(Opt::try_parse_from(["keryx-miner", "--very-light", "--very-high"]).is_err());
    }

    #[test]
    fn datacenter_tier_flags() {
        assert!(Opt::try_parse_from(["keryx-miner", "--ultra"]).unwrap().ultra);
        assert!(Opt::try_parse_from(["keryx-miner", "--very-ultra"]).unwrap().very_ultra);
        assert!(Opt::try_parse_from(["keryx-miner", "--max"]).unwrap().max);
        assert!(Opt::try_parse_from(["keryx-miner", "--ultra", "--very-ultra"]).is_err());
        assert!(Opt::try_parse_from(["keryx-miner", "--very-ultra", "--max"]).is_err());
        assert!(Opt::try_parse_from(["keryx-miner", "--very-max"]).unwrap().very_max);
        assert!(Opt::try_parse_from(["keryx-miner", "--max", "--very-max"]).is_err());
    }

    #[cfg(feature = "block-celebration")]
    #[test]
    fn block_celebration_requires_runtime_opt_in() {
        let disabled = Opt::try_parse_from(["keryx-miner"]).unwrap();
        let enabled = Opt::try_parse_from(["keryx-miner", "--block-celebration"]).unwrap();
        assert!(!disabled.block_celebration);
        assert!(enabled.block_celebration);
    }
}
