# Keryx Miner

A high-performance GPU miner for **Keryx**.

Proof of work is **PoM — Proof of Model**: every nonce walks the weights of the AI model your GPU holds, so mining requires genuine possession of that model, and the tier you prove scales your share of the block reward. The same resident model answers the network's inference requests.

---

## Precompiled Binaries

Download the latest release from the [Releases page](https://github.com/Keryx-Labs/keryx-miner/releases). Each release ships three packages:

| Package | For |
|---------|-----|
| `keryx-miner-<version>-linux-amd64.zip` | Linux desktop and servers (glibc 2.34+) |
| `keryx-miner-<version>_hiveos.tar.gz` | HiveOS rigs (install as a custom miner from the archive URL) |
| `keryx-miner-<version>-win64-amd64.zip` | Windows 10/11 |

Every package carries native CUDA kernels for **every GPU from Turing to Blackwell** (RTX 20/30/40/50, RTX PRO 6000, A100, H100, H200, B200) and the CUDA runtime libraries it needs, next to the binary. The host needs an NVIDIA driver **595 or newer**, and the card at least **8 GB of VRAM**, which the smallest model takes. GTX 16xx cards have less than that and cannot mine. Volta (V100) and Pascal (GTX 10xx) are not supported: their drivers stop before 595.

---

## Source Code

This repository distributes the precompiled releases. The source of the versions up to v0.6.5 stays available in its history and under the matching tags; later versions are published as binaries only.

Bug reports and suggestions are welcome on [Discord](https://discord.gg/U9eDmBUKTF). For a vulnerability, follow [SECURITY.md](SECURITY.md).

---

## Usage

```bash
./keryx-miner --mining-address keryx:YOUR_ADDRESS
```

Inference is not optional. A miner that holds no model cannot prove possession and cannot mine — there is no PoW-only mode.

### Startup checks

Before mining, the miner verifies that the CUDA runtime and the inference engine load, then runs a tiny kernel on **each mining GPU** through the engine. A library without kernels for one of your cards makes the miner stop with a message naming the GPU, instead of aborting on the first inference request hours later (which costs strikes). `--skip-engine-probe` bypasses that last check if you are sure it is wrong.

`--exit-on-disconnect` makes the miner exit instead of reconnecting when the node or pool connection drops while the GPUs are active, for supervised setups (HiveOS, pm2) that restart it.

### Model tiers

One tier, one model. The flag you pick decides which model your GPU must hold, and the tier you prove through PoM (Proof of Model) scales your share of the block reward: the higher the tier, the larger the miner cut.

| Flag | Model | Quant | Min VRAM |
|------|-------|-------|----------|
| `--very-light` | Kev-4B | Q8_0 | 8 GB+ |
| `--light` | GLiDE-9B | Q8_0 | 12 GB+ |
| *(none, default)* | Gemma-4-26B-A4B | IQ3_M | 16 GB+ |
| `--high` | Cerno-27B | Q4_K_M | 24 GB+ |
| `--very-high` | Inkling-2-Mini | Q6_K | 32 GB+ |
| `--ultra` | Qwen4-35B-A3B | Q8_0 | 48 GB+ |
| `--very-ultra` | Ling-3.2-air | IQ4_XS | 80 GB+ |
| `--max` | GLM-5.3-Flash | IQ2_XXS | 96 GB+ |
| `--very-max` | DeepSeek-V4.1-Flash | IQ2_XXS | 141 GB+ |

Two tiers also read lookup tables from host memory, on top of the VRAM above: `--ultra` (Qwen4 n-gram table) needs about 24 GB of free system RAM, and `--very-max` (DeepSeek Engram tables) about 120 GB.

Tiers are **not cumulative**: each one serves exactly one model, and a card that cannot hold the model you asked for falls back to a tier it can actually serve.

On a multi-GPU rig the tier is assigned per card from its VRAM, so a mixed rig runs several tiers side by side. `--force-model` overrides that per GPU, in CUDA driver order:

```bash
./keryx-miner --mining-address keryx:YOUR_ADDRESS --force-model light,very-high
```

The model is loaded **on demand** when a request arrives and cached between requests. Mining pauses on that GPU during inference, then resumes automatically.

### Faster proof build (optional)

`--resident-tree` holds the full Merkle tree in RAM, so building a block's proof is a lookup instead of an on-the-fly recompute. It needs roughly **2× the model size in system RAM** (not VRAM). If the machine doesn't have the RAM, the miner logs a warning and keeps the default disk-backed path, so enabling it is always safe.

```bash
./keryx-miner --mining-address keryx:YOUR_ADDRESS --resident-tree
```

### Getting the models

Nothing to download by hand: on first run the miner fetches the model for your tier over IPFS and caches it. It looks for the weights at:

```
<directory of the keryx-miner executable>/models/<Model-Name>/model.gguf
```

Point it somewhere else with `--models-dir /path/to/models` (or the `KERYX_MODELS_DIR` environment variable). The path you give is the **root** — the miner still appends `<Model-Name>/model.gguf` under it.

If IPFS is slow or blocked on your network, download the archive and unzip it into that models folder. Keep the folder name exactly as listed below, and use `--ipfs-url` if you would rather point at a different gateway.

| Model | Folder | Download |
|-------|--------|----------|
| Kev-4B | `Kev-4B` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/Kev-4B.zip) |
| GLiDE-9B | `GLiDE-9B-Q8_0` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/GLiDE-9B-Q8_0.zip) |
| Gemma-4-26B-A4B | `Gemma-4-26B-A4B-IQ3_M` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/Gemma-4-26B-A4B-IQ3_M.zip) |
| Cerno-27B | `Cerno-27B` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/Cerno-27B.zip) |
| Inkling-2-Mini | `Inkling-2-Mini-Q6_K` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/Inkling-2-Mini-Q6_K.zip) |
| Qwen4-35B-A3B | `Qwen4-35B-A3B` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/Qwen4-35B-A3B.zip) |
| Ling-3.2-air | `Ling-3.2-air` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/Ling-3.2-air.zip) |
| GLM-5.3-Flash | `GLM-5.3-Flash` | [zip](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/GLM-5.3-Flash.zip) |
| DeepSeek-V4.1-Flash | `DeepSeek-V4.1-Flash-1214` | [model.gguf](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/DeepSeek-V4.1-Flash-1214/model.gguf) and [engram.gguf](https://huggingface.co/datasets/Keryx-Labs/models/resolve/main/DeepSeek-V4.1-Flash-1214/engram.gguf), both in the folder |

A correct manual install looks like this — the miner writes the `.ok` marker itself once it has validated the file, so there is no need to create it:

```
keryx-miner
models/
└── Cerno-27B/
    └── model.gguf
```

If the miner still downloads a model although the folder is there, check your tier flag before anything else: the flag decides **which** model is requested, `--models-dir` only says **where** to look.

### Escrow state durability

Escrow claim state lives in two files next to the miner: `escrow_state.json`, a snapshot rewritten every 10 minutes (and on shutdown), and `escrow_state.journal`, an append-only log of every change since that snapshot, synced within 2 seconds. On start the snapshot is loaded and the journal replayed, so a crash loses at most the last 2 seconds of claims. Both files are written through a same-directory temporary file and atomically installed; an unreadable key or a malformed snapshot stops escrow initialization without replacing the existing files.

On HiveOS, the durable files live outside the replaceable miner package, under `/hive/miners/custom/keryx-miner-state/` (`escrow.key`, `escrow_state.json`, `escrow_state.journal`), with directory mode `0700`. See [docs/hiveos.md](docs/hiveos.md) before upgrading a rig.

### All options

```bash
./keryx-miner --help
```

---

## Connect

* **Website:** [keryx-labs.com](https://keryx-labs.com)
* **X (Twitter):** [@Keryx_Labs](https://x.com/Keryx_Labs)
* **Discord:** [Join the Community](https://discord.gg/U9eDmBUKTF)

---

## License

From v0.6.6, the packages are free to use for mining, under the [Keryx Miner Binary License](LICENSE): no redistribution, modification or reverse engineering. The source already published here keeps its MIT/Apache-2.0 license.

Keryx Miner is derived from [kaspa-miner](https://github.com/tmrlvi/kaspa-miner); the original license is in [LICENSE-APACHE](LICENSE-APACHE), credits and third-party licenses are in [NOTICE](NOTICE) and [THIRD-PARTY-LICENSES.txt](THIRD-PARTY-LICENSES.txt).

---

> "Intelligence is the message. Keryx is the messenger."
