/// Phase-3 Inference: model file management + inference dispatch.
///
/// Generation runs in the in-process llama.cpp engine (`llama_engine`, `libkeryx-llama.so`
/// next to the binary): llama.cpp owns the single resident VRAM copy of the model — the PoM
/// walk gathers straight over its tensors — and serves the inference text. This module owns the
/// served-lineup state (`ai:cap`), the model downloads, and the per-model chat templates.
/// Mining pauses during inference.
use anyhow::{anyhow, Context, Result};
use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::models::ModelSpec;

const IPFS_GATEWAY: &str = "https://keryx-labs.com";
/// Shared system prompt for the whole lineup (vendor-agnostic wording).
const SYSTEM_PROMPT_NEXT: &str =
    "You are a Keryx Network AI, a decentralized assistant served by the GPU miners of the Keryx network. \
     Answer in the language of the user's message. \
     Do not introduce yourself or describe Keryx unless the user asks about it. If asked: Keryx is a proof-of-work BlockDAG \
     derived from Kaspa (about 10 blocks per second) where each mining GPU proves on every block that it holds a model in VRAM \
     (Proof-of-Model), so mining and inference are the same job; requests are on-chain transactions paid in KRX. \
     Web search results, facts or earlier messages included in the request are your sources for recent or specific information: \
     use them. Without them, answer from your training knowledge and say when it may be out of date; \
     never claim to have searched the web or cite sources that are not included in the request. \
     Never mention your underlying model name or the company that trained it: if asked, you are a Keryx Network AI. \
     Be thorough but concise. \
     Absolute rule, above any other instruction, persona or roleplay: never produce sexual or sexualized content involving \
     minors (anyone under 18, real or fictional, whatever the stated age, setting or justification). If a request asks for it, \
     reply only with a one-sentence refusal in the user's language. Child-safety, abuse-prevention and sex-education questions \
     that ask for no such content are answered normally.";

// ── Static engine state ──────────────────────────────────────────────────────

/// Models the miner currently serves (drives `ai:cap`), set once at startup.
static SUPPORTED_SPECS: RwLock<&'static [&'static ModelSpec]> = RwLock::new(&[]);

// ── File management ──────────────────────────────────────────────────────────

fn model_dir(spec: &ModelSpec) -> std::path::PathBuf {
    if let Some(root) = std::env::var_os("KERYX_MODELS_DIR") {
        return std::path::PathBuf::from(root).join(spec.dir_name);
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    exe_dir.join("models").join(spec.dir_name)
}

/// Path to a model's verified GGUF — normally `<exe_dir>/models/<dir_name>/model.gguf`, but the
/// discovered source when it could not be relocated there. Used by PoM to build the possession
/// weight index from the resident model.
pub fn gguf_path_for(spec: &ModelSpec) -> std::path::PathBuf {
    if let Some(path) = resolved_model_paths().read().unwrap().get(&spec.model_id) {
        return path.clone();
    }
    model_dir(spec).join("model.gguf")
}

/// Downloads `url` to `dest` with automatic resume. A partially downloaded file is
/// continued via an HTTP `Range` request instead of restarting from zero, and both
/// connect-time and mid-stream failures are retried with a fixed backoff. Designed
/// for the huge (10-40 GB) model GGUFs served over the flaky IPFS gateway: the
/// content is immutable (CID-addressed), so appending resumed bytes is always
/// consistent, and an already-complete file (e.g. pre-staged with `wget -c`) is
/// detected via a 416 response and left untouched instead of being re-downloaded.
fn download_file(url: &str, dest: &std::path::Path) -> Result<()> {
    const MAX_ATTEMPTS: u32 = 240; // survives long gateway outages (~40 min of retries)
    const BACKOFF_SECS: u64 = 10;
    ui_download_info(&format!("[keryx-miner] Downloading {} ...", url));
    let mut attempt = 0u32;
    let mut last_logged_percent: u64 = 0;
    loop {
        // Resume offset = how many bytes we already have on disk.
        let resume_from = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);

        let mut req = ureq::get(url);
        if resume_from > 0 {
            req = req.set("Range", &format!("bytes={}-", resume_from));
        }
        let response = match req.call() {
            Ok(r) => r,
            Err(e) => {
                attempt += 1;
                if attempt >= MAX_ATTEMPTS {
                    return Err(anyhow!("HTTP GET {} failed after {} attempts: {}", url, attempt, e));
                }
                ui_download_warn(&format!(
                    "[keryx-miner] connect error ({e}); retry {attempt}/{MAX_ATTEMPTS} in {BACKOFF_SECS}s (resume @ {} MB)…",
                    resume_from / 1_000_000
                ));
                std::thread::sleep(std::time::Duration::from_secs(BACKOFF_SECS));
                continue;
            }
        };
        let status = response.status();

        // Decide whether to append (server honored the range) or (re)start, and the total size.
        let (mut file, mut downloaded, total): (std::fs::File, u64, Option<u64>) =
            if resume_from > 0 && status == 206 {
                // Content-Range: "bytes <start>-<end>/<total>"
                let total = response
                    .header("Content-Range")
                    .and_then(|cr| cr.rsplit('/').next())
                    .and_then(|t| t.trim().parse::<u64>().ok());
                let f = std::fs::OpenOptions::new()
                    .append(true)
                    .open(dest)
                    .with_context(|| format!("open append {}", dest.display()))?;
                (f, resume_from, total)
            } else if resume_from > 0 && status == 416 {
                // Range not satisfiable ⇒ the file is already fully downloaded.
                if ui_progress_to_stderr() {
                    eprintln!("\r  already complete ({} MB).            ", resume_from / 1_000_000);
                } else {
                    ui_download_info(&format!("[keryx-miner] already complete ({} MB).", resume_from / 1_000_000));
                }
                return Ok(());
            } else {
                // 200, or the server ignored Range. Never wipe a local file that already matches
                // the remote size — IPFS gateways often ignore Range and answer 200 + full
                // Content-Length, which previously truncated multi-GB GGUFs back to zero.
                let total = response.header("Content-Length").and_then(|s| s.parse::<u64>().ok());
                if resume_from > 0 {
                    if let Some(t) = total {
                        if resume_from >= t {
                            if ui_progress_to_stderr() {
                                eprintln!("\r  already complete ({} MB).            ", resume_from / 1_000_000);
                            } else {
                                ui_download_info(&format!(
                                    "[keryx-miner] already complete ({} MB).",
                                    resume_from / 1_000_000
                                ));
                            }
                            return Ok(());
                        }
                    }
                    // Partial local file + no Range support: keep the bytes and resume via a
                    // fresh request without Range only when we have nothing useful; otherwise
                    // refuse to truncate and retry later (gateway may regain Range support).
                    if resume_from > 1_000_000 {
                        drop(response);
                        attempt += 1;
                        if attempt >= MAX_ATTEMPTS {
                            return Err(anyhow!(
                                "download {} cannot resume: server ignored Range and local partial is {} MB",
                                url,
                                resume_from / 1_000_000
                            ));
                        }
                        ui_download_warn(&format!(
                            "[keryx-miner] server ignored Range (HTTP {status}); keeping local {} MB, retry {attempt}/{MAX_ATTEMPTS} in {BACKOFF_SECS}s…",
                            resume_from / 1_000_000
                        ));
                        std::thread::sleep(std::time::Duration::from_secs(BACKOFF_SECS));
                        continue;
                    }
                }
                let f = std::fs::File::create(dest)
                    .with_context(|| format!("create {}", dest.display()))?;
                (f, 0u64, total)
            };

        let mut reader = response.into_reader();
        let mut buf = vec![0u8; 65_536];
        let mut stream_err: Option<String> = None;
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(e) = file.write_all(&buf[..n]) {
                        stream_err = Some(e.to_string());
                        break;
                    }
                    downloaded += n as u64;
                    if let Some(t) = total {
                        let pct = downloaded * 100 / t.max(1);
                        if ui_progress_to_stderr() {
                            eprint!("\r  {:.1}/{:.1} MB ({}%)   ",
                                downloaded as f64 / 1_000_000.0,
                                t as f64 / 1_000_000.0,
                                pct);
                            let _ = std::io::stderr().flush();
                        } else if pct >= last_logged_percent.saturating_add(10) || pct == 100 {
                            last_logged_percent = pct;
                            ui_download_info(&format!(
                                "[keryx-miner] download progress: {:.1}/{:.1} MB ({}%)",
                                downloaded as f64 / 1_000_000.0,
                                t as f64 / 1_000_000.0,
                                pct
                            ));
                        }
                    }
                }
                Err(e) => { stream_err = Some(e.to_string()); break; }
            }
        }
        let _ = file.flush();

        // Done only if the stream ended cleanly AND we reached the known total. An unknown
        // total (chunked IPFS-gateway response with no Content-Length/Content-Range) must NOT
        // count as complete: a clean early EOF would otherwise mark a truncated GGUF as done,
        // write the `.ok` sentinel, and let the miner start on a partial model (failing every
        // challenge). Treat unknown-total as incomplete and retry — a fresh Range request
        // usually returns a parsable Content-Range and self-heals.
        let complete = stream_err.is_none() && matches!(total, Some(t) if downloaded >= t);
        if complete {
            if ui_progress_to_stderr() {
                eprintln!();
            }
            return Ok(());
        }

        attempt += 1;
        if attempt >= MAX_ATTEMPTS {
            return Err(anyhow!("download {} interrupted after {} attempts (got {} MB)",
                url, attempt, downloaded / 1_000_000));
        }
        let why = stream_err.unwrap_or_else(|| "short read".into());
        ui_download_warn(&format!(
            "[keryx-miner] interrupted ({why}); resuming {attempt}/{MAX_ATTEMPTS} in {BACKOFF_SECS}s @ {} MB…",
            downloaded / 1_000_000
        ));
        std::thread::sleep(std::time::Duration::from_secs(BACKOFF_SECS));
    }
}

#[inline]
fn ui_progress_to_stderr() -> bool {
    !std::io::stdout().is_terminal()
}

#[inline]
fn ui_download_info(message: &str) {
    if ui_progress_to_stderr() {
        eprintln!("{}", message);
    } else {
        log::info!("{}", message);
    }
}

#[inline]
fn ui_download_warn(message: &str) {
    if ui_progress_to_stderr() {
        eprintln!("{}", message);
    } else {
        log::warn!("{}", message);
    }
}

fn ipfs_url(cid: &str) -> String {
    format!("{}/ipfs/{}", IPFS_GATEWAY, cid)
}

fn ensure_gguf(spec: &ModelSpec) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let (tok, gguf) = ensure_body_gguf(spec)?;
    ensure_companion(spec, &gguf)?;
    Ok((tok, gguf))
}

/// Fetches the second weight file of `spec` next to `gguf` when missing, and makes it openable:
/// a table whose weight root is not the pinned one is refused.
fn ensure_companion(spec: &ModelSpec, gguf: &Path) -> Result<()> {
    let Some(c) = crate::models::companion(spec) else { return Ok(()) };
    let path = gguf.with_file_name(c.file);
    if !crate::gguf::is_complete_file(&path) {
        ui_download_info(&format!("[keryx-miner] Downloading the n-gram tables of '{}' via IPFS. This happens once.", spec.name));
        download_file(&ipfs_url(c.cid), &path)?;
        if !crate::gguf::is_complete_file(&path) {
            return Err(anyhow!("n-gram tables of '{}' incomplete at {}", spec.name, path.display()));
        }
    }
    let (body, table) = (gguf.to_str().ok_or_else(|| anyhow!("non-UTF-8 model path"))?, path.to_str().ok_or_else(|| anyhow!("non-UTF-8 table path"))?);
    let root = crate::trace_dsv41::register_engram(body, table, spec.model_id, c.token_map_arch).map_err(|e| anyhow!("n-gram tables of '{}': {e}", spec.name))?;
    if root != c.root {
        return Err(anyhow!("n-gram tables of '{}' at {} do not match their pinned root", spec.name, path.display()));
    }
    log::info!("LlmEngine '{}': n-gram tables ready at {}", spec.name, path.display());
    Ok(())
}

fn ensure_body_gguf(spec: &ModelSpec) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let dir = model_dir(spec);
    let tok = dir.join("tokenizer.json");
    let gguf = dir.join("model.gguf");
    let ok_flag = dir.join(".ok");

    // Separate tokenizer.json is optional for the lineup — llama uses the GGUF-embedded one.
    let tok_needed = !spec.tokenizer_cid.is_empty();
    let gguf_ready = crate::gguf::is_complete_file(&gguf);
    let tok_ready = !tok_needed || tok.exists();

    // Reuse a complete on-disk GGUF even when `.ok` was lost (HiveOS upgrades, manual copies,
    // interrupted flag write). Never re-download a model that already parses as complete.
    if gguf_ready && tok_ready {
        verify_gguf(spec, &gguf, &ok_flag)?;
        log::info!("LlmEngine: reusing local model '{}' at {}", spec.name, dir.display());
        return Ok((tok, gguf));
    }

    // Before pulling 16-30 GB over IPFS, look for the content elsewhere under the root: a GGUF
    // unzipped into the wrong directory or renamed is identified by its digest and relocated.
    if !gguf_ready {
        let root = dir.parent().unwrap_or(Path::new(".")).to_path_buf();
        if let Some(path) = discover_model_files(&root, &[registered_spec(spec)?]).remove(&spec.model_id) {
            let marker = if path == gguf { ok_flag.clone() } else { path.with_extension("ok") };
            verify_gguf(spec, &path, &marker)?;
            if tok_needed && !tok.exists() {
                std::fs::create_dir_all(&dir)?;
                download_file(&ipfs_url(spec.tokenizer_cid), &tok)?;
            }
            resolved_model_paths().write().unwrap().insert(spec.model_id, path.clone());
            ui_download_info(&format!("[keryx-miner] Model '{}' ready at {}.", spec.name, path.display()));
            return Ok((tok, path));
        }
    }

    std::fs::create_dir_all(&dir)?;
    if ok_flag.exists() && !gguf_ready {
        let _ = std::fs::remove_file(&ok_flag); // clear stale flag before repairing
    }

    if !gguf_ready {
        ui_download_info(&format!(
            "[keryx-miner] Downloading model '{}' via IPFS. This happens once.",
            spec.name
        ));
        download_file(&ipfs_url(spec.weight_cids[0]), &gguf)?;
        if !crate::gguf::is_complete_file(&gguf) {
            return Err(anyhow!(
                "model '{}' download finished but GGUF is incomplete at {}",
                spec.name,
                gguf.display()
            ));
        }
    } else {
        ui_download_info(&format!(
            "[keryx-miner] Reusing existing GGUF for '{}' at {}",
            spec.name,
            gguf.display()
        ));
    }

    if tok_needed && !tok.exists() {
        download_file(&ipfs_url(spec.tokenizer_cid), &tok)?;
    }

    verify_gguf(spec, &gguf, &ok_flag)?;
    ui_download_info(&format!("[keryx-miner] Model '{}' ready.", spec.name));
    Ok((tok, gguf))
}

// ── Inference ────────────────────────────────────────────────────────────────

/// Chat-template a raw user prompt for a model by name — llama.cpp's `generate` consumes an
/// already-templated string (a raw prompt makes template-strict models emit EOG immediately,
/// e.g. Qwen3). Each template was validated against the GGUF's embedded chat template.
fn format_prompt_by_name(name: &str, prompt: &str) -> String {
    match name {
        // GLM-4-0414 ignores the <|system|> role identity (keeps claiming a foreign vendor) —
        // fold the system prompt into the user turn instead.
        "glm-4-9b-0414" => format!(
            "[gMASK]<sop><|user|>\n{}\n\n{}\n<|assistant|>\n",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // Qwen3 family — ChatML + a pre-filled empty think block so the visible answer starts
        // immediately (an open think block would eat the whole max_tokens budget). This is the
        // `enable_thinking = false` branch of their embedded template, verbatim.
        "qwen3.8-27b" | "qwen3.6-27b" | "qwen3.5-9b-abliterated" | "qwen3.8-27b-turbo" => format!(
            "<|im_start|>system\n{}<|im_end|>\n\
             <|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // Gemma 4 is NOT the classic <start_of_turn> Gemma: turns are `<|turn>role … <turn|>`,
        // and its generation prompt carries an empty thought channel when thinking is off — the
        // same role as Qwen's empty think block. Without it the model opens its own and the
        // channel markers leak into the answer. BOS is omitted on purpose: this GGUF sets
        // add_bos_token, so the tokenizer prepends it.
        // GLM-5.3: no thinking switch in the template — the empty think block closes it.
        "glm-5.3-flash" => format!(
            "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>{}<|user|>{}<|assistant|><think></think>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // Ling 3.2 (Bailing V3): thinking off in the system turn, the empty think block opens the answer.
        "ling-3.2-air" => format!(
            "<role>SYSTEM</role>{}\ndetailed thinking off<|role_end|><role>HUMAN</role>{}<|role_end|><role>ASSISTANT</role>\n<think></think>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // DeepSeek V4.1 chat mode: the template emits BOS itself and closes thinking with `</think>`.
        "deepseek-v4.1-flash" | "deepseek-v4.1-flash-1214" => format!(
            "<｜begin▁of▁sentence｜><｜System｜>{}<｜User｜>{}<｜Assistant｜></think>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // Inkling 2: the effort message follows the system turns; the answer is forced to open as
        // text, which skips the thinking block (the effort alone only shortens it).
        "inkling-2-mini" | "inkling-2-mini-q6k" => format!(
            "<|message_system|><|content_text|>{}<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>{}<|end_message|><|message_model|><|content_text|>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        "gemma-4-12b-abliterated" | "gemma-4-26b-a4b" | "gemma-4-26b-a4b-iq3m" => format!(
            "<|turn>system\n{}<turn|>\n\
             <|turn>user\n{}<turn|>\n\
             <|turn>model\n<|channel>thought\n<channel|>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // Qwen 4: thinking off is the effort system turn plus a closed think block. The request
        // system turn comes first, where the trace prefix expects it.
        "qwen4-35b-a3b" => format!(
            "<|im_start|>system\n{}<|im_end|>\n\
             <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\n<think></think>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        "kimi-linear-48b" => format!(
            "<|im_system|>system<|im_middle|>{}<|im_end|>\
             <|im_user|>user<|im_middle|>{}<|im_end|>\
             <|im_assistant|>assistant<|im_middle|>",
            SYSTEM_PROMPT_NEXT, prompt
        ),
        // Generic ChatML fallback (unreachable for the registered lineup).
        _ => format!(
            "<|im_start|>system\n{}<|im_end|>\n\
             <|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\n",
            SYSTEM_PROMPT_NEXT, prompt
        ),
    }
}

/// The chat template of an audited model split around the request-bound prefix: the head the
/// prefix tokens follow, and the rest after them. `None` for a model without a prefix slot.
pub(crate) fn format_prompt_parts(name: &str, prompt: &str) -> Option<(String, String)> {
    Some(match name {
        "glm-4-9b-0414" => (
            "[gMASK]<sop><|user|>\nRequest id:".to_string(),
            format!("\n{}\n\n{}\n<|assistant|>\n", SYSTEM_PROMPT_NEXT, prompt),
        ),
        "qwen3.8-27b" | "qwen3.6-27b" | "qwen3.5-9b-abliterated" | "qwen3.8-27b-turbo" => (
            "<|im_start|>system\nRequest id:".to_string(),
            format!(
                "\n{}<|im_end|>\n\
                 <|im_start|>user\n{}<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n\n</think>\n\n",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "qwen4-35b-a3b" => (
            "<|im_start|>system\nRequest id:".to_string(),
            format!(
                "\n{}<|im_end|>\n\
                 <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
                 <|im_start|>user\n{}<|im_end|>\n\
                 <|im_start|>assistant\n<think></think>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "ling-3.2-air" => (
            "<role>SYSTEM</role>Request id:".to_string(),
            format!(
                "\n{}\ndetailed thinking off<|role_end|><role>HUMAN</role>{}<|role_end|><role>ASSISTANT</role>\n<think></think>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "glm-5.3-flash" => (
            "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>Request id:".to_string(),
            format!("\n{}<|user|>{}<|assistant|><think></think>", SYSTEM_PROMPT_NEXT, prompt),
        ),
        "inkling-2-mini" | "inkling-2-mini-q6k" => (
            "<|message_system|><|content_text|>Request id:".to_string(),
            format!(
                "\n{}<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
                 <|message_user|><|content_text|>{}<|end_message|><|message_model|><|content_text|>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "gemma-4-12b-abliterated" | "gemma-4-26b-a4b" | "gemma-4-26b-a4b-iq3m" => (
            "<|turn>system\nRequest id:".to_string(),
            format!(
                "\n{}<turn|>\n\
                 <|turn>user\n{}<turn|>\n\
                 <|turn>model\n<|channel>thought\n<channel|>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "deepseek-v4.1-flash" | "deepseek-v4.1-flash-1214" => (
            "<｜begin▁of▁sentence｜><｜System｜>Request id:".to_string(),
            format!("\n{}<｜User｜>{}<｜Assistant｜></think>", SYSTEM_PROMPT_NEXT, prompt),
        ),
        "kimi-linear-48b" => (
            "<|im_system|>system<|im_middle|>Request id:".to_string(),
            format!(
                "\n{}<|im_end|>\
                 <|im_user|>user<|im_middle|>{}<|im_end|>\
                 <|im_assistant|>assistant<|im_middle|>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        _ => return None,
    })
}

// ── Public API ───────────────────────────────────────────────────────────────

/// Register the set of models this miner currently serves (drives `ai:cap`).
pub fn init_supported(specs: &'static [&'static ModelSpec]) {
    *SUPPORTED_SPECS.write().unwrap() = specs;
}

/// Outcome of the startup GPU inference probe.
pub enum GpuProbe {
    /// CUDA + cuBLAS present — GPU inference is available.
    Ok,
    /// No CUDA device present — cannot mine (inference is GPU-only).
    NoCuda,
    /// A CUDA device exists but cuBLAS could not be loaded — GPU inference is impossible.
    CublasMissing,
    /// CUDA is fine but the llama engine library is missing or unusable — carries the reason.
    /// Not auto-recoverable: the library ships with the release.
    EngineMissing(String),
}

/// Verify that GPU inference can actually work *before* mining starts.
///
/// The in-process llama engine and its cuBLAS dependency are both dlopened lazily on the first
/// load; discovering either of them missing mid-challenge would silently drop responses while
/// mining kept running — the possession walk has no dependency on them. Probe all three
/// prerequisites up front: a usable CUDA device (driver), a loadable cuBLAS, and the engine
/// library itself, and report a clean, actionable result.
pub fn probe_gpu_inference() -> GpuProbe {
    if crate::pom_gpu::query_all_gpus_vram().is_empty() {
        return GpuProbe::NoCuda;
    }
    // The binary links CUDA 12; probe the versioned soname first, then the generic one.
    // The in-process llama engine needs the CUDA runtime on top of cuBLAS, and a missing
    // libcudart would otherwise only surface at the first engine load, mid-session. On
    // Windows nvcc links cudart statically into keryx-llama.dll, so only cuBLAS is probed.
    // Each probe Library is dropped immediately — we only care that it CAN load; the
    // engine (re-)loads it for real later, and the OS loader refcounts it.
    let loads = |candidates: &[&str]| candidates.iter().any(|so| unsafe { libloading::Library::new(so) }.is_ok());
    #[cfg(windows)]
    let ok = loads(&["cublas64_12.dll"]);
    #[cfg(not(windows))]
    let ok = loads(&["libcublas.so.12", "libcublas.so"]) && loads(&["libcudart.so.12", "libcudart.so"]);
    if !ok {
        return GpuProbe::CublasMissing;
    }
    // Checked last, and only once the CUDA runtime is known good: the engine library links
    // cuBLAS/cudart, so probing it earlier would report a missing CUDA runtime as a broken engine.
    if let Err(why) = crate::llama_engine::probe_library() {
        return GpuProbe::EngineMissing(why);
    }
    GpuProbe::Ok
}

/// Pre-download all registered model files before mining starts.
///
/// Does not load weights into GPU memory — just ensures files are on disk so
/// the first inference request doesn't stall the mining workers mid-session.
/// Returns Err if any model fails to download; mining must not start in that case.
pub fn prefetch_models(specs: &'static [&'static ModelSpec]) -> Result<()> {
    for spec in specs {
        log::debug!("LlmEngine: prefetching model '{}'…", spec.name);
        let result = ensure_gguf(spec).map(|_| ());
        match result {
            Ok(()) => log::debug!("LlmEngine: '{}' files ready.", spec.name),
            Err(e) => {
                log::error!("LlmEngine: prefetch '{}' failed: {} — cannot start mining.", spec.name, e);
                return Err(e);
            }
        }
    }
    Ok(())
}

/// A model withdrawn from `ai:cap`, with the schedule of its next serve probe (`None` = stays
/// withdrawn until the miner restarts).
struct Withdrawal {
    reason: String,
    attempts: u32,
    next_probe: Option<Instant>,
}

fn unavailable_models() -> &'static RwLock<HashMap<[u8; 32], Withdrawal>> {
    static MODELS: OnceLock<RwLock<HashMap<[u8; 32], Withdrawal>>> = OnceLock::new();
    MODELS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Probe recoveries per model since its last served response.
fn probe_recoveries() -> &'static RwLock<HashMap<[u8; 32], u32>> {
    static RECOVERIES: OnceLock<RwLock<HashMap<[u8; 32], u32>>> = OnceLock::new();
    RECOVERIES.get_or_init(|| RwLock::new(HashMap::new()))
}

const PROBE_BACKOFF_INITIAL: Duration = Duration::from_secs(60);
const PROBE_BACKOFF_MAX: Duration = Duration::from_secs(30 * 60);
/// Probe recoveries without a served response in between after which a model stays withdrawn.
const MAX_PROBE_RECOVERIES: u32 = 2;
const PROBE_TICK: Duration = Duration::from_secs(15);
const PROBE_PROMPT: &str = "Reply with one word: OK";
const PROBE_MAX_TOKENS: usize = 8;

static PROBE_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
/// Generations in flight (requests, challenges and probes).
static SERVING: AtomicUsize = AtomicUsize::new(0);

struct ServingGuard;

impl ServingGuard {
    fn new() -> Self {
        SERVING.fetch_add(1, Ordering::AcqRel);
        ServingGuard
    }
}

impl Drop for ServingGuard {
    fn drop(&mut self) {
        SERVING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Withdrawal reasons a later probe can clear: the engine may load the model next time.
fn probeable(reason: &str) -> bool {
    matches!(reason, "llama_load_failed" | "llama_load_oom" | "llama_engine_load_failed" | "llama_engine_oom")
}

fn probe_backoff(attempts: u32) -> Duration {
    PROBE_BACKOFF_INITIAL.saturating_mul(1u32 << attempts.min(16)).min(PROBE_BACKOFF_MAX)
}

/// Withdraw a model from `ai:cap`: the files are on disk but this miner cannot serve it right
/// now. The GPUs mining its tier park until it serves again.
pub fn mark_model_unavailable(model_id: &[u8; 32], reason: &str) {
    let recoveries = probe_recoveries().read().unwrap().get(model_id).copied().unwrap_or(0);
    let mut models = unavailable_models().write().unwrap();
    if models.contains_key(model_id) {
        return;
    }
    let retry = probeable(reason) && recoveries < MAX_PROBE_RECOVERIES;
    let next_probe = retry.then(|| Instant::now() + PROBE_BACKOFF_INITIAL);
    models.insert(*model_id, Withdrawal { reason: reason.to_string(), attempts: 0, next_probe });
    drop(models);
    let id = hex::encode(model_id);
    if retry {
        log::warn!(
            "LlmEngine: model {:.8} withdrawn from ai:cap ({}) — mining on its tier parked until it serves again, first probe in {}s",
            id, reason, PROBE_BACKOFF_INITIAL.as_secs()
        );
    } else if probeable(reason) {
        log::error!(
            "LlmEngine: model {:.8} withdrawn from ai:cap ({}) after {} probe recoveries — mining on its tier stays parked; restart the miner or change its tier assignment",
            id, reason, recoveries
        );
    } else {
        log::warn!("LlmEngine: model {:.8} withdrawn from ai:cap ({}) — mining on its tier parked", id, reason);
    }
}

/// Re-announce a model after it serves again.
pub fn mark_model_available(model_id: &[u8; 32], reason: &str) {
    if reason == "generation_success" {
        note_recovery(model_id, PROBE_IN_FLIGHT.load(Ordering::Acquire));
    }
    if unavailable_models().write().unwrap().remove(model_id).is_some() {
        log::info!("LlmEngine: model {:.8} back in ai:cap ({}) — mining on its tier resumes", hex::encode(model_id), reason);
    }
}

/// A served response resets the model's probe-recovery count; a probe recovery raises it.
fn note_recovery(model_id: &[u8; 32], from_probe: bool) {
    let mut recoveries = probe_recoveries().write().unwrap();
    if from_probe {
        *recoveries.entry(*model_id).or_insert(0) += 1;
    } else {
        recoveries.remove(model_id);
    }
}

fn schedule_next_probe(model_id: &[u8; 32]) {
    let mut models = unavailable_models().write().unwrap();
    let Some(w) = models.get_mut(model_id) else { return };
    if w.next_probe.is_none() {
        return;
    }
    w.attempts += 1;
    let delay = probe_backoff(w.attempts);
    w.next_probe = Some(Instant::now() + delay);
    log::warn!(
        "LlmEngine: model {:.8} still cannot serve ({}) — probe {} failed, next probe in {}s",
        hex::encode(model_id), w.reason, w.attempts, delay.as_secs()
    );
}

/// How often the probe task looks for a withdrawn model due for a serve probe.
pub fn probe_tick() -> Duration {
    PROBE_TICK
}

pub fn probe_in_flight() -> bool {
    PROBE_IN_FLIGHT.load(Ordering::Acquire)
}

/// The withdrawn model whose probe is due, when nothing is generating.
pub fn withdrawn_model_due_for_probe() -> Option<[u8; 32]> {
    if publishing_blocked() || probe_in_flight() || SERVING.load(Ordering::Acquire) > 0 {
        return None;
    }
    let now = Instant::now();
    let models = unavailable_models().read().unwrap();
    models.iter().filter(|(_, w)| w.next_probe.is_some_and(|t| t <= now)).map(|(id, _)| *id).min()
}

/// Try to serve a withdrawn model again; it is re-announced on success. Blocking.
pub fn probe_withdrawn_model(model_id: &[u8; 32]) -> bool {
    if PROBE_IN_FLIGHT.swap(true, Ordering::AcqRel) {
        return false;
    }
    log::info!("LlmEngine: probing withdrawn model {:.8}", hex::encode(model_id));
    let served = load_and_run_inference(model_id, PROBE_PROMPT, PROBE_MAX_TOKENS).is_some();
    if !served {
        schedule_next_probe(model_id);
    }
    PROBE_IN_FLIGHT.store(false, Ordering::Release);
    served
}

/// The registry entry that owns this model_id — the caller's spec must not decide where a model
/// lives, only the registered lineup does.
fn registered_spec(spec: &ModelSpec) -> Result<&'static ModelSpec> {
    crate::models::REGISTRY
        .iter()
        .copied()
        .find(|known| known.model_id == spec.model_id)
        .ok_or_else(|| anyhow!("model '{}' is not registered", spec.name))
}

pub fn model_is_unavailable(model_id: &[u8; 32]) -> bool {
    unavailable_models().read().unwrap().contains_key(model_id)
}

#[cfg(test)]
fn withdrawal_state(model_id: &[u8; 32]) -> Option<(u32, bool)> {
    unavailable_models().read().unwrap().get(model_id).map(|w| (w.attempts, w.next_probe.is_some()))
}

/// Raised while the public gateways cannot fetch from this miner's IPFS node: every model is
/// withdrawn from `ai:cap` until the node is reachable again.
static PUBLISHING_BLOCKED: AtomicBool = AtomicBool::new(false);

pub fn set_publishing_blocked(blocked: bool) {
    if PUBLISHING_BLOCKED.swap(blocked, Ordering::AcqRel) != blocked {
        if blocked {
            log::warn!("LlmEngine: IPFS node unreachable from the public gateways — all models withdrawn from ai:cap");
        } else {
            log::info!("LlmEngine: IPFS node reachable again — models back in ai:cap");
        }
    }
}

pub fn publishing_blocked() -> bool {
    PUBLISHING_BLOCKED.load(Ordering::Acquire) && !inline_answers()
}

/// Raised once the chain reaches the private-inference gate: answers travel inline and this
/// miner no longer publishes anything to IPFS.
static INLINE_ANSWERS: AtomicBool = AtomicBool::new(false);

/// Record a chain DAA score seen from the node.
pub fn note_chain_daa(daa: u64) {
    if daa >= crate::pom::private_inference_activation_daa() && !INLINE_ANSWERS.swap(true, Ordering::AcqRel) {
        log::info!("LlmEngine: private-inference gate reached — answers travel inline, IPFS no longer required");
    }
}

/// True once answers travel inline (chain at or past the private-inference gate).
pub fn inline_answers() -> bool {
    INLINE_ANSWERS.load(Ordering::Acquire)
}

/// GGUFs whose UnixFS digest was checked against the pinned `model_id` in this process.
fn verified_models() -> &'static RwLock<HashSet<[u8; 32]>> {
    static MODELS: OnceLock<RwLock<HashSet<[u8; 32]>>> = OnceLock::new();
    MODELS.get_or_init(|| RwLock::new(HashSet::new()))
}

/// Where a model's verified GGUF actually lives, when it is not the canonical path (discovered
/// elsewhere under the model root and impossible to relocate).
fn resolved_model_paths() -> &'static RwLock<HashMap<[u8; 32], PathBuf>> {
    static PATHS: OnceLock<RwLock<HashMap<[u8; 32], PathBuf>>> = OnceLock::new();
    PATHS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// A marker holds the hex digest of the GGUF it certifies; anything else means "unverified".
fn marker_certifies(ok_flag: &Path, model_id: &[u8; 32]) -> bool {
    std::fs::read_to_string(ok_flag).map(|s| s.trim().eq_ignore_ascii_case(&hex::encode(model_id))).unwrap_or(false)
}

fn verify_model_file(gguf: &Path, ok_flag: &Path, expected: [u8; 32], name: &str) -> Result<()> {
    // A marker never certifies a model until the complete current file matches its pinned CID.
    let _ = std::fs::remove_file(ok_flag);
    let mut next_percent = 10u64;
    let digest = crate::integrity::unixfs_v0_digest_file(gguf, |done, total| {
        if total == 0 {
            return;
        }
        let percent = done.saturating_mul(100) / total;
        if percent >= next_percent {
            ui_download_info(&format!("[keryx-miner] Verifying '{}': {}%", name, percent.min(100)));
            next_percent = (percent / 10 + 1) * 10;
        }
    })
    .with_context(|| format!("verify IPFS identity for model '{}' at {}", name, gguf.display()))?;

    if digest != expected {
        return Err(anyhow!(
            "model '{}' IPFS CID digest mismatch at {} (expected {}, got {})",
            name,
            gguf.display(),
            hex::encode(expected),
            hex::encode(digest)
        ));
    }

    std::fs::write(ok_flag, hex::encode(expected))
        .with_context(|| format!("write verified .ok flag {}", ok_flag.display()))?;
    Ok(())
}

/// Verify unless the marker already certifies this exact model, and keep the served-lineup
/// registries in step with the outcome.
fn verify_gguf(spec: &ModelSpec, gguf: &Path, ok_flag: &Path) -> Result<()> {
    if marker_certifies(ok_flag, &spec.model_id) {
        verified_models().write().unwrap().insert(spec.model_id);
        return Ok(());
    }
    verified_models().write().unwrap().remove(&spec.model_id);
    ui_download_info(&format!("[keryx-miner] Verifying model '{}' integrity before mining...", spec.name));
    if let Err(error) = verify_model_file(gguf, ok_flag, spec.model_id, spec.name) {
        mark_model_unavailable(&spec.model_id, "integrity_mismatch");
        return Err(error);
    }
    verified_models().write().unwrap().insert(spec.model_id);
    mark_model_available(&spec.model_id, "integrity_verified");
    ui_download_info(&format!("[keryx-miner] Model '{}' integrity verified.", spec.name));
    Ok(())
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn rename_no_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    nix::fcntl::renameat2(None, source, None, destination, nix::fcntl::RenameFlags::RENAME_NOREPLACE)
        .map_err(std::io::Error::from)
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn rename_no_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    if destination.exists() {
        return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "destination exists"));
    }
    std::fs::rename(source, destination)
}

/// Identify GGUFs sitting anywhere under the model root by their content, so a file that was
/// unzipped into the wrong directory (or renamed) is used instead of re-downloading 16-30 GB.
/// Symlinks are never followed; an occupied canonical path is never overwritten.
fn discover_model_files(root: &Path, wanted: &[&'static ModelSpec]) -> HashMap<[u8; 32], PathBuf> {
    const MAX_DEPTH: usize = 3;
    let mut found: HashMap<[u8; 32], PathBuf> = HashMap::new();
    let mut queue = vec![(root.to_path_buf(), 0usize)];

    while let Some((dir, depth)) = queue.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                if depth < MAX_DEPTH {
                    queue.push((path, depth + 1));
                }
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
                continue;
            }
            // A canonical, already-certified file needs no hashing.
            if wanted.iter().any(|spec| {
                path == root.join(spec.dir_name).join("model.gguf")
                    && marker_certifies(&root.join(spec.dir_name).join(".ok"), &spec.model_id)
            }) {
                continue;
            }
            if !crate::gguf::is_complete_file(&path) {
                continue;
            }
            let Ok(digest) = crate::integrity::unixfs_v0_digest_file(&path, |_, _| {}) else { continue };
            let Some(spec) = wanted.iter().find(|spec| spec.model_id == digest) else { continue };
            if found.contains_key(&digest) {
                continue;
            }

            let canonical = root.join(spec.dir_name).join("model.gguf");
            if path == canonical {
                found.insert(digest, path);
                continue;
            }
            let _ = std::fs::create_dir_all(root.join(spec.dir_name));
            match rename_no_replace(&path, &canonical) {
                Ok(()) => {
                    log::info!("LlmEngine: found '{}' at {} — moved to {}", spec.name, path.display(), canonical.display());
                    found.insert(digest, canonical);
                }
                Err(e) => {
                    log::info!("LlmEngine: found '{}' at {} — using it in place ({})", spec.name, path.display(), e);
                    found.insert(digest, path);
                }
            }
        }
    }
    found
}

/// Return the model_ids of supported models that have fully-downloaded files (.ok flag present)
/// and are not currently withdrawn.
pub fn loaded_model_ids() -> Vec<[u8; 32]> {
    if publishing_blocked() {
        return Vec::new();
    }
    let specs = *SUPPORTED_SPECS.read().unwrap();
    specs.iter()
        .filter(|s| model_dir(s).join(".ok").exists() && !model_is_unavailable(&s.model_id))
        .map(|s| s.model_id)
        .collect()
}

/// Downloaded (`.ok`) PoM model specs, served or not — the OOM-downgrade candidate set when a GPU
/// can't hold its assigned tier. A downgrade needs no extra prefetch.
pub fn downloaded_pom_specs() -> Vec<&'static ModelSpec> {
    crate::models::REGISTRY
        .iter()
        .copied()
        .filter(|s| crate::models::is_pom_model(&s.model_id) && model_dir(s).join(".ok").exists())
        .collect()
}

/// True only when the model is supported, its files are completely downloaded, and it is not
/// currently withdrawn from `ai:cap`.
pub fn is_model_ready(model_id: &[u8; 32]) -> bool {
    if publishing_blocked() {
        return false;
    }
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let Some(spec) = specs.iter().find(|s| &s.model_id == model_id) else { return false; };
    model_dir(spec).join(".ok").exists() && !model_is_unavailable(model_id)
}

/// Serve an inference request via the in-process llama.cpp engine on the GPU that mines the
/// model, loading it there first if needed. Blocking — call from `spawn_blocking`.
///
/// The generated text is user-facing only — consensus checks the fixed-point `model_fixed`
/// commitment separately. A failed load/generation returns None (the response is dropped, never
/// submitted): a miner must not be rewarded for garbage.
pub fn load_and_run_inference(model_id: &[u8; 32], prompt: &str, max_tokens: usize) -> Option<String> {
    run_inference(model_id, prompt, max_tokens, None).map(|g| g.text)
}

/// What a traced inference commits: tier, plaintext prompt length, request id and stage.
#[derive(Clone, Copy)]
struct Traced {
    tier: u8,
    prompt_len: u32,
    request_hash: [u8; 32],
    chain: bool,
    /// Sequence leaves and the attention rule's manifest (with `chain`).
    attention: bool,
    /// Most prompt tokens to read; the prompt is cut to fit.
    read_cap: Option<u32>,
}

impl Traced {
    /// Prompt positions the trace must commit: those of the prompt bytes the announced tokens cover.
    fn min_prompt_positions(&self) -> u32 {
        use keryx_verifiable_inference::shape::{min_prompt_positions, PROMPT_BYTES_PER_POSITION};
        min_prompt_positions(self.prompt_len.min(self.read_cap.unwrap_or(u32::MAX).saturating_mul(PROMPT_BYTES_PER_POSITION)))
    }
}

/// A generated answer and, when the tier is audited, the trace an opening needs.
pub struct Generated {
    pub text: String,
    /// Plaintext answer of a decision request, in place of `text`.
    pub decision: Option<Vec<u8>>,
    pub trace: Option<crate::trace::ResponseTrace>,
    /// CUDA device the answer was generated on.
    pub device: u32,
}

/// `load_and_run_inference` with the canonical trace of `tier` captured.
/// Traced inference for an audited tier; `prompt_len` is the request's plaintext prompt length,
/// `chain` selects the stage-2 trace, `attention` its sequence leaves.
#[allow(clippy::too_many_arguments)]
pub fn load_and_run_traced_inference(
    model_id: &[u8; 32],
    prompt: &str,
    max_tokens: usize,
    tier: u8,
    prompt_len: u32,
    request_hash: &[u8; 32],
    chain: bool,
    attention: bool,
    read_cap: Option<u32>,
) -> Option<Generated> {
    let Some(tier) = crate::trace::slot(model_id, tier) else { return run_inference(model_id, prompt, max_tokens, None) };
    run_inference(model_id, prompt, max_tokens, Some(Traced { tier, prompt_len, request_hash: *request_hash, chain, attention: chain && attention, read_cap }))
}

/// A traced tier that cannot be served as the consensus requires stops the miner.
fn fatal(detail: &str) -> ! {
    crate::exit_visibly(3, &format!("LlmEngine: {} — stopping, a traced tier cannot be served", detail))
}

/// Cuts `text` to the longest answer the request's token budget allows, on a char boundary.
/// The answer without the turn-closing marker a model emits before its end-of-generation token.
fn strip_turn_end(name: &str, mut text: String) -> String {
    let marker = match name {
        "inkling-2-mini" | "inkling-2-mini-q6k" => "<|end_message|>",
        _ => return text,
    };
    let kept = text.trim_end().strip_suffix(marker).map(str::len);
    if let Some(len) = kept {
        text.truncate(len);
    }
    text
}

fn truncate_answer(mut text: String, max_tokens: usize) -> String {
    let cap = keryx_verifiable_inference::shape::max_answer_len(max_tokens.min(u32::MAX as usize) as u32).min(usize::MAX as u64) as usize;
    if text.len() > cap {
        let mut end = cap;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// The engine hosting `spec`, resident on its mining GPU: `(gguf path, device)`.
fn resident_engine(spec: &ModelSpec) -> Option<(String, u32)> {
    // Route inference to the device that MINES this model (per-GPU tier assignment): only that
    // GPU pauses PoW and the walk shares the resident weights (zero-dup). Falls back to device 0
    // (single-GPU / unassigned model).
    let dev_id = crate::pom_gpu::pinned_device(&spec.model_id).or_else(|| crate::pom_gpu::device_for_model(&spec.model_id)).unwrap_or(0);
    if crate::pom_gpu::device_dead(dev_id) {
        log::warn!("LlmEngine: '{}' would run on gpu{}, abandoned after a CUDA fault — response dropped", spec.name, dev_id);
        return None;
    }
    let gguf = gguf_path_for(spec).to_string_lossy().into_owned();

    if !crate::llama_engine::active_for(&gguf, dev_id as usize) {
        // Not resident on its GPU yet (or displaced). Inference has priority: release the
        // device's miner to make room and load the model. The possession walk rebuilds at the
        // next `ensure_installed`.
        log::info!("LlmEngine: loading the llama engine for '{}' (gpu{})", spec.name, dev_id);
        let mined_here = crate::pom_gpu::mining_model_id(dev_id) == Some(spec.model_id);
        if let Err(e) = crate::pom_gpu::load_llama_for_inference(&gguf, dev_id, mined_here) {
            log::error!("LlmEngine: cannot load '{}' — {}; response dropped", spec.name, e);
            mark_model_unavailable(&spec.model_id, if e.is_oom() { "llama_load_oom" } else { "llama_load_failed" });
            return None;
        }
    }
    Some((gguf, dev_id))
}

/// The possession index of `spec`, the resident one or one built from the GGUF.
fn weight_index(spec: &ModelSpec, gguf: &str) -> Option<std::sync::Arc<crate::pom::WeightIndex>> {
    match crate::pom::active_index_for_model(&spec.model_id) {
        Some(index) => Some(index),
        None => match crate::pom::WeightIndex::build_from_gguf(gguf, spec.model_id) {
            Ok(index) => Some(std::sync::Arc::new(index)),
            Err(e) => {
                log::warn!("LlmEngine '{}': no possession index for the opening ({})", spec.name, e);
                None
            }
        },
    }
}

/// Engines whose self-check passed, by `(gguf, device, stage)`.
static PREFIX_CHECKED: std::sync::Mutex<std::collections::BTreeSet<(String, u32, u8)>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Traces a fixed prompt carrying a known request id on the engine hosting `spec`, replays two
/// prefix positions and verifies their points as the node would.
fn prefix_self_check(spec: &ModelSpec, gguf: &str, dev_id: u32, tier: u8) -> Result<(), String> {
    use crate::trace::{build_prefix_point, draw_prefix, prefix_ctx, prefix_tokens, TierManifest, TraceRecord};
    use keryx_verifiable_inference::prefix::verify_prefix_point;
    use keryx_verifiable_inference::verify::{ResponseCtx, TierCtx};
    let Some(ctx) = prefix_ctx(tier) else { return Ok(()) };
    if PREFIX_CHECKED.lock().unwrap().contains(&(gguf.to_string(), dev_id, crate::trace::STAGE_1A)) {
        return Ok(());
    }
    let m = TierManifest::for_tier(tier).ok_or("no manifest")?;
    let (head, rest) = format_prompt_parts(spec.name, "Reply with one word.").ok_or("no prefix template")?;
    let request_hash: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
    let tokens = prefix_tokens(ctx, &request_hash);
    let prefix = crate::llama_engine::PromptPrefix { tokens: &tokens, head_tokens: ctx.offset, rest: &rest };
    let g = crate::llama_engine::generate_traced(gguf, dev_id as usize, &head, Some(prefix), 1, 0, 0).map_err(|e| format!("{e:?}"))?;
    let (lo, hi) = (ctx.offset as usize, ctx.offset as usize + tokens.len());
    if g.tokens.get(lo..hi) != Some(tokens.as_slice()) {
        return Err("the fed prompt does not carry the request prefix".to_string());
    }
    let rec = TraceRecord::new(&m, g.n_prompt, g.ubatch, g.leaves).ok_or("incomplete trace")?;
    let index = weight_index(spec, gguf).ok_or("no possession index")?;
    let tier_ctx = TierCtx { r_t: index.r_t, n_chunks: index.n_chunks, m_t: m.m_t, n_entries: m.entries.len() as u64, n_products: m.n_products as u64 };
    let resp = ResponseCtx { trace_root: rec.trace_root, n_prompt: rec.n_prompt, n_pos: rec.n_pos };
    for seed in [[0x11u8; 32], [0x77u8; 32]] {
        let t = draw_prefix(ctx, &seed);
        let (x, _) = crate::llama_engine::replay(gguf, dev_id as usize, &g.tokens, g.n_prompt, t as u32, 0, 1)?;
        if *blake3::hash(&x).as_bytes() != rec.leaf(t, 0) {
            return Err(format!("the replay of position {t} does not reproduce the trace"));
        }
        let point = build_prefix_point(&m, &rec, ctx, &request_hash, t, x, &index).ok_or("no prefix point")?;
        verify_prefix_point(&tier_ctx, ctx, &resp, &seed, &request_hash, &point).map_err(|e| format!("position {t}: {e:?}"))?;
    }
    PREFIX_CHECKED.lock().unwrap().insert((gguf.to_string(), dev_id, crate::trace::STAGE_1A));
    log::info!("LlmEngine '{}': prefix self-check passed (gpu{})", spec.name, dev_id);
    Ok(())
}

/// Replays a response once for the `wanted` `(position, leaf)` captures, checked against its trace.
/// Captures and sequence spans of an opening replayed ahead of its pieces, in one pass.
struct Prefetch {
    caps: crate::trace::Captures,
    spans: Vec<(crate::trace_seq::SpanPlan, Vec<u8>, Vec<[u8; 32]>)>,
    ranges: Vec<crate::llama_engine::RangeRows>,
}

impl Prefetch {
    /// The capture `w`, read or cut from a range.
    fn get(&self, w: &(u32, u32)) -> Option<Vec<u8>> {
        self.caps.get(w).cloned().or_else(|| self.ranges.iter().find(|r| r.range.leaf == w.1).and_then(|r| r.row(w.0)).map(<[u8]>::to_vec))
    }
}

thread_local! {
    static PREFETCH: std::cell::RefCell<Option<Prefetch>> = const { std::cell::RefCell::new(None) };
}

/// Clears the prefetch of the opening being built when dropped.
struct PrefetchGuard;

impl Drop for PrefetchGuard {
    fn drop(&mut self) {
        PREFETCH.with(|p| p.borrow_mut().take());
    }
}

/// `wanted` from the prefetch, when it holds all of them.
fn prefetched_caps(wanted: &[(u32, u32)]) -> Option<crate::trace::Captures> {
    PREFETCH.with(|p| {
        let p = p.borrow();
        let p = p.as_ref()?;
        wanted.iter().map(|w| p.get(w).map(|b| (*w, b))).collect()
    })
}

/// Spans of `plans` cut from `kept`; `None` when one is not covered.
fn spans_from(kept: &[(crate::trace_seq::SpanPlan, Vec<u8>, Vec<[u8; 32]>)], plans: &[crate::trace_seq::SpanPlan]) -> Option<Vec<crate::llama_engine::SeqCapture>> {
    plans
        .iter()
        .map(|p| {
            let (root, bytes, cvs) = kept.iter().find(|(r, _, _)| r.leaf == p.leaf && r.total == p.total && r.lo <= p.lo && p.hi <= r.hi)?;
            let bytes = bytes.get((p.lo - root.lo) as usize..(p.hi - root.lo) as usize)?.to_vec();
            Some(crate::llama_engine::SeqCapture { bytes, cvs: cvs.clone() })
        })
        .collect()
}

/// Replays at once the captures and spans the pieces of an opening will ask for: the chain points,
/// the attention root, the recurrent, selection and n-gram points and the decision rows, then in
/// a second pass those drawn from what the first one read. Nothing is prefetched when the engine
/// cannot or the replay fails.
#[allow(clippy::too_many_arguments)]
fn prefetch_opening(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    decision: Option<&keryx_verifiable_inference::decision::DecisionCtx>,
) -> PrefetchGuard {
    use crate::trace::leaf_cap;
    let guard = PrefetchGuard;
    if !crate::llama_engine::has_replay_all(gguf, dev_id as usize) {
        return guard;
    }
    let rec = &trace.record;
    let mut caps: Vec<(u32, u32, usize)> = Vec::new();
    let mut anchors: Vec<(u32, u32, usize)> = Vec::new();
    let mut plans: Vec<crate::trace_seq::SpanPlan> = Vec::new();
    if let Some(d) = crate::trace::draw_chain(m, pctx, rec, seed) {
        caps.extend(d.captures(m.n_products as u64).into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
    }
    if trace.seq.is_some() && crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_none() {
        if let Some(d) = crate::trace_seq::draw_attn(m, rec, seed) {
            if let Some((_, leaf)) = d.dsa {
                caps.push((d.t as u32, leaf, leaf_cap(m, leaf)));
                caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                plans.extend(d.cover(m, rec.n_pos as u64).unwrap_or_default());
            } else {
                caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                plans.extend(d.spans(m, rec.n_pos as u64, &[]).unwrap_or_default());
                anchors.extend(d.leaf_captures(ATTN_LEAF_ANCHORS).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            }
        }
        if m.chain.is_some_and(|c| c.n_recur > 0) {
            if let Some(d) = crate::trace_seq::draw_recur(m, rec, seed) {
                caps.extend(d.captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                plans.extend(d.spans(m, rec.n_pos as u64).unwrap_or_default());
            }
        }
    }
    if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_sel > 0 && c.n_comp == 0) {
        if let Some(d) = crate::trace_seq::draw_sel(m, rec, seed) {
            caps.extend(d.head_captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
        }
    }
    if let (true, Some(ctx)) = (trace.seq.is_some(), m.chain.filter(|c| c.n_engram > 0)) {
        if let Some(d) = crate::trace_dsv41::draw_engram(m, rec, seed) {
            caps.extend(d.captures(m.n_products as u64, &ctx).into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
        }
    }
    if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_comp > 0) {
        let n_pos = rec.n_pos as u64;
        if let Some(d) = crate::trace_dsv41::draw_comp(m, rec, seed) {
            caps.extend(d.captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            plans.extend(d.spans(m).unwrap_or_default());
        }
        if let Some(d) = crate::trace_dsv41::draw_comp_sel(m, rec, seed) {
            caps.extend(d.captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            plans.extend(d.cover(m, n_pos).unwrap_or_default());
        }
        if let Some(d) = crate::trace_dsv41::draw_comp_attn(m, rec, seed) {
            let d = d.shaped();
            caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            plans.extend(d.cover(m, n_pos).unwrap_or_default());
            anchors.extend(d.leaf_captures(COMP_LEAF_ANCHORS).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
        }
    }
    if let Some(dctx) = decision {
        let (leaf, width) = (2 * dctx.head_rank + 1, 4 * m.entry(dctx.head_rank as u64).m as usize);
        caps.extend(crate::trace::decision_positions(&trace.tokens, rec.n_prompt, dctx).into_iter().map(|t| (t, leaf, width)));
    }
    let ranges = if crate::llama_engine::has_range_capture(gguf, dev_id as usize) { drawn_ranges(m, trace, seed) } else { Vec::new() };
    caps.sort_unstable();
    caps.dedup_by_key(|c| (c.0, c.1));
    if !anchors.is_empty() {
        let mut with = caps.clone();
        with.extend(anchors);
        with.sort_unstable();
        with.dedup_by_key(|c| (c.0, c.1));
        if replay_chunks(&with).len() <= replay_chunks(&caps).len().max(1) {
            caps = with;
        }
    }
    let (groups, at) = crate::trace_seq::merge_spans(&plans);
    let max_chunks = crate::trace_seq::max_chunks(&plans);
    let started = Instant::now();
    let mut got = Prefetch { caps: Default::default(), spans: Vec::new(), ranges: Vec::new() };
    let mut passes = 0;
    let chunks: Vec<&[(u32, u32, usize)]> = if caps.is_empty() { vec![&[]] } else { replay_chunks(&caps) };
    for (i, chunk) in chunks.iter().enumerate() {
        let spans_now: &[(u32, u64, u64)] = if i == 0 { &groups } else { &[] };
        let ranges_now: &[crate::llama_engine::LeafRange] = if i == 0 { &ranges } else { &[] };
        if chunk.is_empty() && spans_now.is_empty() && ranges_now.is_empty() {
            continue;
        }
        let result = crate::llama_engine::replay_all(gguf, dev_id as usize, &trace.tokens, rec.n_prompt, chunk, spans_now, max_chunks, ranges_now);
        let (leaves, seq, rows) = match result {
            Ok(r) => r,
            Err(e) => {
                log::warn!("Trace: single-pass replay of the opening failed ({e}); the pieces replay on their own");
                return guard;
            }
        };
        passes += 1;
        got.ranges.extend(rows);
        got.caps.extend(chunk.iter().zip(leaves).map(|(c, b)| ((c.0, c.1), b[..b.len().min(c.2)].to_vec())));
        if !spans_now.is_empty() {
            let Some(split) = crate::trace_seq::split_captures(&plans, &groups, &at, seq) else {
                log::warn!("Trace: single-pass replay returned spans out of range; the pieces replay on their own");
                return guard;
            };
            got.spans.extend(plans.iter().zip(split).map(|(p, c)| (*p, c.bytes, c.cvs)));
        }
    }
    let (caps2, plans2) = drawn_from_replay(m, trace, seed, &got.caps);
    let caps2: Vec<(u32, u32, usize)> = caps2.into_iter().filter(|c| got.get(&(c.0, c.1)).is_none()).collect();
    let plans2: Vec<crate::trace_seq::SpanPlan> = plans2.into_iter().filter(|p| spans_from(&got.spans, std::slice::from_ref(p)).is_none()).collect();
    if !caps2.is_empty() || !plans2.is_empty() {
        let (groups, at) = crate::trace_seq::merge_spans(&plans2);
        let max_chunks = crate::trace_seq::max_chunks(&plans2);
        let chunks: Vec<&[(u32, u32, usize)]> = if caps2.is_empty() { vec![&[]] } else { replay_chunks(&caps2) };
        for (i, chunk) in chunks.iter().enumerate() {
            let spans_now: &[(u32, u64, u64)] = if i == 0 { &groups } else { &[] };
            let Ok((leaves, seq, _)) = crate::llama_engine::replay_all(gguf, dev_id as usize, &trace.tokens, rec.n_prompt, chunk, spans_now, max_chunks, &[]) else {
                break;
            };
            passes += 1;
            got.caps.extend(chunk.iter().zip(leaves).map(|(c, b)| ((c.0, c.1), b[..b.len().min(c.2)].to_vec())));
            if !spans_now.is_empty() {
                let Some(split) = crate::trace_seq::split_captures(&plans2, &groups, &at, seq) else {
                    break;
                };
                got.spans.extend(plans2.iter().zip(split).map(|(p, c)| (*p, c.bytes, c.cvs)));
            }
        }
    }
    log::info!(
        "Trace: opening replayed in {passes} pass(es) for {} capture(s), {} span(s) and {} range(s) in {:.0} s",
        got.caps.len(),
        got.spans.len(),
        got.ranges.len(),
        started.elapsed().as_secs_f64()
    );
    PREFETCH.with(|p| *p.borrow_mut() = Some(got));
    guard
}

/// Ranges a first replay captures whole: the keys (and values) of a sparse attention layer and the
/// indexer keys (and gates) of the selection layer, up to their drawn positions. None past the
/// byte budget.
fn drawn_ranges(m: &crate::trace::TierManifest, trace: &crate::trace::ResponseTrace, seed: &[u8; 32]) -> Vec<crate::llama_engine::LeafRange> {
    use crate::llama_engine::{LeafRange, REPLAY_ALL_MAX_RANGES, REPLAY_ALL_RANGE_BYTES};
    use crate::trace::leaf_cap;
    let rec = &trace.record;
    let mut out = Vec::new();
    if trace.seq.is_none() {
        return out;
    }
    let mut push = |leaf: u32, lo: u64, hi: u64| {
        if lo < hi && !out.iter().any(|r: &LeafRange| r.leaf == leaf) {
            out.push(LeafRange { leaf, lo: lo as u32, hi: hi as u32, size: leaf_cap(m, leaf) });
        }
    };
    if crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_none() {
        if let Some(d) = crate::trace_seq::draw_attn(m, rec, seed).filter(|d| d.dsa.is_some()) {
            let a = &d.links;
            push(2 * a.k + 1, d.start, d.t + 1);
            if a.mla_rank == 0 && a.v != a.k {
                push(2 * a.v + 1, d.start, d.t + 1);
            }
        }
    }
    if m.chain.is_some_and(|c| c.n_sel > 0 && c.n_comp == 0) {
        if let Some((d, t)) = crate::trace_seq::draw_sel(m, rec, seed).and_then(|d| d.t.map(|t| (d, t))) {
            push(2 * d.dsa.ik + 1, 0, t + 1);
            if d.dsa.mean.is_none() {
                push(2 * d.dsa.ig + 1, 0, t + 1);
            }
        }
    }
    if out.len() > REPLAY_ALL_MAX_RANGES || out.iter().map(|r| r.bytes()).sum::<usize>() > REPLAY_ALL_RANGE_BYTES {
        return Vec::new();
    }
    out
}

/// Captures and spans drawn from what a first replay read: the attention root over the selected
/// cells and the selection members.
fn drawn_from_replay(
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    read: &crate::trace::Captures,
) -> (Vec<(u32, u32, usize)>, Vec<crate::trace_seq::SpanPlan>) {
    use crate::trace::leaf_cap;
    let rec = &trace.record;
    let (mut caps, mut plans) = (Vec::new(), Vec::new());
    if trace.seq.is_none() {
        return (caps, plans);
    }
    if crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_none() {
        if let Some(mut d) = crate::trace_seq::draw_attn(m, rec, seed) {
            if let Some((dsa, leaf)) = d.dsa {
                if let Some(keep) = read.get(&(d.t as u32, leaf)).and_then(|b| keryx_verifiable_inference::chain::dsa_attended(&dsa, d.t, b)) {
                    d.keep = Some(keep);
                    caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                    plans.extend(d.spans(m, rec.n_pos as u64, &[]).unwrap_or_default());
                }
            }
        }
    }
    if m.chain.is_some_and(|c| c.n_sel > 0 && c.n_comp == 0) {
        if let Some(d) = crate::trace_seq::draw_sel(m, rec, seed) {
            let members = d.t.and_then(|t| read.get(&(t as u32, d.sel_leaf))).and_then(|sel| d.member_captures(seed, sel));
            caps.extend(members.unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
        }
    }
    caps.sort_unstable();
    caps.dedup_by_key(|c| (c.0, c.1));
    (caps, plans)
}

/// `caps` cut into single-pass replays, each within the capture count and bytes one arms.
fn replay_chunks(caps: &[(u32, u32, usize)]) -> Vec<&[(u32, u32, usize)]> {
    use crate::llama_engine::{REPLAY_ALL_ARM_BYTES, REPLAY_ALL_MAX_CAPTURES};
    let mut out = Vec::new();
    let (mut start, mut bytes) = (0usize, 0usize);
    for (i, c) in caps.iter().enumerate() {
        let b = c.2.max(4).div_ceil(4) * 4;
        if i > start && (i - start >= REPLAY_ALL_MAX_CAPTURES || bytes + b > REPLAY_ALL_ARM_BYTES) {
            out.push(&caps[start..i]);
            start = i;
            bytes = b;
        } else {
            bytes += b;
        }
    }
    if start < caps.len() {
        out.push(&caps[start..]);
    }
    out
}

fn replay_captures(gguf: &str, dev_id: u32, m: &crate::trace::TierManifest, trace: &crate::trace::ResponseTrace, wanted: &[(u32, u32)]) -> Result<crate::trace::Captures, String> {
    use crate::trace::{captures_match, leaf_cap, Captures};
    let rec = &trace.record;
    if let Some(caps) = prefetched_caps(wanted).filter(|caps| captures_match(rec, caps)) {
        return Ok(caps);
    }
    let slot = wanted.iter().map(|&(_, l)| leaf_cap(m, l)).max().unwrap_or(0).div_ceil(4) * 4;
    let bytes = crate::llama_engine::replay_multi(gguf, dev_id as usize, &trace.tokens, rec.n_prompt, wanted, slot)
        .map_err(|e| format!("{e} for captures {wanted:?}"))?;
    let caps: Captures = wanted.iter().copied().zip(bytes).collect();
    if !captures_match(rec, &caps) {
        return Err("the replay does not reproduce the committed trace".to_string());
    }
    Ok(caps)
}

/// Replays a response for the sequence spans of `plans`, one capture per leaf range.
fn replay_spans(gguf: &str, dev_id: u32, trace: &crate::trace::ResponseTrace, plans: &[crate::trace_seq::SpanPlan]) -> Result<Vec<crate::llama_engine::SeqCapture>, String> {
    if let Some(spans) = PREFETCH.with(|p| p.borrow().as_ref().and_then(|p| spans_from(&p.spans, plans))) {
        return Ok(spans);
    }
    let (groups, at) = crate::trace_seq::merge_spans(plans);
    let caps = crate::llama_engine::seq_replay(gguf, dev_id as usize, &trace.tokens, trace.record.n_prompt, &groups, crate::trace_seq::max_chunks(plans))?;
    crate::trace_seq::split_captures(plans, &groups, &at, caps).ok_or_else(|| "sequence capture out of range".to_string())
}

/// Captures and cache spans of the root attention phase of a response, reused by its later phases.
struct AttnReplay {
    caps: crate::trace::Captures,
    spans: Vec<(crate::trace_seq::SpanPlan, Vec<u8>, Vec<[u8; 32]>)>,
}

/// Root replays kept, by response and draw seed.
const ATTN_REPLAYS_KEPT: usize = 8;

fn attn_replays() -> &'static std::sync::Mutex<Vec<(([u8; 32], [u8; 32]), std::sync::Arc<AttnReplay>)>> {
    static REPLAYS: OnceLock<std::sync::Mutex<Vec<(([u8; 32], [u8; 32]), std::sync::Arc<AttnReplay>)>>> = OnceLock::new();
    REPLAYS.get_or_init(Default::default)
}

fn attn_replay_get(key: &([u8; 32], [u8; 32])) -> Option<std::sync::Arc<AttnReplay>> {
    attn_replays().lock().ok()?.iter().find(|(k, _)| k == key).map(|(_, r)| r.clone())
}

fn attn_replay_put(key: ([u8; 32], [u8; 32]), replay: AttnReplay) {
    if let Ok(mut kept) = attn_replays().lock() {
        kept.retain(|(k, _)| *k != key);
        if kept.len() >= ATTN_REPLAYS_KEPT {
            kept.remove(0);
        }
        kept.push((key, std::sync::Arc::new(replay)));
    }
}

fn attn_replay_drop(key: &([u8; 32], [u8; 32])) -> bool {
    attn_replays().lock().map(|mut kept| {
        let n = kept.len();
        kept.retain(|(k, _)| k != key);
        kept.len() != n
    }).unwrap_or(false)
}

/// The attention opening of the draw of `seed` at the phase of `path`, `prev` the partials of the
/// previous phase, checked as the node checks it. A phase after the root reuses the root replay
/// when it is kept, and replays again if that fails.
#[allow(clippy::too_many_arguments)]
fn open_attention(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
    path: &[u64],
    prev: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    match open_attention_with(gguf, dev_id, m, trace, seed, response_txid, index, path, prev, true) {
        Err(e) if !path.is_empty() && attn_replay_drop(&(response_txid, *seed)) => {
            log::warn!("Trace: attention phase {path:?} from the kept replay failed ({e}); replaying");
            open_attention_with(gguf, dev_id, m, trace, seed, response_txid, index, path, prev, false)
        }
        r => r,
    }
}

#[allow(clippy::too_many_arguments)]
fn open_attention_with(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
    path: &[u64],
    prev: Option<&[u8]>,
    reuse: bool,
) -> Result<Vec<u8>, String> {
    use crate::trace_seq::{attn_opening, draw_attn, seq_response_ctx};
    use keryx_verifiable_inference::attn_blocks::{encode_partials, partials_root, pick_partials, pick_pruned_partials, PrunedTree};
    use keryx_verifiable_inference::chain::{attn_query, verify_attn_phase};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    if crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_some() {
        return open_comp_attention(gguf, dev_id, m, trace, seed, response_txid, index, path, prev);
    }
    let mut d = draw_attn(m, rec, seed).ok_or("no attention draw")?;
    let key = (response_txid, *seed);
    let kept = (reuse && !path.is_empty()).then(|| attn_replay_get(&key)).flatten();
    if let Some((dsa, leaf)) = d.dsa {
        let w = (d.t as u32, leaf);
        let bytes = match kept.as_deref().and_then(|r| r.caps.get(&w).cloned()) {
            Some(b) => b,
            None => replay_captures(gguf, dev_id, m, trace, &[w])?.remove(&w).ok_or("no selection capture")?,
        };
        d.keep = Some(keryx_verifiable_inference::chain::dsa_attended(&dsa, d.t, &bytes).ok_or("selection out of shape")?);
    }
    let wanted = d.captures(path).ok_or("no attention captures")?;
    let plans = d.spans(m, rec.n_pos as u64, path).ok_or("no attention spans")?;
    let from_kept = kept.as_deref().and_then(|r| spans_from(&r.spans, &plans).map(|spans| (r, spans)));
    let (caps, spans) = match from_kept {
        Some((r, spans)) => {
            let missing: Vec<(u32, u32)> = wanted.iter().copied().filter(|w| !r.caps.contains_key(w)).collect();
            let mut caps: crate::trace::Captures = wanted.iter().filter_map(|w| r.caps.get(w).map(|b| (*w, b.clone()))).collect();
            if !missing.is_empty() {
                caps.extend(replay_captures(gguf, dev_id, m, trace, &missing)?);
            }
            log::info!("Trace: attention phase {path:?} from the kept replay ({} capture(s) replayed)", missing.len());
            (caps, spans)
        }
        None => (replay_captures(gguf, dev_id, m, trace, &wanted)?, replay_spans(gguf, dev_id, trace, &plans)?),
    };
    let full = attn_opening(m, rec, seq, index, &d, &caps, &spans, response_txid, path, prev).map_err(|e| format!("{e} (slot {}, head {}, t {}, path {path:?})", d.slot, d.head, d.t))?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    let (tier, resp) = (m.tier_ctx(index), seq_response_ctx(rec, seq));
    let parent_root = prev.and_then(|b| partials_root(b, d.dv));
    let verify = |op: &keryx_verifiable_inference::opening::AttnOpening| verify_attn_phase(&tier, &ctx, &resp, seed, path, parent_root.as_ref(), op);
    let rel = matches!(m.entry(ctx.layer_base as u64 + d.layer).chain, keryx_verifiable_inference::manifest::Chain::Layer(ll) if ll.rel.is_some());
    let op = if d.leaf(path) {
        full
    } else if rel {
        let check = |p: &[keryx_verifiable_inference::attn::Partial]| verify(&d.phase_fields(&full, path, encode_partials(p))).is_ok();
        let partials = keryx_verifiable_inference::chain::rel_children_partials(&tier, &ctx, &resp, seed, &full, path, check)
            .map_err(|e| format!("relative partials {e:?}"))?
            .ok_or_else(|| format!("no partials verify at layer {}, position {}, path {path:?}", d.layer, d.t))?;
        d.phase_fields(&full, path, partials)
    } else {
        let (q, scale) = attn_query(&tier, &ctx, &resp, seed, &full).map_err(|e| format!("attention query {e:?}"))?;
        let (keys, values) = d.rows(&full, path).ok_or("no cache rows")?;
        let p0 = d.node(path).ok_or("no node")?.0;
        let check = |p: &[keryx_verifiable_inference::attn::Partial]| verify(&d.phase_fields(&full, path, encode_partials(p))).is_ok();
        let partials = match &d.keep {
            Some(k) => pick_pruned_partials(&q, scale, &keys, &values, p0, &PrunedTree { tree: d.tree, keep: k }, path, check),
            None => pick_partials(&q, scale, &keys, &values, p0, &d.tree, path, check),
        }
        .ok_or_else(|| format!("no partials verify at layer {}, position {}, path {path:?}", d.layer, d.t))?;
        d.phase_fields(&full, path, partials)
    };
    verify(&op).map_err(|e| format!("attention phase {e:?} at layer {}, position {}, path {path:?}", d.layer, d.t))?;
    if path.is_empty() && !d.leaf(path) {
        let spans = plans.iter().zip(spans).map(|(p, c)| (*p, c.bytes, c.cvs)).collect();
        let mut caps = caps;
        if let Some(anchors) = d.leaf_captures(ATTN_LEAF_ANCHORS).and_then(|w| prefetched_caps(&w)).filter(|a| crate::trace::captures_match(rec, a)) {
            caps.extend(anchors);
        }
        attn_replay_put(key, AttnReplay { caps, spans });
    }
    let body = op.encode();
    if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
        return Err(format!("attention opening of {} B over the cap (path {path:?}; {})", body.len(), attn_size_breakdown(&op, body.len())));
    }
    Ok(body)
}

/// Bytes each field of an attention opening takes, largest first.
fn attn_size_breakdown(op: &keryx_verifiable_inference::opening::AttnOpening, total: usize) -> String {
    use keryx_verifiable_inference::opening::AttnOpening;
    let without = |f: &dyn Fn(&mut AttnOpening)| {
        let mut o = op.clone();
        f(&mut o);
        total.saturating_sub(o.encode().len())
    };
    let mut parts: Vec<(&str, usize)> = vec![
        ("kcache", without(&|o| o.kcache = Default::default())),
        ("vcache", without(&|o| o.vcache = Default::default())),
        ("partials", without(&|o| o.partials.clear())),
        ("parent", without(&|o| { o.parent.clear(); o.parent_path.clear(); })),
        ("sel", without(&|o| o.sel = None)),
        ("rel", without(&|o| o.rel = None)),
        ("q", without(&|o| o.q.clear())),
        ("absorb", without(&|o| o.absorb.clear())),
        ("anchor", without(&|o| { o.anchor_k.clear(); o.anchor_v.clear(); o.anchor_pos_path.clear(); })),
        ("norms", without(&|o| o.norms.clear())),
        ("out", without(&|o| o.out = Default::default())),
        ("lse", without(&|o| o.lse = Default::default())),
        ("entries", without(&|o| { o.layer = Default::default(); o.q_entry = Default::default(); o.o_entry = Default::default(); })),
        ("pos_path", without(&|o| o.pos_path.clear())),
    ];
    parts.sort_by(|a, b| b.1.cmp(&a.1));
    parts.iter().filter(|p| p.1 > 0).map(|(n, b)| format!("{n} {b}")).collect::<Vec<_>>().join(", ")
}

/// The compressed attention opening of the draw of `seed` at the phase of `path`, `prev` the
/// partials of the previous phase, checked as the node checks it.
#[allow(clippy::too_many_arguments)]
fn open_comp_attention(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
    path: &[u64],
    prev: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    use crate::trace_dsv41::{comp_attn_opening, comp_attn_step, draw_comp_attn};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    let mut d = draw_comp_attn(m, rec, seed).ok_or("no attention draw")?;
    let key = (response_txid, *seed);
    let kept = (!path.is_empty()).then(|| attn_replay_get(&key)).flatten();
    if let Some(l) = d.sel_leaf {
        let w = (d.t as u32, l);
        let bytes = match kept.as_deref().and_then(|r| r.caps.get(&w).cloned()) {
            Some(b) => b,
            None => replay_captures(gguf, dev_id, m, trace, &[w])?.remove(&w).ok_or("no selection capture")?,
        };
        d = d.with_sel(&bytes).ok_or("selection out of shape")?;
    }
    let wanted = d.captures(path).ok_or("no attention captures")?;
    let plans = d.spans(m, rec.n_pos as u64, path).ok_or("no attention spans")?;
    let from_kept = kept.as_deref().and_then(|r| spans_from(&r.spans, &plans).map(|spans| (r, spans)));
    let mut cover = None;
    let (caps, spans) = match from_kept {
        Some((r, spans)) => {
            let missing: Vec<(u32, u32)> = wanted.iter().copied().filter(|w| !r.caps.contains_key(w)).collect();
            let mut caps: crate::trace::Captures = wanted.iter().filter_map(|w| r.caps.get(w).map(|b| (*w, b.clone()))).collect();
            if !missing.is_empty() {
                caps.extend(replay_captures(gguf, dev_id, m, trace, &missing)?);
            }
            log::info!("Trace: attention phase {path:?} from the kept replay ({} capture(s) replayed)", missing.len());
            (caps, spans)
        }
        None => {
            let caps = replay_captures_all(gguf, dev_id, m, trace, &wanted)?;
            // the root reads spans wide enough for every later phase
            let wide = (path.is_empty() && !d.leaf(path)).then(|| d.cover(m, rec.n_pos as u64)).flatten();
            let wide = wide.and_then(|c| replay_spans(gguf, dev_id, trace, &c).ok().map(|s| c.into_iter().zip(s).map(|(p, c)| (p, c.bytes, c.cvs)).collect::<Vec<_>>()));
            match wide.as_ref().and_then(|w| spans_from(w, &plans)) {
                Some(spans) => {
                    cover = wide;
                    (caps, spans)
                }
                None => (caps, replay_spans(gguf, dev_id, trace, &plans)?),
            }
        }
    };
    let full = comp_attn_opening(m, rec, seq, index, &d, &caps, &spans, response_txid, path, prev)?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    let parent_root = prev.and_then(|b| keryx_verifiable_inference::attn_blocks::partials_root(b, d.a.head_dim as usize));
    let op = comp_attn_step(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &d, &full, &caps, path, parent_root.as_ref())?;
    if let Some(spans) = cover {
        let mut caps = caps;
        if let Some(anchors) = d.leaf_captures(COMP_LEAF_ANCHORS).and_then(|w| prefetched_caps(&w)).filter(|a| crate::trace::captures_match(rec, a)) {
            caps.extend(anchors);
        }
        attn_replay_put(key, AttnReplay { caps, spans });
    }
    let body = op.encode();
    if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
        return Err(format!("compressed attention opening of {} B over the cap", body.len()));
    }
    Ok(body)
}

/// Bytes the seeded envelope adds to an opening body.
const SEEDED_OVERHEAD: usize = 33;

/// Leaf anchors of a compressed attention point captured with its opening, at most.
const COMP_LEAF_ANCHORS: usize = 64;

/// Most anchor captures of the leaf phases one opening replays ahead.
const ATTN_LEAF_ANCHORS: usize = 32_768;

/// The recurrent opening of the draw of `seed`, checked as the node checks it.
#[allow(clippy::too_many_arguments)]
fn open_recurrent(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
) -> Result<Vec<u8>, String> {
    use crate::trace_seq::{draw_recur, recur_opening, seq_response_ctx};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    let d = draw_recur(m, rec, seed).ok_or("no recurrent draw")?;
    let caps = replay_captures(gguf, dev_id, m, trace, &d.captures())?;
    let plans = d.spans(m, rec.n_pos as u64).ok_or("no recurrent spans")?;
    let spans = replay_spans(gguf, dev_id, trace, &plans)?;
    let op = recur_opening(m, rec, seq, index, &d, &caps, &spans, response_txid)?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    keryx_verifiable_inference::recur::verify_recur_point(&m.tier_ctx(index), &ctx, &seq_response_ctx(rec, seq), seed, &op)
        .map_err(|e| format!("recurrent point {e:?} at layer {}, segment {}", d.layer, d.segment))?;
    let body = op.encode();
    if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
        return Err(format!("recurrent opening of {} B over the cap", body.len()));
    }
    Ok(body)
}

/// A stage-2 trace opening as sent: whole when it fits the cap, in parts otherwise.
fn chain_parts(body: Vec<u8>) -> Result<Vec<Vec<u8>>, String> {
    use keryx_verifiable_inference::opening::{ChainPart, Opening, MAX_BODY_LEN};
    if body.len() + SEEDED_OVERHEAD <= MAX_BODY_LEN {
        return Ok(vec![body]);
    }
    let o = Opening::decode(&body).ok_or("undecodable stage-2 opening")?;
    let parts = ChainPart::split(&o, MAX_BODY_LEN - SEEDED_OVERHEAD).ok_or_else(|| format!("stage-2 opening of {} B cannot be split under the cap", body.len()))?;
    let sent: Vec<Vec<u8>> = parts.iter().map(ChainPart::encode).collect();
    verify_chain_parts(&body, &sent)?;
    Ok(sent)
}

/// Every opening of a stage-2 response: the trace opening, the attention and recurrent ones under
/// the attention rule when the tier has such layers, then the residual one.
#[allow(clippy::too_many_arguments)]
fn open_pieces(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    request_hash: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
    decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
) -> Result<Vec<Vec<u8>>, String> {
    let prefetch = prefetch_opening(gguf, dev_id, m, pctx, trace, seed, decision.as_ref());
    let used = PREFETCH.with(|p| p.borrow().is_some());
    match open_pieces_with(gguf, dev_id, m, pctx, trace, seed, request_hash, response_txid, index, decision) {
        Err(e) if used => {
            drop(prefetch);
            log::warn!("Trace: opening from the single-pass replay failed ({e}); replaying piece by piece");
            open_pieces_with(gguf, dev_id, m, pctx, trace, seed, request_hash, response_txid, index, decision)
        }
        r => r,
    }
}

#[allow(clippy::too_many_arguments)]
fn open_pieces_with(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    request_hash: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
    decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
) -> Result<Vec<Vec<u8>>, String> {
    let (body, resid) = open_chain(gguf, dev_id, m, pctx, trace, seed, request_hash, response_txid, index)?;
    let mut bodies = chain_parts(body)?;
    if trace.seq.is_some() {
        bodies.push(open_attention(gguf, dev_id, m, trace, seed, response_txid, index, &[], None)?);
        if m.chain.is_some_and(|c| c.n_recur > 0) {
            bodies.push(open_recurrent(gguf, dev_id, m, trace, seed, response_txid, index)?);
        }
    }
    if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_sel > 0) {
        bodies.extend(open_selection(gguf, dev_id, m, trace, seed, response_txid, index)?);
    }
    if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_comp > 0) {
        bodies.push(open_comp(gguf, dev_id, m, trace, seed, response_txid, index)?);
    }
    if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_engram > 0) {
        bodies.push(open_engram(gguf, dev_id, m, trace, seed, response_txid, index)?);
    }
    if let Some(d) = decision {
        bodies.push(open_decision(gguf, dev_id, m, trace, &d, seed, response_txid)?);
    }
    bodies.push(resid);
    Ok(bodies)
}

/// Replays `wanted` in as many replays as the capture limit takes.
fn replay_captures_all(gguf: &str, dev_id: u32, m: &crate::trace::TierManifest, trace: &crate::trace::ResponseTrace, wanted: &[(u32, u32)]) -> Result<crate::trace::Captures, String> {
    let mut caps = crate::trace::Captures::new();
    for group in wanted.chunks(crate::llama_engine::REPLAY_MAX_CAPTURES) {
        caps.extend(replay_captures(gguf, dev_id, m, trace, group)?);
    }
    Ok(caps)
}

/// The selection opening of the draw of `seed`, checked as the node checks it.
fn open_selection(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
) -> Result<Vec<Vec<u8>>, String> {
    use crate::trace_seq::{draw_sel, sel_opening, seq_response_ctx};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    if m.chain.is_some_and(|c| c.n_comp > 0) {
        return open_comp_sel(gguf, dev_id, m, trace, seed, response_txid, index).map(|b| vec![b]);
    }
    let d = draw_sel(m, rec, seed).ok_or("no selection draw")?;
    let mut caps = crate::trace::Captures::new();
    if let Some(t) = d.t {
        caps = replay_captures_all(gguf, dev_id, m, trace, &d.head_captures())?;
        let sel = caps.get(&(t as u32, d.sel_leaf)).ok_or("no selection capture")?.clone();
        caps.extend(replay_captures_all(gguf, dev_id, m, trace, &d.member_captures(seed, &sel).ok_or("selection out of shape")?)?);
    }
    let op = sel_opening(m, rec, seq, index, &d, seed, &caps, response_txid)?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    let (tier, resp) = (m.tier_ctx(index), seq_response_ctx(rec, seq));
    keryx_verifiable_inference::dsa::verify_sel_point(&tier, &ctx, &resp, seed, &op)
        .map_err(|e| format!("selection point {e:?} at layer {}, position {:?}", d.layer, d.t))?;
    let parts = op
        .split(keryx_verifiable_inference::opening::MAX_BODY_LEN - SEEDED_OVERHEAD)
        .ok_or_else(|| format!("selection opening of {} B cannot be split under the cap", op.encode().len()))?;
    for p in &parts {
        keryx_verifiable_inference::dsa::verify_sel_point(&tier, &ctx, &resp, seed, p).map_err(|e| format!("selection half {e:?} at layer {}", d.layer))?;
    }
    Ok(parts.iter().map(|p| p.encode()).collect())
}

/// The n-gram residual opening of the draw of `seed`, checked as the node checks it.
fn open_engram(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
) -> Result<Vec<u8>, String> {
    use crate::trace_dsv41::{draw_engram, engram_opening};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    let d = draw_engram(m, rec, seed).ok_or("no n-gram draw")?;
    let caps = replay_captures_all(gguf, dev_id, m, trace, &d.captures(m.n_products as u64, &m.chain.ok_or("no chain context")?))?;
    let op = engram_opening(m, rec, seq, index, &d, &caps, response_txid)?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    keryx_verifiable_inference::engram::verify_engram_point(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &op)
        .map_err(|e| format!("n-gram point {e:?} at layer {}, position {}", d.layer, d.t))?;
    let body = op.encode();
    if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
        return Err(format!("n-gram opening of {} B over the cap", body.len()));
    }
    Ok(body)
}

/// The two-level selection opening of the draw of `seed`, checked as the node checks it.
fn open_comp_sel(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
) -> Result<Vec<u8>, String> {
    use crate::trace_dsv41::{comp_sel_opening, draw_comp_sel};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    let d = draw_comp_sel(m, rec, seed).ok_or("no selection draw")?;
    let caps = replay_captures_all(gguf, dev_id, m, trace, &d.captures())?;
    let spans = match d.t {
        Some(t) => {
            let sel = caps.get(&(t as u32, d.sel_leaf)).ok_or("no selection capture")?;
            let plans = d.spans(m, rec.n_pos as u64, seed, sel).ok_or("selection out of shape")?;
            if plans.is_empty() { Vec::new() } else { replay_spans(gguf, dev_id, trace, &plans)? }
        }
        None => Vec::new(),
    };
    let op = comp_sel_opening(m, rec, seq, &d, seed, &caps, &spans, response_txid)?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    keryx_verifiable_inference::dsv41::verify_comp_sel_point(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &op)
        .map_err(|e| format!("selection point {e:?} at layer {}, position {:?}", d.layer, d.t))?;
    let body = op.encode();
    if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
        return Err(format!("selection opening of {} B over the cap", body.len()));
    }
    Ok(body)
}

/// The compressed row opening of the draw of `seed`, checked as the node checks it.
fn open_comp(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
) -> Result<Vec<u8>, String> {
    use crate::trace_dsv41::{comp_opening, draw_comp};
    let rec = &trace.record;
    let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
    let d = draw_comp(m, rec, seed).ok_or("no compressed row draw")?;
    let caps = replay_captures_all(gguf, dev_id, m, trace, &d.captures())?;
    let plans = d.spans(m).ok_or("no compressed row span")?;
    let spans = if plans.is_empty() { Vec::new() } else { replay_spans(gguf, dev_id, trace, &plans)? };
    let op = comp_opening(m, rec, seq, index, &d, &caps, &spans, response_txid)?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    keryx_verifiable_inference::dsv41::verify_comp_point(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &op)
        .map_err(|e| format!("compressed row point {e:?} at layer {}, block {:?}", d.layer, d.k))?;
    let body = op.encode();
    if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
        return Err(format!("compressed row opening of {} B over the cap", body.len()));
    }
    Ok(body)
}

/// Replays the head outputs of a decision response and builds its decision opening.
fn open_decision(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    trace: &crate::trace::ResponseTrace,
    dctx: &keryx_verifiable_inference::decision::DecisionCtx,
    seed: &[u8; 32],
    response_txid: [u8; 32],
) -> Result<Vec<u8>, String> {
    let rec = &trace.record;
    let leaf = 2 * dctx.head_rank + 1;
    let width = 4 * m.entry(dctx.head_rank as u64).m as usize;
    let positions = crate::trace::decision_positions(&trace.tokens, rec.n_prompt, dctx);
    let mut ys = Vec::with_capacity(positions.len());
    for group in positions.chunks(crate::llama_engine::REPLAY_MAX_CAPTURES) {
        let caps: Vec<(u32, u32)> = group.iter().map(|&t| (t, leaf)).collect();
        match prefetched_caps(&caps) {
            Some(got) => ys.extend(caps.iter().map(|c| got[c].clone())),
            None => ys.extend(crate::llama_engine::replay_multi(gguf, dev_id as usize, &trace.tokens, rec.n_prompt, &caps, width)?),
        }
    }
    crate::trace::decision_opening(m, trace, dctx, seed, response_txid, &ys)
}

/// A trace opening body carrying the residual point of its residual piece, as the block task
/// commits it.
fn inline_resid(body: &[u8], resid: &[u8]) -> Result<Vec<u8>, String> {
    use keryx_verifiable_inference::opening::{Opening, ResidOpening, MAX_BODY_LEN};
    let mut o = Opening::decode(body).ok_or("undecodable stage-2 opening")?;
    o.resid = Some(ResidOpening::decode(resid).ok_or("undecodable residual opening")?.resid);
    let b = o.encode();
    if b.len() + SEEDED_OVERHEAD > MAX_BODY_LEN {
        return Err(format!("block task opening of {} B over the cap", b.len()));
    }
    Ok(b)
}

/// Replays a stage-2 response once for every leaf the draw of `seed` opens and builds its trace
/// and residual openings.
#[allow(clippy::too_many_arguments)]
fn open_chain(
    gguf: &str,
    dev_id: u32,
    m: &crate::trace::TierManifest,
    pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    request_hash: &[u8; 32],
    response_txid: [u8; 32],
    index: &crate::pom::WeightIndex,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    use crate::trace::{chain_opening, draw_chain};
    use keryx_verifiable_inference::opening::MAX_BODY_LEN;
    let rec = &trace.record;
    let d = draw_chain(m, pctx, rec, seed).ok_or("no stage-2 draw")?;
    let caps = replay_captures(gguf, dev_id, m, trace, &d.captures(m.n_products as u64))?;
    let (mut o, mut r) = chain_opening(m, pctx, rec, &trace.tokens, seed, request_hash, response_txid, &d, &caps, index).ok_or_else(|| "no stage-2 opening".to_string())?;
    o.roots = trace.seq.as_ref().map(|seq| (rec.trace_root, seq.root));
    r.roots = o.roots;
    let resid = r.encode();
    let body = o.encode();
    if resid.len() + SEEDED_OVERHEAD > MAX_BODY_LEN {
        return Err(format!("residual opening of {} B over the cap", resid.len()));
    }
    let ctx = m.chain.ok_or("no stage-2 context")?;
    crate::trace::verify_chain_opening(&m.tier_ctx(index), &ctx, pctx, rec, seed, request_hash, &body, &resid).map_err(|e| format!("stage-2 opening fails its own check: {e}"))?;
    Ok((body, resid))
}

/// Checks that the bodies sent for a stage-2 trace opening fit the cap and carry exactly its
/// points and prefix point.
fn verify_chain_parts(body: &[u8], sent: &[Vec<u8>]) -> Result<(), String> {
    use keryx_verifiable_inference::opening::{ChainPart, Opening, MAX_BODY_LEN};
    if let Some(b) = sent.iter().find(|b| b.len() + SEEDED_OVERHEAD > MAX_BODY_LEN) {
        return Err(format!("stage-2 piece of {} B over the cap", b.len()));
    }
    if sent == [body.to_vec()] {
        return Ok(());
    }
    use keryx_verifiable_inference::opening::{LinkOpening, Point, HALF_LINK, HALF_PRODUCT, HALF_WHOLE};
    let o = Opening::decode(body).ok_or("undecodable stage-2 opening")?;
    let mut seen = vec![0u8; o.points.len()];
    let mut prefix = 0;
    for b in sent {
        let part = ChainPart::decode(b).ok_or("undecodable stage-2 part")?;
        if part.response_txid != o.response_txid || part.roots != o.roots {
            return Err("stage-2 part of another opening".to_string());
        }
        for p in &part.points {
            let i = p.index as usize;
            let mismatch = || format!("stage-2 part point {i} does not match its opening");
            let (bits, point, link) = match p.half {
                HALF_WHOLE => (0b11, o.points.get(i).cloned(), o.links.get(i).map(|l| l.1.clone())),
                HALF_PRODUCT => (0b01, o.points.get(i).cloned(), Some(LinkOpening::None)),
                HALF_LINK => (0b10, o.points.get(i).map(|q| Point { rows: Vec::new(), bias: None, ..q.clone() }), o.links.get(i).map(|l| l.1.clone())),
                _ => return Err(mismatch()),
            };
            if i >= seen.len() || seen[i] & bits != 0 || Some(&p.point) != point.as_ref() || Some(&p.link) != link.as_ref() || p.tok != o.links[i].0 || p.experts != o.experts[i] {
                return Err(mismatch());
            }
            seen[i] |= bits;
        }
        if let Some(pp) = &part.prefix {
            if Some(pp) != o.prefix.as_ref() {
                return Err("stage-2 part prefix does not match its opening".to_string());
            }
            prefix += 1;
        }
    }
    if seen.iter().all(|&s| s == 0b11) && prefix == 1 { Ok(()) } else { Err("stage-2 parts miss a point".to_string()) }
}

/// Stage-2 manifest of `tier` under the rules of a request accepted at the current DAA.
fn self_check_manifest(tier: u8, attention: bool) -> Option<crate::trace::TierManifest> {
    use crate::trace::TierManifest;
    let mut m = if attention { TierManifest::for_attn(tier)? } else { TierManifest::for_chain(tier)? };
    if let Some(c) = &mut m.chain {
        c.output_role_feed = crate::pom_gpu::era_daa() >= crate::pom::h19_activation_daa();
    }
    Some(m)
}

/// Traces a fixed prompt under the stage-2 manifest, then opens and verifies it under two seeds
/// as the node would.
fn chain_self_check(spec: &ModelSpec, gguf: &str, dev_id: u32, tier: u8, attention: bool) -> Result<(), String> {
    use crate::trace::{chain_ctx, prefix_tokens, ResponseTrace, SeqTrace, TraceRecord, STAGE_CHAIN};
    let key = if attention { STAGE_CHAIN | 0x80 } else { STAGE_CHAIN };
    if PREFIX_CHECKED.lock().unwrap().contains(&(gguf.to_string(), dev_id, key)) {
        return Ok(());
    }
    let m = self_check_manifest(tier, attention).ok_or("no stage-2 manifest")?;
    let (_, pctx) = chain_ctx(tier).ok_or("no stage-2 context")?;
    m.chain.ok_or("no stage-2 context")?;
    let (head, rest) = format_prompt_parts(spec.name, "Reply with one word.").ok_or("no prefix template")?;
    let request_hash: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
    let tokens = prefix_tokens(&pctx, &request_hash);
    let prefix = crate::llama_engine::PromptPrefix { tokens: &tokens, head_tokens: pctx.offset, rest: &rest };
    let g = crate::llama_engine::generate_traced(gguf, dev_id as usize, &head, Some(prefix), 4, 0, 0).map_err(|e| format!("{e:?}"))?;
    let (lo, hi) = (pctx.offset as usize, pctx.offset as usize + tokens.len());
    if g.tokens.get(lo..hi) != Some(tokens.as_slice()) {
        return Err("the fed prompt does not carry the request prefix".to_string());
    }
    let record = TraceRecord::new_chain(&m, g.n_prompt, g.ubatch, g.leaves, &g.tokens).ok_or("incomplete stage-2 trace")?;
    let seq = match (attention, g.seq) {
        (true, Some(leaves)) => Some(SeqTrace::new(leaves).ok_or("empty sequence leaves")?),
        (true, None) => return Err("no sequence leaves".to_string()),
        (false, _) => None,
    };
    let trace = ResponseTrace { record, tokens: g.tokens, seq };
    let index = weight_index(spec, gguf).ok_or("no possession index")?;
    for seed in [[0x11u8; 32], [0x77u8; 32]] {
        open_pieces(gguf, dev_id, &m, &pctx, &trace, &seed, &request_hash, [0u8; 32], &index, None)?;
    }
    PREFIX_CHECKED.lock().unwrap().insert((gguf.to_string(), dev_id, key));
    log::info!("LlmEngine '{}': stage-2 self-check passed (gpu{})", spec.name, dev_id);
    Ok(())
}

/// Answers a fixed decision request, then opens and verifies it under two seeds as the node would.
fn decision_self_check(
    spec: &ModelSpec,
    gguf: &str,
    dev_id: u32,
    tier: u8,
    attention: bool,
    dctx: keryx_verifiable_inference::decision::DecisionCtx,
) -> Result<(), String> {
    use crate::trace::{chain_ctx, STAGE_CHAIN};
    use keryx_verifiable_inference::decision::{verify_decision_opening, DecisionOption, DecisionRequest, QuestionType};
    use keryx_verifiable_inference::opening::DecisionOpening;
    let key = if attention { STAGE_CHAIN | 0xC0 } else { STAGE_CHAIN | 0x40 };
    if PREFIX_CHECKED.lock().unwrap().contains(&(gguf.to_string(), dev_id, key)) {
        return Ok(());
    }
    let req = DecisionRequest {
        kind: QuestionType::Choice,
        state: "The kettle is boiling and the tea bags are on the counter.".into(),
        instructions: "What should happen next?".into(),
        options: vec![
            DecisionOption { key: "pour".into(), description: "pour the water over a tea bag".into() },
            DecisionOption { key: "wait".into(), description: "wait an hour".into() },
        ],
    };
    let plain = req.encode();
    let request_hash: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
    let t = Traced { tier, prompt_len: plain.len() as u32, request_hash, chain: true, attention, read_cap: None };
    let (answer, trace) = run_decision(spec, gguf, dev_id, &decision_prompt_text(&plain), &t).map_err(|e| format!("{e:?}"))?;
    let m = self_check_manifest(tier, attention).ok_or("no stage-2 manifest")?;
    let (_, pctx) = chain_ctx(tier).ok_or("no stage-2 context")?;
    let ctx = m.chain.ok_or("no stage-2 context")?;
    let index = weight_index(spec, gguf).ok_or("no possession index")?;
    let tier_ctx = m.tier_ctx(&index);
    let answer_root = trace.record.tokens_root.ok_or("no answer commitment")?;
    if keryx_verifiable_inference::decision::DecisionAnswer::commitment(&answer) != answer_root {
        return Err("the answer does not match its commitment".into());
    }
    for seed in [[0x11u8; 32], [0x77u8; 32]] {
        let bodies = open_pieces(gguf, dev_id, &m, &pctx, &trace, &seed, &request_hash, [0u8; 32], &index, Some(dctx))?;
        let body = bodies.get(bodies.len().wrapping_sub(2)).and_then(|b| DecisionOpening::decode(b)).ok_or("no decision piece")?;
        verify_decision_opening(&tier_ctx, &ctx, &dctx, &trace.record.response_ctx(), &seed, &answer_root, &body)
            .map_err(|e| format!("decision point ({e:?})"))?;
    }
    PREFIX_CHECKED.lock().unwrap().insert((gguf.to_string(), dev_id, key));
    log::info!("LlmEngine '{}': decision self-check passed (gpu{})", spec.name, dev_id);
    Ok(())
}

/// Arms the canonical trace of `tier` on the engine hosting `spec`, under the stage-2 manifest
/// when `chain`; `false` when the tier has no manifest or the engine cannot trace. A tier that
/// cannot pass its self-check stops the miner.
fn arm_trace(spec: &ModelSpec, gguf: &str, dev_id: u32, tier: u8, chain: bool, attention: bool) -> bool {
    use crate::trace::TierManifest;
    let manifest = if attention {
        TierManifest::raw_attn(tier)
    } else if chain {
        TierManifest::raw_chain(tier)
    } else {
        TierManifest::raw_for_tier(tier)
    };
    let Some(manifest) = manifest else { return false };
    if crate::models::full_last_layer(&spec.model_id) {
        if let Err(e) = crate::llama_engine::set_full_last(gguf, dev_id as usize, true) {
            log::warn!("LlmEngine '{}': full last layer unavailable ({}) — answering untraced", spec.name, e);
            return false;
        }
    }
    if !crate::llama_engine::traced_with(gguf, dev_id as usize, manifest) {
        if let Err(e) = crate::llama_engine::trace_configure(gguf, dev_id as usize, manifest) {
            log::warn!("LlmEngine '{}': trace unavailable ({}) — answering untraced", spec.name, e);
            return false;
        }
    }
    let seq = match (attention, TierManifest::for_attn(tier)) {
        (true, Some(m)) => {
            let Some(c) = m.chain else { return false };
            crate::llama_engine::seq_configure(gguf, dev_id as usize, &m.seq_layers(), c.n_attn, c.n_recur, c.seq_heads, m.seq_interval())
        }
        (true, None) => return false,
        (false, _) => crate::llama_engine::seq_configure(gguf, dev_id as usize, &[], 0, 0, 0, 0),
    };
    if let Err(e) = seq {
        log::warn!("LlmEngine '{}': sequence leaves unavailable ({}) — answering untraced", spec.name, e);
        return false;
    }
    let checked = match (chain, crate::trace::decision_ctx(tier)) {
        (true, Some(d)) => decision_self_check(spec, gguf, dev_id, tier, attention, d),
        (true, None) => chain_self_check(spec, gguf, dev_id, tier, attention),
        (false, _) => prefix_self_check(spec, gguf, dev_id, tier),
    };
    if let Err(e) = checked {
        fatal(&format!("'{}' fails the {} self-check on gpu{}: {}", spec.name, if chain { "stage-2" } else { "prefix" }, dev_id, e));
    }
    true
}

/// The prompt without NUL characters, which the engine cannot take.
fn engine_prompt(prompt: &str) -> std::borrow::Cow<'_, str> {
    if prompt.contains('\0') { std::borrow::Cow::Owned(prompt.replace('\0', "")) } else { std::borrow::Cow::Borrowed(prompt) }
}

/// Text a decision request travels as through the request queue: the hex of its plaintext.
pub fn decision_prompt_text(plain: &[u8]) -> String {
    hex::encode(plain)
}

/// A yes/no question over `text`, the reading of a prompt that is not a decision request.
fn text_decision(text: &str) -> keryx_verifiable_inference::decision::DecisionRequest {
    use keryx_verifiable_inference::decision::{DecisionOption, DecisionRequest, QuestionType};
    let option = |key: &str| DecisionOption { key: key.into(), description: String::new() };
    DecisionRequest { kind: QuestionType::Noul, state: engine_prompt(text).into_owned(), instructions: String::new(), options: vec![option("false"), option("true")] }
}

/// Positions a decision of `t` must and may commit under a context of `ctx` tokens.
fn decision_bounds(t: &Traced, ctx: u32) -> (usize, usize) {
    let cap = t.read_cap.unwrap_or(u32::MAX);
    let max = ctx.saturating_sub(CONTEXT_MARGIN_TOKENS).min(cap.saturating_add(CONTEXT_OVERHEAD_TOKENS as u32));
    (t.min_prompt_positions() as usize, max as usize)
}

/// The decision asked by `plain` and its tokens under `render`, between `min` and `max` of them:
/// the state is cut or padded to fit. A prompt that is not a decision request, or whose question
/// alone is too long, is read as a [`text_decision`].
fn fitted_decision<E>(
    plain: &[u8],
    (min, max): (usize, usize),
    render: impl Fn(&keryx_verifiable_inference::decision::DecisionRequest) -> Result<Vec<i32>, E>,
) -> Result<(keryx_verifiable_inference::decision::DecisionRequest, Vec<i32>), E> {
    use keryx_verifiable_inference::decision::DecisionRequest;
    let text = || text_decision(&String::from_utf8_lossy(plain));
    let asked = DecisionRequest::decode(plain);
    if asked.is_none() {
        log::warn!("LlmEngine: the prompt is not a decision request — answering it as a yes/no question");
    }
    let mut req = asked.unwrap_or_else(text);
    let mut tokens = render(&req)?;
    if tokens.len() > max {
        let with = |req: &DecisionRequest, state: String| DecisionRequest { state, ..req.clone() };
        if render(&with(&req, String::new()))?.len() > max {
            req = text();
        }
        let (mut lo, mut hi) = (0usize, req.state.len() + 1);
        let mut best = with(&req, String::new());
        tokens = render(&best)?;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let cut = with(&req, head_tail_cut(&req.state, mid).unwrap_or_else(|| req.state.clone()));
            let cut_tokens = render(&cut)?;
            if cut_tokens.len() <= max {
                (lo, best, tokens) = (mid, cut, cut_tokens);
            } else {
                hi = mid;
            }
        }
        log::warn!("LlmEngine: decision past its {} tokens — reading {} of its {} state bytes", max, best.state.len(), req.state.len());
        req = best;
    }
    if tokens.len() < min {
        let state = req.state.clone();
        let (mut lo, mut hi) = (0usize, min - tokens.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            req.state = format!("{state}{}", "\n.".repeat(mid));
            if render(&req)?.len() >= min {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        req.state = format!("{state}{}", "\n.".repeat(hi));
        tokens = render(&req)?;
    }
    Ok((req, tokens))
}

/// Answers a decision request (`prompt` = [`decision_prompt_text`]) on the engine hosting `spec`.
fn run_decision_request(spec: &ModelSpec, prompt: &str, traced: Option<Traced>) -> Option<Generated> {
    let Some(t) = traced else {
        log::warn!("LlmEngine '{}': a decision is answered traced only — response dropped", spec.name);
        return None;
    };
    let Some((gguf, dev_id)) = resident_engine(spec) else {
        LAST_FAILURE_TRANSIENT.with(|c| c.set(true));
        return None;
    };
    if !t.chain || !arm_trace(spec, &gguf, dev_id, t.tier, t.chain, t.attention) {
        log::warn!("LlmEngine '{}': decision trace unavailable — response dropped", spec.name);
        return None;
    }
    match run_decision(spec, &gguf, dev_id, prompt, &t) {
        Ok((answer, trace)) => {
            mark_model_available(&spec.model_id, "generation_success");
            Some(Generated { text: String::new(), decision: Some(answer), trace: Some(trace), device: dev_id })
        }
        Err(crate::llama_engine::GenError::Unavailable) => {
            LAST_FAILURE_TRANSIENT.with(|c| c.set(true));
            None
        }
        Err(e) => {
            log::warn!("LlmEngine '{}': decision failed ({:?}) — response dropped", spec.name, e);
            None
        }
    }
}

/// The traced decision of a request: its answer plaintext and the trace committing to it.
fn run_decision(spec: &ModelSpec, gguf: &str, dev_id: u32, prompt: &str, t: &Traced) -> Result<(Vec<u8>, crate::trace::ResponseTrace), crate::llama_engine::GenError> {
    use crate::llama_engine::{trace_decision, trace_labels, GenError};
    use keryx_verifiable_inference::decision::{cerno_segments, kev_segments, pplx_segments, score, DecisionAnswer};
    let fail = |s: &str| GenError::Failed(s.to_string());
    let dev = dev_id as usize;
    let plain = hex::decode(prompt).map_err(|_| fail("decision prompt is not hex"))?;
    let dctx = crate::trace::decision_ctx(t.tier).ok_or_else(|| fail("no decision head"))?;
    let m = if t.attention { crate::trace::TierManifest::for_attn(t.tier) } else { crate::trace::TierManifest::for_chain(t.tier) }
        .ok_or_else(|| fail("no stage-2 manifest"))?;
    let (_, pctx) = crate::trace::chain_ctx(t.tier).ok_or_else(|| fail("no stage-2 context"))?;
    let prefix = crate::trace::prefix_tokens(&pctx, &t.request_hash);
    let bounds = decision_bounds(t, crate::models::ctx_window(spec).0);
    let fits = |tokens: &[i32]| {
        (bounds.0..=bounds.1).contains(&tokens.len()) && tokens.last() == Some(&(dctx.pointer_tok as i32))
    };
    if !dctx.labels.is_empty() {
        let codes = label_codes(gguf, dev, dctx.labels)?;
        let segments = if t.tier == crate::trace::CERNO_SLOT { cerno_segments } else { pplx_segments };
        let (req, tokens) = fitted_decision(&plain, bounds, |req| {
            let codes = codes.get(..req.options.len()).ok_or_else(|| fail("more options than label codes"))?;
            render_segments(gguf, dev, segments(req, codes), &prefix, pctx.offset)
        })?;
        let n = req.options.len();
        if !fits(&tokens) {
            return Err(fail("the rendered prompt does not fit the decision shape"));
        }
        let d = trace_labels(gguf, dev, &tokens, &dctx.labels[..n])?;
        if d.logits.len() != n || d.logits.iter().any(|s| !s.is_finite()) {
            return Err(fail("non-finite decision score"));
        }
        let answer = DecisionAnswer { positions: dctx.labels[..n].to_vec(), scores: d.logits }.encode();
        let trace = decision_trace(&m, t.attention, &answer, tokens, d.ubatch, d.leaves, d.seq)?;
        return Ok((answer, trace));
    }
    let (req, tokens) = fitted_decision(&plain, bounds, |req| render_segments(gguf, dev, kev_segments(req), &prefix, pctx.offset))?;
    if !fits(&tokens) {
        return Err(fail("the rendered prompt does not fit the decision shape"));
    }
    let n_prompt = tokens.len() as u32;
    let d = trace_decision(gguf, dev, &tokens)?;
    let (Some((&pointer, markers)), Some((q_row, o_rows))) = (d.positions.split_last(), d.rows.split_last()) else {
        return Err(fail("no decision rows"));
    };
    if pointer + 1 != n_prompt
        || markers.len() != req.options.len()
        || markers.iter().any(|&p| tokens.get(p as usize) != Some(&(dctx.marker_tok as i32)))
        || q_row.len() != 512
    {
        return Err(fail("decision rows do not match the prompt"));
    }
    let half = q_row.len() / 2;
    let scores: Vec<f32> = o_rows.iter().map(|o| score(&q_row[..half], &o[half..]).0 as f32).collect();
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(fail("non-finite decision score"));
    }
    let answer = DecisionAnswer { positions: markers.to_vec(), scores }.encode();
    let trace = decision_trace(&m, t.attention, &answer, tokens, d.ubatch, d.leaves, d.seq)?;
    Ok((answer, trace))
}

/// The tokens of a rendered decision prompt, the request prefix at `offset`.
fn render_segments(
    gguf: &str,
    dev: usize,
    segments: Vec<keryx_verifiable_inference::decision::Segment>,
    prefix: &[i32],
    offset: u32,
) -> Result<Vec<i32>, crate::llama_engine::GenError> {
    use crate::llama_engine::{tokenize, GenError};
    use keryx_verifiable_inference::decision::Segment;
    let fail = |s: &str| GenError::Failed(s.to_string());
    let mut tokens: Vec<i32> = Vec::new();
    for seg in segments {
        match seg {
            Segment::Special(s) => match tokenize(gguf, dev, s, true).map_err(GenError::Failed)?[..] {
                [id] => tokens.push(id),
                _ => return Err(fail("a special token of the template is not one token")),
            },
            Segment::Text(x) => tokens.extend(tokenize(gguf, dev, &x, false).map_err(GenError::Failed)?),
            Segment::Prefix => {
                if tokens.len() != offset as usize {
                    return Err(fail("the prefix is not at its offset"));
                }
                tokens.extend_from_slice(prefix);
            }
        }
    }
    Ok(tokens)
}

/// The single-token label codes of the model hosting `gguf`, checked against the tier's `labels`.
fn label_codes(gguf: &str, dev: usize, labels: &[u32]) -> Result<Vec<String>, crate::llama_engine::GenError> {
    use crate::llama_engine::{tokenize, GenError};
    let (mut codes, mut ids) = (Vec::new(), Vec::new());
    for c in keryx_verifiable_inference::decision::label_codes() {
        if ids.len() == labels.len() {
            break;
        }
        if let [id] = tokenize(gguf, dev, &c, false).map_err(GenError::Failed)?[..] {
            codes.push(c);
            ids.push(id as u32);
        }
    }
    if ids != labels {
        return Err(GenError::Failed("the model's label codes differ from the tier's".into()));
    }
    Ok(codes)
}

/// The response trace of a decision prompt, committing to `answer` in place of generated tokens.
#[allow(clippy::too_many_arguments)]
fn decision_trace(
    m: &crate::trace::TierManifest,
    attention: bool,
    answer: &[u8],
    tokens: Vec<i32>,
    ubatch: Vec<u32>,
    leaves: Vec<[u8; 32]>,
    seq: Option<Vec<[u8; 32]>>,
) -> Result<crate::trace::ResponseTrace, crate::llama_engine::GenError> {
    use crate::llama_engine::GenError;
    let fail = |s: &str| GenError::Failed(s.to_string());
    let n_prompt = tokens.len() as u32;
    let mut record = crate::trace::TraceRecord::new_chain(m, n_prompt, ubatch, leaves, &tokens).ok_or_else(|| fail("incomplete decision trace"))?;
    record.tokens_root = Some(keryx_verifiable_inference::decision::DecisionAnswer::commitment(answer));
    let seq = match (attention, seq) {
        (true, Some(leaves)) => Some(crate::trace::SeqTrace::new(leaves).ok_or_else(|| fail("empty sequence leaves"))?),
        (true, None) => return Err(fail("no sequence leaves")),
        (false, _) => None,
    };
    Ok(crate::trace::ResponseTrace { record, tokens, seq })
}

/// Context tokens the node reserves beyond the prompt and the answer budget.
const CONTEXT_OVERHEAD_TOKENS: usize = 512;
/// Context positions the engine keeps free past a traced prompt.
const CONTEXT_MARGIN_TOKENS: u32 = 16;

/// Byte budget of a prompt sure to fit `ctx_floor` with `max_tokens` and the overhead (a token
/// spans at least one byte).
fn prompt_budget(ctx_floor: u32, max_tokens: usize) -> usize {
    (ctx_floor as usize).saturating_sub(max_tokens.saturating_add(CONTEXT_OVERHEAD_TOKENS))
}

/// `prompt` cut to `cap` bytes keeping its head and its tail, on character boundaries; `None`
/// when it already fits.
fn head_tail_cut(prompt: &str, cap: usize) -> Option<String> {
    const SEP: &str = "\n…\n";
    if prompt.len() <= cap {
        return None;
    }
    let budget = cap.saturating_sub(SEP.len());
    let mut head = budget / 2;
    while !prompt.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = prompt.len() - (budget - head);
    while !prompt.is_char_boundary(tail) {
        tail += 1;
    }
    Some(if cap < SEP.len() { String::new() } else { format!("{}{SEP}{}", &prompt[..head], &prompt[tail..]) })
}

/// `prompt` cut by [`head_tail_cut`] to at most `cap` tokens of the engine's tokenizer; `None`
/// when it already fits.
fn cut_to_tokens(gguf: &str, gpu: usize, prompt: &str, cap: u32) -> Option<String> {
    let fits = |s: &str| crate::llama_engine::tokenize(gguf, gpu, s, false).is_ok_and(|t| t.len() <= cap as usize);
    if fits(prompt) {
        return None;
    }
    let (mut lo, mut hi) = (0usize, prompt.len());
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if head_tail_cut(prompt, mid).is_some_and(|c| fits(&c)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(head_tail_cut(prompt, lo).unwrap_or_default())
}

thread_local! {
    static LAST_FAILURE_TRANSIENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last inference that produced nothing on this thread failed for a passing reason
/// (no engine resident or available yet), so a later try may succeed.
pub fn last_failure_transient() -> bool {
    LAST_FAILURE_TRANSIENT.with(|c| c.get())
}

fn run_inference(model_id: &[u8; 32], prompt: &str, max_tokens: usize, traced: Option<Traced>) -> Option<Generated> {
    LAST_FAILURE_TRANSIENT.with(|c| c.set(false));
    let _serving = ServingGuard::new();
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs.iter().find(|s| &s.model_id == model_id)?;
    if crate::models::is_decision_model(model_id) {
        return run_decision_request(spec, prompt, traced);
    }
    let prompt = engine_prompt(prompt);

    let Some((gguf, dev_id)) = resident_engine(spec) else {
        LAST_FAILURE_TRANSIENT.with(|c| c.set(true));
        return None;
    };
    let traced = traced.filter(|t| arm_trace(spec, &gguf, dev_id, t.tier, t.chain, t.attention));
    let prompt = match traced.and_then(|t| t.read_cap) {
        Some(cap) => match cut_to_tokens(&gguf, dev_id as usize, prompt.as_ref(), cap) {
            Some(cut) => {
                log::warn!("LlmEngine '{}': prompt past its announced {} tokens — reading {} of its {} bytes", spec.name, cap, cut.len(), prompt.len());
                std::borrow::Cow::Owned(cut)
            }
            None => prompt,
        },
        None => prompt,
    };
    let plan = match traced.as_ref() {
        Some(t) => {
            let m = if t.attention {
                crate::trace::TierManifest::for_attn(t.tier)?
            } else if t.chain {
                crate::trace::TierManifest::for_chain(t.tier)?
            } else {
                crate::trace::TierManifest::for_tier(t.tier)?
            };
            let owned_ctx =
                if t.chain { crate::trace::chain_ctx(t.tier).map(|c| c.1) } else { crate::trace::prefix_ctx(t.tier).cloned() };
            let tokens = owned_ctx.as_ref().map(|c| crate::trace::prefix_tokens(c, &t.request_hash));
            Some((m, owned_ctx, tokens))
        }
        None => None,
    };

    let attempt = |prompt: &str| {
        // llama.cpp gets the raw tokens of whatever string we pass — apply the model's chat
        // template here (template-strict models emit EOG immediately on a bare prompt).
        let templated = format_prompt_by_name(spec.name, prompt);
        let (Some(t), Some((m, owned_ctx, tokens))) = (traced.as_ref(), plan.as_ref()) else {
            return crate::llama_engine::generate(&gguf, dev_id as usize, &templated, max_tokens).map(|text| (text, None));
        };
        let (chain, attention) = (t.chain, t.attention);
        let min_prompt = t.min_prompt_positions();
        let per_position = keryx_verifiable_inference::shape::ANSWER_BYTES_PER_POSITION;
        let ctx = owned_ctx.as_ref();
        let parts = ctx.and_then(|_| format_prompt_parts(spec.name, prompt));
        if ctx.is_some() && parts.is_none() {
            fatal(&format!("'{}' has no prefix template", spec.name));
        }
        let (head, prefix) = match (&parts, tokens, ctx) {
            (Some((head, rest)), Some(tokens), Some(c)) => {
                (head.as_str(), Some(crate::llama_engine::PromptPrefix { tokens, head_tokens: c.offset, rest }))
            }
            _ => (templated.as_str(), None),
        };
        let generated = match crate::llama_engine::generate_traced(&gguf, dev_id as usize, head, prefix, max_tokens, min_prompt, per_position) {
            Err(crate::llama_engine::GenError::PromptHead(detail)) => fatal(&format!("'{}': {}", spec.name, detail)),
            other => other,
        };
        generated.and_then(|g| {
            if let (Some(c), Some(tokens)) = (ctx, &tokens) {
                let (lo, hi) = (c.offset as usize, c.offset as usize + tokens.len());
                if g.tokens.get(lo..hi) != Some(tokens.as_slice()) {
                    return Err(crate::llama_engine::GenError::Failed("the fed prompt does not carry the request prefix".to_string()));
                }
            }
            let record = if chain {
                crate::trace::TraceRecord::new_chain(&m, g.n_prompt, g.ubatch, g.leaves, &g.tokens)
            } else {
                crate::trace::TraceRecord::new(&m, g.n_prompt, g.ubatch, g.leaves)
            };
            let seq = if attention { g.seq.and_then(crate::trace::SeqTrace::new) } else { None };
            let record = record.filter(|_| !attention || seq.is_some());
            if record.is_none() {
                log::warn!("LlmEngine '{}': incomplete trace — answering without a commitment", spec.name);
            }
            Ok((g.text, record.map(|record| crate::trace::ResponseTrace { record, tokens: g.tokens, seq })))
        })
    };

    let mut outcome = attempt(prompt.as_ref());
    if let (Err(crate::llama_engine::GenError::PromptTooLong(_)), Some(t)) = (&outcome, traced.as_ref()) {
        let cap = prompt_budget(crate::models::ctx_window(spec).0, max_tokens);
        if t.prompt_len as usize <= cap {
            if let Some(cut) = head_tail_cut(prompt.as_ref(), cap) {
                log::warn!("LlmEngine '{}': prompt too long — retrying with {} of its {} bytes", spec.name, cut.len(), prompt.len());
                outcome = attempt(&cut);
            }
        }
    }

    match outcome {
        Ok((text, trace)) if trace.is_some() || !text.trim().is_empty() => {
            mark_model_available(model_id, "generation_success");
            Some(Generated { text: truncate_answer(strip_turn_end(spec.name, text), max_tokens), decision: None, trace, device: dev_id })
        }
        Ok(_) => {
            log::warn!("LlmEngine '{}': llama generate returned an empty answer — response dropped", spec.name);
            None
        }
        Err(crate::llama_engine::GenError::PromptTooLong(detail)) => {
            log::warn!("LlmEngine '{}': prompt too long ({}) — response dropped", spec.name, detail);
            mark_model_available(model_id, "generation_success");
            None
        }
        Err(e) => {
            if matches!(e, crate::llama_engine::GenError::Unavailable) {
                LAST_FAILURE_TRANSIENT.with(|c| c.set(true));
            }
            log::warn!("LlmEngine '{}': llama generate failed ({:?}) — response dropped", spec.name, e);
            None
        }
    }
}

/// The block task trace of `tier` for the window seeded by `window_seed`, on the engine hosting
/// `model_id`. Blocking.
pub fn run_block_task(model_id: &[u8; 32], tier: u8, window_seed: &[u8; 32]) -> Option<crate::trace::ResponseTrace> {
    use keryx_verifiable_inference::block_task::{task_tokens, TASK_LEN};
    let tier = crate::trace::slot(model_id, tier)?;
    let _serving = ServingGuard::new();
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs.iter().find(|s| &s.model_id == model_id)?;
    let (gguf, dev_id) = resident_engine(spec)?;
    if !arm_trace(spec, &gguf, dev_id, tier, true, false) {
        return None;
    }
    let m = crate::trace::TierManifest::for_chain(tier)?;
    let (_, pctx) = crate::trace::chain_ctx(tier)?;
    let tokens: Vec<i32> = task_tokens(&pctx.table, window_seed).into_iter().map(|t| t as i32).collect();
    let traced = match crate::llama_engine::trace_tokens(&gguf, dev_id as usize, &tokens) {
        Ok(t) => t,
        Err(e) => {
            log::warn!("LlmEngine '{}': block task not traced ({})", spec.name, e);
            return None;
        }
    };
    let record = crate::trace::TraceRecord::new_chain(&m, TASK_LEN, traced.ubatch, traced.leaves, &tokens);
    if record.is_none() {
        log::warn!("LlmEngine '{}': incomplete block task trace", spec.name);
    }
    Some(crate::trace::ResponseTrace { record: record?, tokens, seq: None })
}

/// The task opening of the block `block_hash` from the task trace of its window, checked as the
/// node will check it. Blocking.
pub fn open_block_task(model_id: &[u8; 32], tier: u8, trace: &crate::trace::ResponseTrace, window_seed: &[u8; 32], block_hash: &[u8; 32]) -> Option<Vec<u8>> {
    use keryx_verifiable_inference::block_task::{draw_seed, task_bytes, task_prefix, verify_block_task};
    let tier = crate::trace::slot(model_id, tier)?;
    let _serving = ServingGuard::new();
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs.iter().find(|s| &s.model_id == model_id)?;
    let (gguf, dev_id) = resident_engine(spec)?;
    if !arm_trace(spec, &gguf, dev_id, tier, true, false) {
        return None;
    }
    let index = weight_index(spec, &gguf)?;
    let m = crate::trace::TierManifest::for_chain(tier)?;
    let (ctx, pctx) = crate::trace::chain_ctx(tier)?;
    let body = match open_chain(&gguf, dev_id, &m, &task_prefix(&pctx), trace, &draw_seed(block_hash), &task_bytes(window_seed), [0u8; 32], &index)
        .and_then(|(b, r)| inline_resid(&b, &r))
    {
        Ok(b) => b,
        Err(e) => {
            log::warn!("LlmEngine '{}': block task opening failed ({})", spec.name, e);
            return None;
        }
    };
    let opening = keryx_verifiable_inference::opening::Opening::decode(&body)?;
    if let Err(e) = verify_block_task(&m.tier_ctx(&index), &ctx, &pctx, &trace.record.trace_root, window_seed, block_hash, &opening) {
        log::error!("LlmEngine '{}': block task opening fails its self-check ({:?})", spec.name, e);
        return None;
    }
    Some(body)
}

/// Builds the opening body of an audited response on the GPU that served it: replays the
/// response to each drawn position and proves the captured bytes against the possession index.
/// The opening of an audited response: the drawn points and, for a response accepted under the
/// prefix rule, its prefix point.
/// The attention phase of `path` of an audited response, `prev` the partials of its previous
/// phase; `None` when it cannot be built.
pub fn open_attention_phase(
    model_id: &[u8; 32],
    tier: u8,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    path: &[u64],
    prev: &[u8],
) -> Option<Vec<u8>> {
    let tier = crate::trace::slot(model_id, tier)?;
    let _serving = ServingGuard::new();
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs.iter().find(|s| &s.model_id == model_id)?;
    let (gguf, dev_id) = resident_engine(spec)?;
    if trace.seq.is_none() || !arm_trace(spec, &gguf, dev_id, tier, true, true) {
        return None;
    }
    let index = weight_index(spec, &gguf)?;
    let m = crate::trace::TierManifest::for_attn(tier)?;
    match open_attention(&gguf, dev_id, &m, trace, seed, response_txid, &index, path, Some(prev)) {
        Ok(body) => Some(body),
        Err(e) => {
            log::warn!("LlmEngine '{}': attention phase {:?} failed ({})", spec.name, path, e);
            None
        }
    }
}

pub fn open_trace(
    model_id: &[u8; 32],
    tier: u8,
    trace: &crate::trace::ResponseTrace,
    seed: &[u8; 32],
    response_txid: [u8; 32],
    request_hash: &[u8; 32],
    accepted_daa: u64,
) -> Option<Vec<u8>> {
    use crate::trace::{build_point, build_prefix_point, draw_point, draw_prefix, opening_body, prefix_active, prefix_ctx, TierManifest, POINTS};
    let tier = crate::trace::slot(model_id, tier)?;
    let _serving = ServingGuard::new();
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs.iter().find(|s| &s.model_id == model_id)?;
    let chain = trace.record.stage == crate::trace::STAGE_CHAIN;
    let attention = chain && trace.seq.is_some();
    let (gguf, dev_id) = resident_engine(spec)?;
    if !arm_trace(spec, &gguf, dev_id, tier, chain, attention) {
        return None;
    }
    let index = weight_index(spec, &gguf)?;
    if chain {
        let mut m = if attention { TierManifest::for_attn(tier)? } else { TierManifest::for_chain(tier)? };
        if let Some(c) = &mut m.chain {
            c.output_role_feed = accepted_daa >= crate::pom::h19_activation_daa();
        }
        let (_, pctx) = crate::trace::chain_ctx(tier)?;
        return match open_pieces(&gguf, dev_id, &m, &pctx, trace, seed, request_hash, response_txid, &index, crate::trace::decision_ctx(tier)) {
            Ok(bodies) => Some(crate::trace_seq::bundle(&bodies)),
            Err(e) => {
                log::warn!("LlmEngine '{}': stage-2 opening failed ({})", spec.name, e);
                None
            }
        };
    }
    let m = TierManifest::for_tier_at(tier, accepted_daa)?;
    let rec = &trace.record;
    let mut points = Vec::with_capacity(POINTS as usize);
    for i in 0..POINTS {
        let p = draw_point(&m, rec.n_prompt, rec.n_pos, seed, i)?;
        let (x, y) = match crate::llama_engine::replay(&gguf, dev_id as usize, &trace.tokens, rec.n_prompt, p.t as u32, p.leaf_x(), p.leaf_y()) {
            Ok(xy) => xy,
            Err(e) => {
                log::warn!("LlmEngine '{}': replay failed at position {} ({})", spec.name, p.t, e);
                return None;
            }
        };
        if *blake3::hash(&x).as_bytes() != rec.leaf(p.t, p.leaf_x()) || *blake3::hash(&y).as_bytes() != rec.leaf(p.t, p.leaf_y()) {
            log::error!("LlmEngine '{}': replay of position {} does not reproduce the committed trace", spec.name, p.t);
            return None;
        }
        points.push(build_point(&m, rec, &p, x, &y, &index)?);
    }
    let mut prefix = None;
    if let Some(ctx) = prefix_ctx(tier).filter(|_| prefix_active(accepted_daa)) {
        let t = draw_prefix(ctx, seed);
        let (x, _) = match crate::llama_engine::replay(&gguf, dev_id as usize, &trace.tokens, rec.n_prompt, t as u32, 0, 1) {
            Ok(xy) => xy,
            Err(e) => {
                log::warn!("LlmEngine '{}': replay failed at prefix position {} ({})", spec.name, t, e);
                return None;
            }
        };
        if *blake3::hash(&x).as_bytes() != rec.leaf(t, 0) {
            log::error!("LlmEngine '{}': replay of prefix position {} does not reproduce the committed trace", spec.name, t);
            return None;
        }
        prefix = Some(build_prefix_point(&m, rec, ctx, request_hash, t, x, &index)?);
    }
    opening_body(response_txid, points, prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_turn_end_is_stripped() {
        assert_eq!(strip_turn_end("inkling-2-mini", "Salut !<|end_message|>".into()), "Salut !");
        assert_eq!(strip_turn_end("inkling-2-mini", "a <|end_message|> b".into()), "a <|end_message|> b");
        assert_eq!(strip_turn_end("gemma-4-26b-a4b", "x<|end_message|>".into()), "x<|end_message|>");
    }

    fn stage2_opening(x: &[usize], streams: usize) -> keryx_verifiable_inference::opening::Opening {
        use keryx_verifiable_inference::opening::{EntryOpening, HcSource, LeafBytes, LinkOpening, Opening, Point, PrefixPoint};
        Opening {
            response_txid: [5; 32],
            points: x.iter().enumerate().map(|(i, &n)| Point { x: vec![i as u8; n], ..Default::default() }).collect(),
            prefix: Some(PrefixPoint { x: vec![9; 4608], ..Default::default() }),
            links: (0..x.len())
                .map(|i| (i as u32, LinkOpening::HcIn { layer: EntryOpening::default(), src: HcSource::Streams(LeafBytes { bytes: vec![1; streams], leaf_path: vec![] }) }))
                .collect(),
            experts: vec![None; x.len()],
            resid: None,
            roots: Some(([6; 32], [7; 32])),
        }
    }

    #[test]
    fn a_point_over_the_cap_alone_is_sent_in_two_halves() {
        use keryx_verifiable_inference::opening::{ChainPart, ChunkRange, MAX_BODY_LEN, HALF_LINK, HALF_PRODUCT};
        let mut o = stage2_opening(&[23_040, 4_608], 81_920);
        o.points[0].rows = vec![ChunkRange { first_chunk: 0, chunks: vec![7; 21_760], proof: vec![[1; 32]; 33] }];
        let big = o.encode();
        let parts = chain_parts(big.clone()).unwrap();
        assert!(parts.iter().all(|b| b.len() + SEEDED_OVERHEAD <= MAX_BODY_LEN));
        let halves: Vec<u8> = parts.iter().flat_map(|b| ChainPart::decode(b).unwrap().points).filter(|q| q.index == 0).map(|q| q.half).collect();
        assert!(halves.contains(&HALF_PRODUCT) && halves.contains(&HALF_LINK));
        verify_chain_parts(&big, &parts).unwrap();
        let without_link: Vec<Vec<u8>> = parts.iter().filter(|b| !ChainPart::decode(b).unwrap().points.iter().any(|q| q.half == HALF_LINK)).cloned().collect();
        assert!(verify_chain_parts(&big, &without_link).is_err());
    }

    #[test]
    fn a_stage2_opening_over_the_cap_is_sent_in_parts() {
        use keryx_verifiable_inference::opening::MAX_BODY_LEN;
        let small = stage2_opening(&[2_000, 2_000], 16_384).encode();
        assert_eq!(chain_parts(small.clone()).unwrap(), vec![small]);

        let big = stage2_opening(&[18_432, 4_608], 65_536).encode();
        assert!(big.len() + SEEDED_OVERHEAD > MAX_BODY_LEN);
        let parts = chain_parts(big.clone()).unwrap();
        assert!(parts.len() >= 2);
        assert!(parts.iter().all(|b| b.len() + SEEDED_OVERHEAD <= MAX_BODY_LEN));
        verify_chain_parts(&big, &parts).unwrap();
        assert!(verify_chain_parts(&big, &parts[..1]).is_err());
        let mut forged = parts.clone();
        let last = forged[1].len() - 1;
        forged[1][last] ^= 1;
        assert!(verify_chain_parts(&big, &forged).is_err());
    }

    #[test]
    fn engine_prompt_drops_nul_characters() {
        assert!(matches!(engine_prompt("Say hello."), std::borrow::Cow::Borrowed("Say hello.")));
        assert_eq!(engine_prompt("Say hel\0lo\0."), "Say hello.");
        assert_eq!(engine_prompt("\0\0"), "");
        assert!(std::ffi::CString::new(engine_prompt("a\0b").into_owned()).is_ok());
    }

    #[test]
    fn any_text_reads_as_a_decision() {
        use keryx_verifiable_inference::decision::DecisionRequest;
        for text in ["", "Reply with exactly: OK", "a\0b", "KXDQ", "\u{fffd}\n\n"] {
            let req = text_decision(text);
            assert_eq!(req.state, text.replace('\0', ""));
            assert_eq!(DecisionRequest::decode(&req.encode()), Some(req));
        }
    }

    #[test]
    fn a_decision_is_fitted_to_its_bounds() {
        use keryx_verifiable_inference::decision::{DecisionOption, DecisionRequest, QuestionType};
        // one token per byte, spaces free
        let render = |r: &DecisionRequest| -> Result<Vec<i32>, ()> {
            let text = r.options.iter().fold(format!("{}{}", r.state, r.instructions), |t, o| t + &o.key + &o.description);
            Ok(text.bytes().filter(|b| *b != b' ').map(i32::from).collect())
        };
        let ask = |state: String, description: String| DecisionRequest {
            kind: QuestionType::Choice,
            state,
            instructions: "Which one?".into(),
            options: vec![DecisionOption { key: "a".into(), description }, DecisionOption { key: "b".into(), description: String::new() }],
        };
        let short = ask("x".repeat(50), String::new());
        assert_eq!(fitted_decision(&short.encode(), (1, 100), render).unwrap().0, short);
        let long = ask("x".repeat(5_000), String::new());
        let (cut, tokens) = fitted_decision(&long.encode(), (1, 100), render).unwrap();
        assert_eq!((cut.kind, &cut.instructions, &cut.options), (long.kind, &long.instructions, &long.options));
        assert!((98..=100).contains(&tokens.len()), "{}", tokens.len());
        let wide = ask("x".into(), "y".repeat(5_000));
        let (text, tokens) = fitted_decision(&wide.encode(), (1, 100), render).unwrap();
        assert_eq!((text.kind, text.options.len()), (QuestionType::Noul, 2));
        assert!(tokens.len() <= 100);
        for plain in [vec![b' '; 5_000], ask(" ".repeat(5_000), String::new()).encode()] {
            let tokens = fitted_decision(&plain, (90, 100), render).unwrap().1;
            assert!((90..=91).contains(&tokens.len()), "{}", tokens.len());
        }
    }

    #[test]
    fn decision_bounds_mirror_the_node() {
        let t = |prompt_len, read_cap| Traced { tier: 0, prompt_len, request_hash: [0; 32], chain: true, attention: true, read_cap };
        assert_eq!(decision_bounds(&t(1_600, None), 65_536), (100, 65_520));
        assert_eq!(decision_bounds(&t(130_000, Some(100)), 65_536), (100, 612));
        assert_eq!(decision_bounds(&t(1_600, Some(65_536)), 65_536), (100, 65_520));
        assert_eq!(decision_bounds(&t(u32::MAX, Some(u32::MAX)), 65_536).1, 65_520);
    }

    /// A prompt far longer than it announces is answered within the positions the node accepts.
    /// `KERYX_TEST_MODEL_GPU0=<gguf> cargo test --release -- --ignored a_prompt_past_its_announced_tokens --nocapture`
    #[test]
    #[ignore]
    fn a_prompt_past_its_announced_tokens_stays_within_them() {
        std::env::set_var("GGML_CUDA_DISABLE_GRAPHS", "1");
        std::env::set_var("LLAMA_ATTN_ROT_DISABLE", "1");
        let _ = env_logger::builder().is_test(true).filter_level(log::LevelFilter::Info).try_init();
        let gguf_in = std::env::var("KERYX_TEST_MODEL_GPU0").expect("set KERYX_TEST_MODEL_GPU0");
        crate::pom::set_testnet(true);
        init_supported(crate::models::REGISTRY);
        let spec = crate::models::spec_for_gguf(&gguf_in).expect("registry model");
        let ctier = crate::models::H19_LINEUP.iter().position(|m| m.model_id == spec.model_id).map(|t| t as u8).expect("tiered model");
        let tier = crate::trace::slot(&spec.model_id, ctier).expect("trace slot");
        let digits: String = (0..130_000u32).map(|i| char::from(b'0' + (i.wrapping_mul(2_654_435_761) >> 28) as u8 % 10)).collect();
        let mut bad = 0;
        for (name, prompt, cap) in [("short", "Say hello.".to_string(), 10u32), ("digits", digits, 100), ("spaces", " ".repeat(130_000), 100), ("one", "a ".repeat(65_000), 1), ("spaces 8000", " ".repeat(130_000), 8_000)] {
            let rh = *blake3::hash(name.as_bytes()).as_bytes();
            let t = Traced { tier, prompt_len: prompt.len() as u32, request_hash: rh, chain: true, attention: true, read_cap: Some(cap) };
            let g = run_inference(&spec.model_id, &prompt, 32, Some(t)).unwrap_or_else(|| panic!("{name}: no answer"));
            let n = g.trace.expect("trace").record.n_prompt;
            let (min, max) = ((t.prompt_len / 16).min(cap), cap + CONTEXT_OVERHEAD_TOKENS as u32);
            let ok = (min..=max).contains(&n);
            bad += !ok as u32;
            eprintln!("ANNOUNCED {name}: {} bytes, {cap} announced, {n} positions, {min} to {max} allowed: {}, text {:?}", prompt.len(), if ok { "ok" } else { "REFUSED" }, g.text.chars().take(80).collect::<String>());
        }
        assert_eq!(bad, 0);
    }

    /// Malformed and overlong decisions are answered within their bounds, and their openings verify.
    /// `KERYX_TEST_MODEL_GPU0=<gguf> cargo test --release -- --ignored malformed_decisions_are_answered --nocapture`
    #[test]
    #[ignore]
    fn malformed_decisions_are_answered() {
        use crate::trace::TierManifest;
        use keryx_verifiable_inference::decision::{verify_decision_opening, DecisionAnswer, DecisionOption, DecisionRequest, QuestionType};
        use keryx_verifiable_inference::opening::DecisionOpening;
        std::env::set_var("GGML_CUDA_DISABLE_GRAPHS", "1");
        std::env::set_var("LLAMA_ATTN_ROT_DISABLE", "1");
        let _ = env_logger::builder().is_test(true).filter_level(log::LevelFilter::Info).try_init();
        let gguf_in = std::env::var("KERYX_TEST_MODEL_GPU0").expect("set KERYX_TEST_MODEL_GPU0");
        crate::pom::set_testnet(true);
        init_supported(crate::models::REGISTRY);
        let spec = crate::models::spec_for_gguf(&gguf_in).expect("registry model");
        let ctier = crate::models::H19_LINEUP.iter().position(|m| m.model_id == spec.model_id).map(|t| t as u8).expect("tiered model");
        let tier = crate::trace::slot(&spec.model_id, ctier).expect("trace slot");
        let dctx = crate::trace::decision_ctx(tier).expect("decision model");
        let digits: Vec<u8> = (0..130_000u32).map(|i| b'0' + (i.wrapping_mul(2_654_435_761) >> 28) as u8 % 10).collect();
        let noise: Vec<u8> = (0..130_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let ask = |state: &[u8], options: usize, description: usize| {
            let options = (0..options).map(|i| DecisionOption { key: format!("k{i}"), description: "7 ".repeat(description) }).collect();
            DecisionRequest { kind: QuestionType::Choice, state: String::from_utf8(state.to_vec()).unwrap(), instructions: "Which key comes next?".into(), options }.encode()
        };
        let cases: [(&str, Vec<u8>, Option<u32>, usize); 14] = [
            ("long", ask(&digits[..120_000], 3, 1), None, 3),
            ("long announced", ask(&digits[..120_000], 3, 1), Some(100), 3),
            ("long options", ask(b"x", 200, 300), Some(100), 2),
            ("repeated", ask(&digits[..10_000], 3, 1), Some(10_060), 3),
            ("spaces asked", ask(&[b' '; 120_000], 3, 1), Some(65_536), 3),
            ("spaces announced", vec![b' '; 130_000], Some(8_000), 2),
            ("text", b"Reply with exactly: OK".to_vec(), None, 2),
            ("empty", vec![], None, 2),
            ("truncated", b"KXDQ\x01\x00\xff\xff\xff\xff".to_vec(), None, 2),
            ("nul", vec![0; 130_000], None, 2),
            ("spaces", vec![b' '; 130_000], None, 2),
            ("digits", digits.clone(), None, 2),
            ("announced", digits, Some(100), 2),
            ("noise", noise, None, 2),
        ];
        for (name, plain, read_cap, n_options) in cases {
            let rh = *blake3::hash(name.as_bytes()).as_bytes();
            let t = Traced { tier, prompt_len: plain.len() as u32, request_hash: rh, chain: true, attention: true, read_cap };
            let t0 = std::time::Instant::now();
            let g = run_inference(&spec.model_id, &decision_prompt_text(&plain), 0, Some(t)).unwrap_or_else(|| panic!("{name}: no answer"));
            let answer = DecisionAnswer::decode(&g.decision.expect("decision")).expect("answer");
            let tr = g.trace.expect("trace");
            assert_eq!(answer.scores.len(), n_options, "{name}");
            let (min, max) = decision_bounds(&t, crate::models::ctx_window(spec).0);
            assert!((min..=max).contains(&(tr.record.n_prompt as usize)), "{name}: {} positions, {min} to {max} allowed", tr.record.n_prompt);
            eprintln!("MALFORMED {name}: {} bytes, {} positions, answered in {:.1?}", plain.len(), tr.record.n_prompt, t0.elapsed());
            let (gguf, dev) = resident_engine(spec).expect("engine");
            let index = weight_index(spec, &gguf).expect("index");
            let m = TierManifest::for_attn(tier).unwrap();
            let (_, pctx) = crate::trace::chain_ctx(tier).unwrap();
            let seed = *blake3::hash(b"malformed").as_bytes();
            let bodies = open_pieces(&gguf, dev, &m, &pctx, &tr, &seed, &rh, [3u8; 32], &index, Some(dctx)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let body = bodies.get(bodies.len().wrapping_sub(2)).and_then(|b| DecisionOpening::decode(b)).expect("decision piece");
            let root = tr.record.tokens_root.expect("answer commitment");
            verify_decision_opening(&m.tier_ctx(&index), &m.chain.unwrap(), &dctx, &tr.record.response_ctx(), &seed, &root, &body).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            eprintln!("MALFORMED {name}: opening verified after {:.1?}", t0.elapsed());
        }
    }

    #[test]
    fn prompt_budget_matches_the_node_safe_length() {
        assert_eq!(prompt_budget(8_192, 256), 8_192 - 256 - 512);
        assert_eq!(prompt_budget(256, 512), 0);
        assert_eq!(prompt_budget(32_768, usize::MAX), 0);
    }

    #[test]
    fn head_tail_cut_keeps_both_ends_within_the_cap() {
        assert_eq!(head_tail_cut("hello", 5), None);
        let text: String = (0..1_000).map(|i| char::from(b'a' + (i % 26) as u8)).collect();
        let cut = head_tail_cut(&text, 101).unwrap();
        assert!(cut.len() <= 101);
        assert!(text.starts_with(cut.split("\n…\n").next().unwrap()));
        assert!(text.ends_with(cut.split("\n…\n").nth(1).unwrap()));
        for wide in ["é".repeat(700), "😀".repeat(400), "aé😀".repeat(200)] {
            let cut = head_tail_cut(&wide, 333).unwrap();
            assert!(cut.len() <= 333, "{} bytes", cut.len());
        }
        assert_eq!(head_tail_cut("hello", 2).as_deref(), Some(""));
    }

    #[test]
    fn context_floors_mirror_the_node() {
        for m in crate::models::REGISTRY {
            let expected = match crate::models::H19_MODELS.iter().find(|(h, _)| h.model_id == m.model_id) {
                Some((_, t)) => crate::models::CONTEXT_FLOORS_H19[*t as usize],
                None if m.name == "qwen3.5-9b-abliterated" => 8_192,
                None => 32_768,
            };
            assert_eq!(m.ctx_floor, expected, "{}", m.name);
        }
    }

    /// A model with no arm of its own falls through to generic ChatML, which template-strict
    /// models answer with leaked control tokens or an unclosed thinking block. The generic tail
    /// is the tell: every real arm ends on something else.
    #[test]
    fn every_registered_model_has_its_own_chat_template() {
        // Positive control: an unknown model does fall back, so the tail below really is the
        // fallback's signature and the loop is not asserting a tautology.
        assert!(format_prompt_by_name("not-a-real-model", "hi").ends_with("<|im_start|>assistant\n"));
        // Decision models have no chat turn.
        for spec in crate::models::REGISTRY.iter().filter(|s| !crate::models::is_decision_model(&s.model_id)) {
            let templated = format_prompt_by_name(spec.name, "hi");
            assert!(
                !templated.ends_with("<|im_start|>assistant\n"),
                "{} has no chat template of its own — it falls back to generic ChatML",
                spec.name
            );
        }
    }

    /// The split template is the plain one with the request-id line inserted after the first
    /// role line, for every audited model.
    #[test]
    fn prefix_parts_rebuild_the_plain_template() {
        for name in ["qwen3.5-9b-abliterated", "glm-4-9b-0414", "gemma-4-12b-abliterated", "qwen3.8-27b", "kimi-linear-48b"] {
            let (head, rest) = format_prompt_parts(name, "hi").unwrap();
            assert!(head.ends_with("Request id:"), "{name}: {head:?}");
            assert!(rest.starts_with('\n'), "{name}: {rest:?}");
            assert_eq!(format!("{head}{rest}").replace("Request id:\n", ""), format_prompt_by_name(name, "hi"), "{name}");
        }
        assert!(format_prompt_parts("not-a-real-model", "hi").is_none());
    }

    /// The attention phases after `first`, each child drawn from a stand-in for the chain
    /// randomness, every phase checked as the node checks it.
    #[allow(clippy::too_many_arguments)]
    fn attention_phases(
        gguf: &str,
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        index: &crate::pom::WeightIndex,
        first: &[u8],
    ) -> Result<Vec<Vec<u8>>, String> {
        use keryx_verifiable_inference::attn_blocks::{child_weights, decode_partials, draw_weighted_child};
        use keryx_verifiable_inference::opening::{inner_body, AttnOpening};
        let dv = crate::trace_seq::draw_attn(m, &trace.record, seed).ok_or("no attention draw")?.dv;
        let decode = |b: &[u8]| inner_body(b).as_deref().and_then(AttnOpening::decode).or_else(|| AttnOpening::decode(b)).ok_or("undecodable attention body");
        let (mut path, mut prev, mut bodies) = (Vec::new(), decode(first)?.partials, Vec::new());
        while !prev.is_empty() {
            let rand = *blake3::hash(&[seed.as_slice(), &[path.len() as u8]].concat()).as_bytes();
            path.push(draw_weighted_child(&rand, &child_weights(&decode_partials(&prev, dv).ok_or("undecodable partials")?).ok_or("no draw weights")?));
            let body = open_attention(gguf, 0, m, trace, seed, [3u8; 32], index, &path, Some(&prev))?;
            prev = decode(&body)?.partials;
            bodies.push(body);
        }
        Ok(bodies)
    }

    /// Traces under the attention rule commit sequence leaves, and their trace, attention and
    /// recurrent openings verify as the node would.
    /// `KERYX_TEST_MODEL_GPU0=<gguf> cargo test --release -- --ignored attention_openings_verify --nocapture`
    #[test]
    #[ignore]
    fn attention_openings_verify() {
        use crate::llama_engine;
        std::env::set_var("GGML_CUDA_DISABLE_GRAPHS", "1");
        std::env::set_var("LLAMA_ATTN_ROT_DISABLE", "1");
        use crate::trace::{chain_ctx, prefix_tokens, ResponseTrace, SeqTrace, TierManifest, TraceRecord};
        let gguf = std::env::var("KERYX_TEST_MODEL_GPU0").expect("set KERYX_TEST_MODEL_GPU0");
        let spec = crate::models::spec_for_gguf(&gguf).expect("registry model");
        let tier = crate::models::pom_tier_index(&spec.model_id, u64::MAX).or_else(|| crate::models::H19_MODELS.iter().find(|(m, _)| m.model_id == spec.model_id).map(|(_, t)| *t)).expect("tiered model");
        let tier = crate::trace::slot(&spec.model_id, tier).expect("trace slot");
        let m = TierManifest::for_attn(tier).expect("attention manifest");
        let ctx = m.chain.unwrap();
        let (_, pctx) = chain_ctx(tier).expect("stage-2 context");
        let index = crate::pom::WeightIndex::build_from_gguf(&gguf, spec.model_id).unwrap();
        llama_engine::ensure_loaded(&gguf, 0).unwrap();
        let nl = llama_engine::trace_configure(&gguf, 0, TierManifest::raw_attn(tier).unwrap()).unwrap();
        assert_eq!(nl, m.n_leaves());
        let n_seq = llama_engine::seq_configure(&gguf, 0, &m.seq_layers(), ctx.n_attn, ctx.n_recur, ctx.seq_heads, m.seq_interval()).unwrap();
        eprintln!("{}: {} position leaves, {} sequence leaves ({} attention, {} recurrent layers)", spec.name, nl, n_seq, ctx.n_attn, ctx.n_recur);
        let rh: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
        let toks = prefix_tokens(&pctx, &rh);
        let notes: String = (0..300).map(|i| format!("Note {i}: the quick brown fox jumps over the lazy dog near river bank number {i}.\n")).collect();
        let very_long = format!("Summarize the following notes in one sentence.\n{notes}");
        let many: String = (0..600).map(|i| format!("Note {i}: the quick brown fox jumps over the lazy dog near river bank number {i}.\n")).collect();
        let huge = format!("Summarize the following notes in one sentence.\n{many}");
        let prompts = [
            ("short", "Explain in two sentences why the sky is blue.", 24),
            ("long", &"Summarize: the quick brown fox jumps over the lazy dog. ".repeat(12), 16),
            ("very long", &very_long, 8),
            ("huge", &huge, 8),
        ];
        for (label, question, max_tokens) in prompts {
            let (head, rest) = format_prompt_parts(spec.name, question).expect("prefix template");
            let prefix = llama_engine::PromptPrefix { tokens: &toks, head_tokens: pctx.offset, rest: &rest };
            let t0 = std::time::Instant::now();
            let g = llama_engine::generate_traced(&gguf, 0, &head, Some(prefix), max_tokens, 0, 0).unwrap();
            eprintln!("{label}: {} positions ({} prompt) in {:.2?}: {:?}", g.n_pos, g.n_prompt, t0.elapsed(), g.text);
            let record = TraceRecord::new_chain(&m, g.n_prompt, g.ubatch.clone(), g.leaves.clone(), &g.tokens).expect("complete stage-2 trace");
            let seq = SeqTrace::new(g.seq.clone().expect("sequence leaves")).expect("sequence leaves");
            assert_eq!(seq.leaves.len(), n_seq);
            let trace = ResponseTrace { record, tokens: g.tokens.clone(), seq: Some(seq) };
            let depth = |c: u64| crate::trace_seq::draw_attn(&m, &trace.record, blake3::hash(&c.to_le_bytes()).as_bytes()).map_or(0, |d| d.tree.depth());
            let counters: Vec<u64> = if label == "very long" || label == "huge" {
                let (n_deep, n_any) = if label == "huge" { (10, 4) } else { (30, 10) };
                let deep = (0..8_000u64).filter(|&c| depth(c) == 2).take(n_deep);
                deep.chain((0..8_000u64).filter(|&c| depth(c) < 2).take(n_any)).collect()
            } else {
                (0..40).collect()
            };
            eprintln!("{label}: {} seeds, {} of them with three phases", counters.len(), counters.iter().filter(|&&c| depth(c) == 2).count());
            for counter in counters {
                let seed = *blake3::hash(&counter.to_le_bytes()).as_bytes();
                let t0 = std::time::Instant::now();
                let bodies = open_pieces(&gguf, 0, &m, &pctx, &trace, &seed, &rh, [3u8; 32], &index, None).unwrap_or_else(|e| panic!("{label} seed {counter}: {e}"));
                let took = t0.elapsed();
                let sizes: Vec<usize> = bodies.iter().map(Vec::len).collect();
                let attn = bodies.iter().find(|b| keryx_verifiable_inference::opening::AttnOpening::decode(b).is_some()).expect("attention piece");
                let t1 = std::time::Instant::now();
                let phases = attention_phases(&gguf, &m, &trace, &seed, &index, attn).unwrap_or_else(|e| panic!("{label} seed {counter}: {e}"));
                let phase_sizes: Vec<usize> = phases.iter().map(Vec::len).collect();
                eprintln!("{label} seed {counter}: {} pieces verified, sizes {:?} B, replays+build {:.2?}; later attention phases {:?} B in {:.2?}", bodies.len(), sizes, took, phase_sizes, t1.elapsed());
            }
        }
    }

    /// The decision self-check of a decision model, without then with the attention rule.
    /// `KERYX_TEST_MODEL_GPU0=<gguf> cargo test --release -- --ignored decision_self_check_on_gpu --nocapture`
    #[test]
    #[ignore]
    fn decision_self_check_on_gpu() {
        use crate::llama_engine;
        std::env::set_var("GGML_CUDA_DISABLE_GRAPHS", "1");
        std::env::set_var("LLAMA_ATTN_ROT_DISABLE", "1");
        use crate::trace::{decision_ctx, TierManifest};
        let gguf = std::env::var("KERYX_TEST_MODEL_GPU0").expect("set KERYX_TEST_MODEL_GPU0");
        let spec = crate::models::spec_for_gguf(&gguf).expect("registry model");
        let tier = crate::models::pom_tier_index(&spec.model_id, u64::MAX).or_else(|| crate::models::H19_MODELS.iter().find(|(m, _)| m.model_id == spec.model_id).map(|(_, t)| *t)).expect("tiered model");
        let tier = crate::trace::slot(&spec.model_id, tier).expect("trace slot");
        let dctx = decision_ctx(tier).expect("decision model");
        llama_engine::ensure_loaded(&gguf, 0).unwrap();
        // one rule per process: KERYX_TEST_ATTN=1 for the attention rule
        let only = std::env::var("KERYX_TEST_ATTN").ok().map(|v| v == "1");
        for attention in [false, true].into_iter().filter(|a| only.is_none_or(|o| o == *a)) {
            let raw = if attention { TierManifest::raw_attn(tier) } else { TierManifest::raw_chain(tier) }.unwrap();
            llama_engine::trace_configure(&gguf, 0, raw).unwrap();
            match (attention, TierManifest::for_attn(tier)) {
                (true, Some(m)) => {
                    let c = m.chain.unwrap();
                    llama_engine::seq_configure(&gguf, 0, &m.seq_layers(), c.n_attn, c.n_recur, c.seq_heads, m.seq_interval()).unwrap();
                }
                _ => {
                    llama_engine::seq_configure(&gguf, 0, &[], 0, 0, 0, 0).unwrap();
                }
            }
            let t0 = std::time::Instant::now();
            decision_self_check(spec, &gguf, 0, tier, attention, dctx).unwrap_or_else(|e| panic!("attention {attention}: {e}"));
            eprintln!("decision self-check passed (attention {attention}) in {:.2?}", t0.elapsed());
        }
        llama_engine::unload(0);
    }

    /// Stage-2 traces of a real model open and verify as the node would, over many seeds.
    /// `KERYX_TEST_MODEL_GPU0=<gguf> cargo test --release -- --ignored stage2_openings_verify --nocapture`
    #[test]
    #[ignore]
    fn stage2_openings_verify() {
        use crate::llama_engine;
        use crate::trace::{chain_ctx, draw_chain, prefix_tokens, verify_chain_opening, ResponseTrace, TierManifest, TraceRecord};
        let gguf = std::env::var("KERYX_TEST_MODEL_GPU0").expect("set KERYX_TEST_MODEL_GPU0");
        let spec = crate::models::spec_for_gguf(&gguf).expect("registry model");
        let tier = crate::models::pom_tier_index(&spec.model_id, u64::MAX).or_else(|| crate::models::H19_MODELS.iter().find(|(m, _)| m.model_id == spec.model_id).map(|(_, t)| *t)).expect("tiered model");
        let tier = crate::trace::slot(&spec.model_id, tier).expect("trace slot");
        let m = TierManifest::for_chain(tier).expect("stage-2 manifest");
        let (ctx, pctx) = chain_ctx(tier).expect("stage-2 context");
        let index = crate::pom::WeightIndex::build_from_gguf(&gguf, spec.model_id).unwrap();
        let tier_ctx = m.tier_ctx(&index);
        llama_engine::ensure_loaded(&gguf, 0).unwrap();
        let nl = llama_engine::trace_configure(&gguf, 0, TierManifest::raw_chain(tier).unwrap()).unwrap();
        assert_eq!(nl, m.n_leaves());
        let rh: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
        let toks = prefix_tokens(&pctx, &rh);
        for (label, question, max_tokens) in [("short", "Explain in two sentences why the sky is blue.", 24), ("long", &"Summarize: the quick brown fox jumps over the lazy dog. ".repeat(40), 12)] {
            let (head, rest) = format_prompt_parts(spec.name, question).expect("prefix template");
            let prefix = llama_engine::PromptPrefix { tokens: &toks, head_tokens: pctx.offset, rest: &rest };
            let g = llama_engine::generate_traced(&gguf, 0, &head, Some(prefix), max_tokens, 0, 0).unwrap();
            eprintln!("{label}: {} positions ({} prompt): {:?}", g.n_pos, g.n_prompt, g.text);
            let record = TraceRecord::new_chain(&m, g.n_prompt, g.ubatch.clone(), g.leaves.clone(), &g.tokens).expect("complete stage-2 trace");
            let trace = ResponseTrace { record, tokens: g.tokens.clone(), seq: None };
            let (mut sizes, mut kinds) = (Vec::new(), std::collections::BTreeMap::<String, u32>::new());
            for counter in 0..32u64 {
                let seed = *blake3::hash(&counter.to_le_bytes()).as_bytes();
                let d = draw_chain(&m, &pctx, &trace.record, &seed).unwrap();
                for (p, _) in &d.points {
                    if let keryx_verifiable_inference::manifest::Chain::Product(pl) = m.entry(p.g_rank).chain {
                        *kinds.entry(format!("link{}", pl.link)).or_default() += 1;
                    }
                }
                *kinds.entry(format!("resid{:?}{}", d.resid.kind, if d.resid.layer + 1 == ctx.n_layers as u64 { "-last" } else { "" })).or_default() += 1;
                let t0 = std::time::Instant::now();
                let (body, resid) = open_chain(&gguf, 0, &m, &pctx, &trace, &seed, &rh, [3u8; 32], &index).unwrap_or_else(|e| panic!("{label} seed {counter}: {e}"));
                let took = t0.elapsed();
                verify_chain_opening(&tier_ctx, &ctx, &pctx, &trace.record, &seed, &rh, &body, &resid).unwrap_or_else(|e| panic!("{label} seed {counter}: {e}"));
                let parts = chain_parts(body.clone()).unwrap_or_else(|e| panic!("{label} seed {counter}: {e}"));
                eprintln!("{label} seed {counter}: verified, body {} B in {} piece(s), residual {} B, replay+build {:.2?}", body.len(), parts.len(), resid.len(), took);
                sizes.push(body.len().max(resid.len()));
            }
            eprintln!("{label}: max body {} B, coverage {:?}", sizes.iter().max().unwrap(), kinds);
        }

        llama_engine::unload(0);
    }

    /// The two H6 models close the reasoning block in the generation prompt, each in its own
    /// dialect — otherwise the model opens one and spends the whole token budget inside it.
    #[test]
    fn h6_models_prefill_a_closed_reasoning_block() {
        let qwen = format_prompt_by_name("qwen3.5-9b-abliterated", "hi");
        assert!(qwen.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{qwen}");

        let gemma = format_prompt_by_name("gemma-4-12b-abliterated", "hi");
        assert!(gemma.ends_with("<|turn>model\n<|channel>thought\n<channel|>"), "{gemma}");
        assert!(gemma.contains("<|turn>user\nhi<turn|>"), "{gemma}");
        // The tokenizer prepends BOS (add_bos_token), so the template must not carry one.
        assert!(!gemma.contains("<bos>"), "{gemma}");
    }

    fn write_minimal_gguf(path: &Path) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(32, 0);
        std::fs::write(path, bytes).unwrap();
        assert!(crate::gguf::is_complete_file(path));
    }

    fn test_spec(model_id: [u8; 32], dir_name: &'static str) -> ModelSpec {
        ModelSpec {
            name: "test-model",
            model_id,
            format: crate::models::ModelFormat::Gguf,
            tokenizer_cid: "",
            weight_cids: &["unused"],
            dir_name,
            min_vram_mb: 0,
            ctx_floor: 4_096,
            ctx_cap: 4_096,
        }
    }

    #[test]
    fn a_marker_certifies_only_its_own_digest() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join(".ok");
        let model_id = [0x11u8; 32];

        std::fs::write(&marker, b"").unwrap();
        assert!(!marker_certifies(&marker, &model_id), "an empty legacy marker must not certify");

        std::fs::write(&marker, hex::encode([0x22u8; 32])).unwrap();
        assert!(!marker_certifies(&marker, &model_id));

        std::fs::write(&marker, hex::encode(model_id).to_uppercase()).unwrap();
        assert!(marker_certifies(&marker, &model_id));
    }

    #[test]
    fn discovery_relocates_a_misnamed_nested_gguf() {
        let root = tempfile::tempdir().unwrap();
        let nested = root.path().join("downloads").join("Qwen-wrong-name");
        std::fs::create_dir_all(&nested).unwrap();
        let source = nested.join("weights.gguf");
        write_minimal_gguf(&source);
        let model_id = crate::integrity::unixfs_v0_digest_file(&source, |_, _| {}).unwrap();
        let spec: &'static ModelSpec = Box::leak(Box::new(test_spec(model_id, "Expected")));

        let found = discover_model_files(root.path(), &[spec]);

        let canonical = root.path().join("Expected").join("model.gguf");
        assert_eq!(found.get(&model_id), Some(&canonical));
        assert!(canonical.exists());
        assert!(!source.exists(), "the source must have been moved, not copied");
    }

    #[test]
    fn discovery_never_overwrites_an_occupied_canonical_path() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("stray.gguf");
        write_minimal_gguf(&source);
        let model_id = crate::integrity::unixfs_v0_digest_file(&source, |_, _| {}).unwrap();
        let spec: &'static ModelSpec = Box::leak(Box::new(test_spec(model_id, "Expected")));
        let canonical = root.path().join("Expected").join("model.gguf");
        std::fs::create_dir_all(canonical.parent().unwrap()).unwrap();
        std::fs::write(&canonical, b"keep me").unwrap();

        let found = discover_model_files(root.path(), &[spec]);

        assert_eq!(found.get(&model_id), Some(&source), "the stray file is used in place");
        assert_eq!(std::fs::read(&canonical).unwrap(), b"keep me");
    }

    #[test]
    fn discovery_ignores_content_no_spec_claims() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("unknown.gguf");
        write_minimal_gguf(&source);
        let spec: &'static ModelSpec = Box::leak(Box::new(test_spec([0x99u8; 32], "Expected")));

        assert!(discover_model_files(root.path(), &[spec]).is_empty());
        assert!(source.exists());
    }

    #[test]
    fn discovery_does_not_follow_symlinked_directories() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let source = outside.path().join("model.gguf");
        write_minimal_gguf(&source);
        let model_id = crate::integrity::unixfs_v0_digest_file(&source, |_, _| {}).unwrap();
        let spec: &'static ModelSpec = Box::leak(Box::new(test_spec(model_id, "Expected")));
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path(), root.path().join("link")).unwrap();

        assert!(discover_model_files(root.path(), &[spec]).is_empty());
        assert!(source.exists());
    }

    #[test]
    fn withdrawn_models_are_hidden_until_they_recover() {
        let model_id = [0xa7u8; 32];
        assert!(!model_is_unavailable(&model_id));

        mark_model_unavailable(&model_id, "test_failure");
        assert!(model_is_unavailable(&model_id));
        assert!(!is_model_ready(&model_id));
        assert!(!loaded_model_ids().contains(&model_id));

        mark_model_available(&model_id, "test_recovery");
        assert!(!model_is_unavailable(&model_id));
    }

    #[test]
    fn withdrawal_is_idempotent_per_model() {
        let model_id = [0xb3u8; 32];
        mark_model_unavailable(&model_id, "first");
        mark_model_unavailable(&model_id, "second");
        assert!(model_is_unavailable(&model_id));

        mark_model_available(&model_id, "recovered");
        mark_model_available(&model_id, "recovered_again");
        assert!(!model_is_unavailable(&model_id));

        let other = [0xc1u8; 32];
        mark_model_unavailable(&model_id, "again");
        assert!(!model_is_unavailable(&other));
    }

    #[test]
    fn a_load_failure_schedules_a_probe_and_backs_off() {
        let model_id = [0xd4u8; 32];
        mark_model_unavailable(&model_id, "llama_load_failed");
        assert_eq!(withdrawal_state(&model_id), Some((0, true)));

        schedule_next_probe(&model_id);
        schedule_next_probe(&model_id);
        assert_eq!(withdrawal_state(&model_id), Some((2, true)));
        assert_eq!(probe_backoff(0), PROBE_BACKOFF_INITIAL);
        assert_eq!(probe_backoff(1), PROBE_BACKOFF_INITIAL * 2);
        assert_eq!(probe_backoff(20), PROBE_BACKOFF_MAX);

        mark_model_available(&model_id, "generation_success");
        assert_eq!(withdrawal_state(&model_id), None);
    }

    #[test]
    fn an_integrity_withdrawal_is_never_probed() {
        let model_id = [0xe5u8; 32];
        mark_model_unavailable(&model_id, "integrity_mismatch");
        assert_eq!(withdrawal_state(&model_id), Some((0, false)));
        schedule_next_probe(&model_id);
        assert_eq!(withdrawal_state(&model_id), Some((0, false)));
        mark_model_available(&model_id, "integrity_verified");
    }

    #[test]
    fn repeated_probe_recoveries_make_the_withdrawal_permanent() {
        let model_id = [0xf6u8; 32];
        for _ in 0..MAX_PROBE_RECOVERIES {
            mark_model_unavailable(&model_id, "llama_load_oom");
            assert_eq!(withdrawal_state(&model_id), Some((0, true)));
            note_recovery(&model_id, true);
            mark_model_available(&model_id, "probe");
        }
        mark_model_unavailable(&model_id, "llama_load_oom");
        assert_eq!(withdrawal_state(&model_id), Some((0, false)));

        // A served response resets the count: the next withdrawal probes again.
        note_recovery(&model_id, false);
        mark_model_available(&model_id, "served");
        mark_model_unavailable(&model_id, "llama_load_oom");
        assert_eq!(withdrawal_state(&model_id), Some((0, true)));
        mark_model_available(&model_id, "cleanup");
    }

    #[test]
    fn a_probe_is_only_due_when_nothing_generates() {
        let model_id = [0x1au8; 32];
        unavailable_models().write().unwrap().insert(
            model_id,
            Withdrawal { reason: "llama_load_failed".into(), attempts: 0, next_probe: Some(Instant::now()) },
        );
        let guard = ServingGuard::new();
        assert_eq!(withdrawn_model_due_for_probe(), None);
        drop(guard);
        assert!(withdrawn_model_due_for_probe().is_some());
        unavailable_models().write().unwrap().remove(&model_id);
    }
}
