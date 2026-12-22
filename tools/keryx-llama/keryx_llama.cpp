// libkeryx-llama.{so,dylib} — the miner's in-process llama.cpp engine (Phase 2
// on CUDA, Phase 3b on Apple Silicon Metal).
//
// One llama.cpp instance per loaded model: it OWNS the resident GGUF copy on the inference GPU
// and exposes (a) per-tensor device pointers so the PoM walk gathers straight over the SAME VRAM
// (zero-dup — proven byte-identical to the on-disk GGUF by tools/llama_zerodup_spike on CUDA), and
// (b) text generation for OPoI. On Apple Silicon (Metal) the walk uses its own packed buffer
// (`pom_gpu_metal` Phase 3a) so the tensor-pointer contract there only feeds the future zero-dup
// Metal walk; today it just satisfies the loader-side count/name enumeration.
//
// The miner dlopens this next to its own binary; absent = inference is unavailable.
// Built by hiveos/build-keryx-llama.sh (CUDA) or hiveos/build-keryx-llama-macos.sh (Metal).
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#ifdef __APPLE__
// Metal: llama.cpp's ggml-metal backend stores quantized tensors in unified-memory MTLBuffers.
// `t->data` is a CPU-readable pointer into that unified memory (also GPU-visible on Apple Silicon
// via the shared address space), so we don't need cudaPointerGetAttributes — `is_device` is
// always 1 for tensors llama.cpp reports.
#else
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

// Windows DLLs export nothing by default — mark the ABI surface explicitly so the miner's
// GetProcAddress finds it. No-op on ELF/Mach-O (default visibility already exports).
#if defined(_WIN32)
#define KERYX_EXPORT __declspec(dllexport)
#else
#define KERYX_EXPORT
#endif

// Load failures are reported by a null return, which tells the miner nothing. Keep the reason
// (and the VRAM figures behind an OOM) for `keryx_llama_last_error`.
static thread_local std::string keryx_last_error;

static std::string keryx_cuda_diagnostics() {
#ifdef __APPLE__
    return std::string();
#else
    std::string out;
    const cudaError_t pending = cudaPeekAtLastError();
    if (pending != cudaSuccess) {
        out += std::string(" [cuda: ") + cudaGetErrorString(pending) + "]";
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        out += " [vram: " + std::to_string(free_bytes / (1024 * 1024)) + " MiB free / "
             + std::to_string(total_bytes / (1024 * 1024)) + " MiB total]";
    }
    return out;
#endif
}

static void keryx_set_error(const char* stage, const std::string& detail) {
    keryx_last_error = std::string(stage) + ": " + detail + keryx_cuda_diagnostics();
}

// Opt-in debug trace (KERYX_TRACE_DIR).
struct KeryxTrace {
    std::vector<std::string> match;
    std::vector<std::string> nodes;
    FILE* f = nullptr;
    uint64_t max_bytes = 0, written = 0, seq = 0, skipped = 0, decode = 0;
    int64_t pos0 = 0;
    std::vector<uint8_t> buf;
    const ggml_tensor* q8_dst = nullptr;
    int q8_layout = -1;
    std::vector<uint8_t> q8;
    std::vector<uint8_t> q8_ids;
};

static void keryx_trace_put(KeryxTrace* tr, const void* p, size_t n) {
    fwrite(p, 1, n, tr->f);
    tr->written += n;
}

static std::vector<std::string> keryx_split(const char* s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char* p = s; *p; ++p) {
        if (*p == ',') { if (!cur.empty()) out.push_back(cur); cur.clear(); } else cur += *p;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static bool keryx_trace_wants(const KeryxTrace* tr, const ggml_tensor* t) {
    if ((t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) || !t->src[0] || !t->src[1] || t->type != GGML_TYPE_F32
        || t->src[1]->type != GGML_TYPE_F32) return false;
    for (const auto& m : tr->match) if (std::strstr(t->src[0]->name, m.c_str())) return true;
    return false;
}

static bool keryx_trace_wants_node(const KeryxTrace* tr, const ggml_tensor* t) {
    if (t->type != GGML_TYPE_F32 || t->op == GGML_OP_MUL_MAT) return false;
    for (const auto& n : tr->nodes) if (n == t->name) return true;
    return false;
}

static void keryx_trace_node(KeryxTrace* tr, const ggml_tensor* t) {
    const size_t nb = ggml_nbytes(t);
    const size_t name_len = std::strlen(t->name);
    const char* op = ggml_op_name(t->op);
    const size_t op_len = std::strlen(op);
    if (!ggml_is_contiguous(t) || tr->written + nb + 96 + name_len + op_len > tr->max_bytes) {
        tr->skipped++;
        return;
    }
    const uint8_t kind = 7;
    const uint32_t nl = (uint32_t)name_len;
    const uint32_t ol = (uint32_t)op_len;
    keryx_trace_put(tr, &kind, 1);
    keryx_trace_put(tr, &tr->decode, 8);
    keryx_trace_put(tr, &tr->pos0, 8);
    keryx_trace_put(tr, &nl, 4);
    keryx_trace_put(tr, t->name, name_len);
    keryx_trace_put(tr, &ol, 4);
    keryx_trace_put(tr, op, op_len);
    keryx_trace_put(tr, t->ne, 4 * sizeof(int64_t));
    tr->buf.resize(nb);
    ggml_backend_tensor_get(t, tr->buf.data(), 0, nb);
    keryx_trace_put(tr, tr->buf.data(), nb);
}

static void keryx_trace_q8_flush(KeryxTrace* tr, const ggml_tensor* t) {
    if (tr->q8_dst == t && !tr->q8.empty()) {
        const uint8_t k3 = 3;
        const int32_t layout = tr->q8_layout;
        const uint64_t nb = tr->q8.size();
        keryx_trace_put(tr, &k3, 1);
        keryx_trace_put(tr, &tr->seq, 8);
        keryx_trace_put(tr, &layout, 4);
        keryx_trace_put(tr, &nb, 8);
        keryx_trace_put(tr, tr->q8.data(), tr->q8.size());
        if (!tr->q8_ids.empty()) {
            const uint8_t k5 = 5;
            const uint64_t ni = tr->q8_ids.size();
            keryx_trace_put(tr, &k5, 1);
            keryx_trace_put(tr, &tr->seq, 8);
            keryx_trace_put(tr, &ni, 8);
            keryx_trace_put(tr, tr->q8_ids.data(), tr->q8_ids.size());
        }
    }
    tr->q8_dst = nullptr;
    tr->q8.clear();
    tr->q8_ids.clear();
}

static bool keryx_trace_mmid(KeryxTrace* tr, const ggml_tensor* t) {
    const ggml_tensor* w = t->src[0];
    const ggml_tensor* x = t->src[1];
    const ggml_tensor* ids = t->src[2];
    const int64_t K = w->ne[0], M = w->ne[1], n_exp = w->ne[2];
    const int64_t ne11 = x->ne[1], ne12 = x->ne[2], n_used = ids ? ids->ne[0] : 0;
    const size_t xb = ggml_nbytes(x), yb = ggml_nbytes(t);
    const size_t name_len = std::strlen(w->name);
    const size_t ib = sizeof(int32_t) * (size_t)(n_used * ne12);
    const size_t need = 1 + 8 * 3 + 4 + name_len + 4 + 8 * 6 + xb + ib + yb;
    if (!ids || ids->type != GGML_TYPE_I32 || x->ne[0] != K || x->ne[3] != 1 || t->ne[0] != M
        || t->ne[1] != n_used || t->ne[2] != ne12 || !ggml_is_contiguous(x) || !ggml_is_contiguous(t)
        || tr->written + need > tr->max_bytes) {
        tr->skipped++;
        tr->q8_dst = nullptr;
        tr->q8.clear();
        tr->q8_ids.clear();
        return true;
    }
    const uint8_t kind = 6;
    const uint32_t nl = (uint32_t)name_len;
    const int32_t wtype = (int32_t)w->type;
    keryx_trace_put(tr, &kind, 1);
    keryx_trace_put(tr, &tr->seq, 8);
    keryx_trace_put(tr, &tr->decode, 8);
    keryx_trace_put(tr, &tr->pos0, 8);
    keryx_trace_put(tr, &nl, 4);
    keryx_trace_put(tr, w->name, name_len);
    keryx_trace_put(tr, &wtype, 4);
    const int64_t dims[6] = { K, M, n_exp, ne11, ne12, n_used };
    keryx_trace_put(tr, dims, sizeof dims);
    tr->buf.resize(std::max(std::max(xb, yb), ggml_nbytes(ids)));
    ggml_backend_tensor_get(x, tr->buf.data(), 0, xb);
    keryx_trace_put(tr, tr->buf.data(), xb);
    ggml_backend_tensor_get(ids, tr->buf.data(), 0, ggml_nbytes(ids));
    std::vector<int32_t> flat((size_t)(n_used * ne12));
    for (int64_t i1 = 0; i1 < ne12; ++i1) {
        for (int64_t i0 = 0; i0 < n_used; ++i0) {
            std::memcpy(&flat[(size_t)(i1 * n_used + i0)], tr->buf.data() + i1 * ids->nb[1] + i0 * ids->nb[0], sizeof(int32_t));
        }
    }
    keryx_trace_put(tr, flat.data(), ib);
    ggml_backend_tensor_get(t, tr->buf.data(), 0, yb);
    keryx_trace_put(tr, tr->buf.data(), yb);
    keryx_trace_q8_flush(tr, t);
    tr->seq++;
    return true;
}

static bool keryx_trace_cb(ggml_tensor* t, bool ask, void* ud) {
    auto* tr = static_cast<KeryxTrace*>(ud);
    if (ask) return keryx_trace_wants(tr, t) || keryx_trace_wants_node(tr, t);
    if (keryx_trace_wants_node(tr, t)) {
        keryx_trace_node(tr, t);
        return true;
    }
    if (!keryx_trace_wants(tr, t)) return true;
    if (t->op == GGML_OP_MUL_MAT_ID) return keryx_trace_mmid(tr, t);
    const ggml_tensor* w = t->src[0];
    const ggml_tensor* x = t->src[1];
    const int64_t K = w->ne[0], M = w->ne[1], N = x->ne[1];
    const size_t xb = ggml_nbytes(x), yb = ggml_nbytes(t);
    const size_t name_len = std::strlen(w->name);
    const size_t need = 1 + 8 * 3 + 4 + name_len + 4 + 8 * 3 + xb + yb;
    if (x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 || t->ne[0] != M || t->ne[1] != N
        || !ggml_is_contiguous(x) || !ggml_is_contiguous(t) || tr->written + need > tr->max_bytes) {
        tr->skipped++;
        return true;
    }
    const uint8_t kind = 1;
    const uint32_t nl = (uint32_t)name_len;
    const int32_t wtype = (int32_t)w->type;
    keryx_trace_put(tr, &kind, 1);
    keryx_trace_put(tr, &tr->seq, 8);
    keryx_trace_put(tr, &tr->decode, 8);
    keryx_trace_put(tr, &tr->pos0, 8);
    keryx_trace_put(tr, &nl, 4);
    keryx_trace_put(tr, w->name, name_len);
    keryx_trace_put(tr, &wtype, 4);
    keryx_trace_put(tr, &K, 8);
    keryx_trace_put(tr, &M, 8);
    keryx_trace_put(tr, &N, 8);
    tr->buf.resize(std::max(xb, yb));
    ggml_backend_tensor_get(x, tr->buf.data(), 0, xb);
    keryx_trace_put(tr, tr->buf.data(), xb);
    ggml_backend_tensor_get(t, tr->buf.data(), 0, yb);
    keryx_trace_put(tr, tr->buf.data(), yb);
    keryx_trace_q8_flush(tr, t);
    tr->seq++;
    return true;
}

#ifndef __APPLE__
// Canonical trace leaves (ggml-cuda/q8canon.cu, applied by tools/keryx-llama/patches).
extern "C" {
int  ggml_cuda_q8c_configure(int device, const void* manifest, size_t manifest_len, uint32_t max_pos);
void ggml_cuda_q8c_release(int device);
int  ggml_cuda_q8c_leaf_count(int device);
int  ggml_cuda_q8c_begin_response(int device);
int  ggml_cuda_q8c_arm_capture(int device, uint32_t pos, uint32_t leaf_x, uint32_t leaf_y);
int  ggml_cuda_q8c_read(int device, uint8_t* leaves, size_t leaves_cap, uint32_t* ubatch, size_t ubatch_cap, uint32_t* n_pos);
int  ggml_cuda_q8c_read_capture(int device, uint8_t* x, size_t x_cap, uint8_t* y, size_t y_cap, uint32_t* x_len, uint32_t* y_len);
int  ggml_cuda_q8c_arm_captures(int device, const uint32_t* pos, const uint32_t* leaf, uint32_t n, uint32_t slot_bytes);
int  ggml_cuda_q8c_arm_captures_sized(int device, const uint32_t* pos, const uint32_t* leaf, const uint32_t* size, uint32_t n);
int  ggml_cuda_q8c_arm_ranges(int device, const uint32_t* leaf, const uint32_t* lo, const uint32_t* hi, const uint32_t* size, uint32_t n);
int  ggml_cuda_q8c_read_ranges(int device, uint8_t* out, size_t out_cap, uint32_t* lens, size_t lens_cap);
int  ggml_cuda_q8c_read_captures(int device, uint8_t* out, size_t out_cap, uint32_t* lens, uint32_t n);
int  ggml_cuda_q8c_set_pos(int device, uint32_t pos, uint32_t n);
int  ggml_cuda_q8c_read_range(int device, uint32_t first, uint32_t n, uint8_t* leaves, size_t leaves_cap, uint32_t* ubatch,
                              size_t ubatch_cap);
// Sequence leaves (ggml-cuda/q8seq.cu, applied by tools/keryx-llama/patches).
int  ggml_cuda_q8s_configure(int device, const uint32_t* layers, uint32_t n, uint32_t n_attn, uint32_t n_recur,
                             uint32_t seq_heads, uint32_t interval, uint32_t max_tokens);
void ggml_cuda_q8s_release(int device);
int  ggml_cuda_q8s_begin_response(int device);
int  ggml_cuda_q8s_roots(int device, uint8_t* out, size_t out_cap, uint32_t* n_leaves);
int  ggml_cuda_q8s_arm(int device, const uint32_t* stream, const uint64_t* lo, const uint64_t* hi, uint32_t n,
                       uint32_t max_chunks);
int  ggml_cuda_q8s_read_captures(int device, uint8_t* bytes, size_t bytes_cap, uint64_t* lens, uint8_t* cvs,
                                 size_t cvs_cap, uint32_t* n_cvs, uint32_t n);
}
#endif

static void keryx_trace_batch(KeryxTrace* tr, const llama_token* toks, int n, int64_t pos0) {
    if (!tr) return;
    tr->decode++;
    tr->pos0 = pos0;
    const uint8_t kind = 2;
    const int64_t nn = n;
    keryx_trace_put(tr, &kind, 1);
    keryx_trace_put(tr, &tr->decode, 8);
    keryx_trace_put(tr, &pos0, 8);
    keryx_trace_put(tr, &nn, 8);
    keryx_trace_put(tr, toks, sizeof(llama_token) * (size_t)n);
    fflush(tr->f);
}

static KeryxTrace* keryx_trace_open(int gpu) {
    const char* dir = getenv("KERYX_TRACE_DIR");
    if (!dir || !*dir) return nullptr;
    const std::string base = std::string(dir) + "/trace-" + std::to_string((long)getpid()) + "-gpu" + std::to_string(gpu);
    FILE* f = fopen((base + ".bin").c_str(), "wb");
    if (!f) return nullptr;
    auto* tr = new KeryxTrace();
    tr->f = f;
    const char* m = getenv("KERYX_TRACE_MATCH");
    tr->match = keryx_split((m && *m) ? m : ".ffn_down.");
    const char* nd = getenv("KERYX_TRACE_NODES");
    if (nd && *nd) tr->nodes = keryx_split(nd);
    const char* mb = getenv("KERYX_TRACE_MAX_MB");
    tr->max_bytes = (uint64_t)((mb && *mb) ? std::strtoull(mb, nullptr, 10) : 1024) << 20;
    keryx_trace_put(tr, "KXTRACE1", 8);
    return tr;
}

static void keryx_trace_meta(int gpu, const char* gguf_path, const std::string& ctx_info, const KeryxTrace* tr) {
    const std::string base = std::string(getenv("KERYX_TRACE_DIR")) + "/trace-" + std::to_string((long)getpid()) + "-gpu" + std::to_string(gpu);
    FILE* f = fopen((base + ".meta").c_str(), "w");
    if (!f) return;
    std::string match, nodes;
    for (const auto& s : tr->match) match += (match.empty() ? "" : ",") + s;
    for (const auto& s : tr->nodes) nodes += (nodes.empty() ? "" : ",") + s;
    fprintf(f, "gguf=%s\nmatch=%s\nnodes=%s\n%s\n", gguf_path, match.c_str(), nodes.c_str(), ctx_info.c_str());
#ifndef __APPLE__
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) == cudaSuccess) {
        fprintf(f, "device=%s\nsm=%d%d\n", prop.name, prop.major, prop.minor);
    }
#endif
    fclose(f);
}

static void keryx_trace_close(KeryxTrace* tr) {
    if (!tr) return;
#ifdef KERYX_BENCH_Q8_TAP
    if (keryx_q8_trace == tr) {
        ggml_cuda_q8_tap = nullptr;
        keryx_q8_trace = nullptr;
    }
#endif
    if (tr->f) fclose(tr->f);
    if (tr->skipped) fprintf(stderr, "keryx trace: %llu matmul(s) skipped\n", (unsigned long long)tr->skipped);
    delete tr;
}

// Patch 0007: canonical weight layout switch and the canonical buffer the last load produced.
#ifdef __APPLE__
static thread_local bool keryx_llama_canonical_weights = false;
static thread_local void * keryx_llama_canonical_base = nullptr;
static thread_local size_t keryx_llama_canonical_bytes = 0;
#else
extern "C" { extern thread_local bool keryx_llama_canonical_weights; extern thread_local void * keryx_llama_canonical_base; extern thread_local size_t keryx_llama_canonical_bytes; }
#endif

static thread_local bool keryx_want_canonical = true;

// Whether the next load on this thread may use the canonical layout (on by default).
extern "C" KERYX_EXPORT void keryx_llama_want_canonical(int on) {
    keryx_want_canonical = on != 0;
}

struct KeryxLlama {
    void*          canon_base  = nullptr;
    size_t         canon_bytes = 0;
    llama_model*   model = nullptr;
    llama_context* ctx   = nullptr;
    llama_sampler* smpl  = nullptr;
    KeryxTrace*    trace = nullptr;
    int            gpu   = 0;
    bool           traced = false;
    bool           sequenced = false;
    std::vector<std::string> names; // canonical (byte-lexicographic) order — matches pom.rs
    std::mutex gen_lock;
    std::string ctx_info;           // "n_ctx=… kv=… flash_attn=…" for the miner log
    llama_context_params cparams{}; // parameters the context was created with at load
    std::string kv;
    bool fast_kv = true;            // single-GPU engine; false for a pipeline head
    std::string timing;             // timing report of the load and the last generation, one line per step
    bool decision = false;          // decision model: every position is an output row
    llama_token decision_marker = -1;
    std::vector<uint32_t> decision_pos;
    std::vector<float> decision_rows;
    bool decision_ok = false;
    bool full_last = false;         // last layer runs over every row
};

static void keryx_apply_full_last(KeryxLlama* h) {
    if (h->ctx) llama_set_embeddings_nextn(h->ctx, h->full_last, false);
}

static std::string keryx_ctx_info(KeryxLlama* h) {
    if (!h->ctx) return "no context";
    return "n_ctx=" + std::to_string(llama_n_ctx(h->ctx)) + " kv=" + h->kv +
           " flash_attn=" + llama_flash_attn_type_name(h->cparams.flash_attn_type) +
           " n_batch=" + std::to_string(llama_n_batch(h->ctx)) + " n_ubatch=" + std::to_string(llama_n_ubatch(h->ctx));
}

static bool keryx_has_ctx(KeryxLlama* h) {
    if (h->ctx) return true;
    keryx_set_error("context", "the engine has no context");
    return false;
}

static double keryx_ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// llama.cpp/ggml emit a large INFO-level dump on every model load (full tensor list, per-layer
// device assignment, kv-cache map, sched-reserve…). The miner's own Rust logging already covers
// what matters, so by default we install a log callback that forwards only WARN/ERROR. Set
// KERYX_LLAMA_VERBOSE=1 to restore llama.cpp's full default stderr logging (debugging).
static void keryx_llama_log_cb(enum ggml_log_level level, const char* text, void* /*ud*/) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}
static void keryx_install_log_filter() {
    static bool done = false;
    if (done) return;
    done = true;
    if (getenv("KERYX_LLAMA_VERBOSE")) return; // leave llama's default stderr logging in place
    llama_log_set(keryx_llama_log_cb, nullptr);
    ggml_log_set(keryx_llama_log_cb, nullptr);
}

// GLM-4-0414 rotates 64 of its 128 head dimensions; a GGUF missing the key rotates all of them.
static bool keryx_needs_glm4_rope_fix(const char* gguf_path) {
    gguf_init_params params = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context* g = gguf_init_from_file(gguf_path, params);
    if (!g) return false;
    bool fix = false;
    const int64_t arch = gguf_find_key(g, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING
        && std::strcmp(gguf_get_val_str(g, arch), "glm4") == 0) {
        fix = gguf_find_key(g, "glm4.rope.dimension_count") < 0;
    }
    gguf_free(g);
    return fix;
}

// Feeds the prompt in n_batch chunks: the replay must split it the same way.
// Keeps the head rows of the marker positions and of the last position of a decision prompt.
static void keryx_keep_decision_rows(KeryxLlama* h, const llama_token* toks, int i, int len, int n) {
    const int width = llama_model_n_embd_out(h->model);
    for (int j = 0; j < len && h->decision_ok; j++) {
        const int p = i + j;
        if (toks[p] != h->decision_marker && p != n - 1) continue;
        const float* row = llama_get_embeddings_ith(h->ctx, j);
        if (!row || width <= 0) {
            h->decision_ok = false;
            break;
        }
        h->decision_pos.push_back((uint32_t)p);
        h->decision_rows.insert(h->decision_rows.end(), row, row + width);
    }
}

static int keryx_feed_prompt(KeryxLlama* h, const llama_token* toks, int n) {
    const int n_batch = std::max(1, (int)llama_n_batch(h->ctx));
    h->decision_pos.clear();
    h->decision_rows.clear();
    h->decision_ok = h->decision;
    for (int i = 0; i < n; i += n_batch) {
        llama_batch batch = llama_batch_get_one(const_cast<llama_token*>(toks) + i, std::min(n_batch, n - i));
        keryx_trace_batch(h->trace, toks + i, std::min(n_batch, n - i), i);
        const int rc = llama_decode(h->ctx, batch);
        if (rc != 0) {
            keryx_set_error("decode", "llama_decode failed while reading the prompt (" + std::to_string(rc) + ")");
            return -3;
        }
        if (h->decision) keryx_keep_decision_rows(h, toks, i, std::min(n_batch, n - i), n);
    }
    return 0;
}

// Whether the model answers decisions by a pointer head (`<arch>.decision.type` = kev). Other
// decision types read output-head logits and run as a plain model.
static bool keryx_is_decision_model(const llama_model* model) {
    char arch[64] = {0};
    char v[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) return false;
    if (llama_model_meta_val_str(model, (std::string(arch) + ".decision.type").c_str(), v, sizeof(v)) < 0) return false;
    return std::string(v) == "kev";
}

// Token fed as padding: a newline, else the end-of-sequence token.
static llama_token keryx_pad_token(const llama_vocab* vocab) {
    llama_token t[4];
    const int k = llama_tokenize(vocab, "\n", 1, t, 4, false, false);
    return k >= 1 ? t[0] : llama_vocab_eos(vocab);
}

// Starts a fresh trace for the next response when tracing is configured. Returns 0 on success.
static int keryx_trace_reset(KeryxLlama* h) {
#ifdef __APPLE__
    (void)h;
    return 0;
#else
    if (h->sequenced && ggml_cuda_q8s_begin_response(h->gpu) != 0) return -1;
    return h->traced ? ggml_cuda_q8c_begin_response(h->gpu) : 0;
#endif
}

extern "C" {

// ABI version — the miner refuses to use a mismatched .so.
static llama_sampler* keryx_make_sampler(const llama_model* model) {
    // User-facing sampling (DRY -> temperature 0.7 / top_p 0.9); the text is not
    // consensus-relevant. DRY only acts on a passage repeated verbatim past 64 tokens:
    // a shorter bound or a flat repeat penalty corrupts figures, tables and code.
    static const char* dry_breakers[] = { "\n", ":", "\"", "*" };
    llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_dry(
        llama_model_get_vocab(model),
        0.8f, 1.75f, 64, -1, dry_breakers, sizeof(dry_breakers) / sizeof(dry_breakers[0])));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(42));
    return smpl;
}

KERYX_EXPORT int keryx_llama_abi() { return 16; }

KERYX_EXPORT int keryx_llama_set_full_last(KeryxLlama* h, int on) {
    if (!h) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    h->full_last = on != 0;
    keryx_apply_full_last(h);
    return 0;
}

// Reason for the last failed call on this thread; empty when none. Valid until the next call.
KERYX_EXPORT const char* keryx_llama_last_error() { return keryx_last_error.c_str(); }


// Path of `name` in the directory of `path` when that file exists, else empty.
static std::string keryx_sibling(const char* path, const char* name) {
    std::string p(path);
    const size_t slash = p.find_last_of("/\\");
    const std::string sib = (slash == std::string::npos ? std::string() : p.substr(0, slash + 1)) + name;
    FILE* f = std::fopen(sib.c_str(), "rb");
    if (!f) {
        return std::string();
    }
    std::fclose(f);
    return sib;
}

// `fast_kv`: 8-bit KV cache with flash attention.
static KeryxLlama* keryx_load_with(const char* gguf_path, int gpu, int n_ctx, llama_model_params mp, bool fast_kv) {
    const auto t_model = std::chrono::steady_clock::now();
    llama_model_kv_override overrides[2] = {};
    if (keryx_needs_glm4_rope_fix(gguf_path)) {
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::strncpy(overrides[0].key, "glm4.rope.dimension_count", sizeof(overrides[0].key) - 1);
        overrides[0].val_i64 = 64;
        mp.kv_overrides = overrides;
    }
    {
        // On by default; KERYX_CANONICAL_WEIGHTS=0 keeps llama's own layout.
        const char* cw = std::getenv("KERYX_CANONICAL_WEIGHTS");
        keryx_llama_canonical_weights = fast_kv && keryx_want_canonical && !(cw && cw[0] == '0');
        keryx_llama_canonical_base = nullptr;
        keryx_llama_canonical_bytes = 0;
    }
    // n-gram tables kept beside the model load with it, as a per-layer embedding shard
    const std::string table = keryx_sibling(gguf_path, "engram.gguf");
    llama_model* model = nullptr;
    if (!table.empty()) {
        const char* paths[2] = { gguf_path, table.c_str() };
        model = llama_model_load_from_splits(paths, 2, mp);
    } else {
        model = llama_model_load_from_file(gguf_path, mp);
    }
    void* const canon_base = keryx_llama_canonical_base;
    const size_t canon_bytes = keryx_llama_canonical_bytes;
    keryx_llama_canonical_weights = false;
    if (!model) {
        keryx_set_error("model", std::string("llama_model_load_from_file failed for ") + gguf_path);
        return nullptr;
    }
    const double model_ms = keryx_ms_since(t_model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx > 0 ? n_ctx : 4096;
    const bool decision = keryx_is_decision_model(model);
    if (decision) {
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }
    const char* kv = "f16";
    if (fast_kv) {
        // The logical batch bounds one decode call; the physical one bounds the compute buffers,
        // which grow with it and not with the context.
        cp.n_batch = std::min(2048u, cp.n_ctx);
        cp.n_ubatch = std::min(512u, cp.n_batch);
        // The cache is cleared before every request, so sliding-window layers only need their window.
        cp.swa_full = false;
        // 8-bit KV cache with flash attention: half the per-token VRAM of f16. Falls back to the
        // default cache for an architecture the fast path cannot serve.
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        kv = "q8_0";
    } else {
        cp.n_batch = std::min(cp.n_batch, cp.n_ctx);
        cp.n_ubatch = std::min(cp.n_ubatch, std::max(1u, cp.n_ctx / 4));
    }
    KeryxTrace* trace = fast_kv ? keryx_trace_open(gpu) : nullptr;
    if (trace) {
        cp.cb_eval = keryx_trace_cb;
        cp.cb_eval_user_data = trace;
#ifdef KERYX_BENCH_Q8_TAP
        keryx_q8_trace = trace;
        ggml_cuda_q8_tap = keryx_q8_tap;
#endif
    }
    const auto t_ctx = std::chrono::steady_clock::now();
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx && fast_kv) {
        // An MLA cache holds no V rows, but its value length still has to divide a quantized V type.
        cp.type_v = GGML_TYPE_F16;
        kv = "q8_0/f16";
        ctx = llama_init_from_model(model, cp);
    }
    if (!ctx) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        kv = "f16";
        ctx = llama_init_from_model(model, cp);
    }
    if (!ctx) {
        keryx_set_error("context", "llama_init_from_model failed");
        keryx_trace_close(trace);
        llama_model_free(model);
        return nullptr;
    }

    llama_sampler* smpl = keryx_make_sampler(model);

    auto* h = new KeryxLlama();
    h->model = model; h->ctx = ctx; h->smpl = smpl; h->trace = trace; h->gpu = gpu;
    h->canon_base = canon_base; h->canon_bytes = canon_bytes;
    h->cparams = cp; h->kv = kv; h->fast_kv = fast_kv;
    h->decision = decision;
    if (decision) {
        llama_token t[4];
        const int k = llama_tokenize(llama_model_get_vocab(model), "<|box_end|>", 11, t, 4, false, true);
        h->decision_marker = k == 1 ? t[0] : -1;
        h->decision = k == 1;
    }
    h->ctx_info = keryx_ctx_info(h);
    if (trace) keryx_trace_meta(gpu, gguf_path, h->ctx_info, trace);
    for (auto& p : model->tensors_by_name) h->names.push_back(p.first);
    std::sort(h->names.begin(), h->names.end());
    char buf[128];
    snprintf(buf, sizeof(buf), "load model %.0f ms, context %.0f ms\n", model_ms, keryx_ms_since(t_ctx));
    h->timing += buf;
    return h;
}

KERYX_EXPORT KeryxLlama* keryx_llama_load(const char* gguf_path, int gpu, int n_ctx) {
    keryx_last_error.clear();
    keryx_install_log_filter();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode   = LLAMA_SPLIT_MODE_NONE; // ONE GPU — never layer-split across mining cards
    mp.main_gpu     = gpu;
    mp.load_mode    = LLAMA_LOAD_MODE_MMAP;
    return keryx_load_with(gguf_path, gpu, n_ctx, mp, true);
}

KERYX_EXPORT size_t keryx_llama_tensor_count(KeryxLlama* h) { return h ? h->names.size() : 0; }
// Device address and byte length of the model's canonical weight stream, 0 when the weights were
// allocated the ordinary way. Holes (tensors kept elsewhere) are zero until filled.
KERYX_EXPORT size_t keryx_llama_canonical_blob(KeryxLlama* h, void** base) {
    if (!h || !base) return 0;
    *base = h->canon_base;
    return h->canon_base ? h->canon_bytes : 0;
}

// Replaces the context with one of `n_ctx` tokens (the load size when <= 0); the model and its
// weights stay. Returns the context size, or -1 with no context left.
KERYX_EXPORT int keryx_llama_context_acquire(KeryxLlama* h, int n_ctx) {
    if (!h) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    llama_context_params cp = h->cparams;
    if (n_ctx > 0) cp.n_ctx = (uint32_t)n_ctx;
    if (h->fast_kv) {
        cp.n_batch = std::min(2048u, cp.n_ctx);
        cp.n_ubatch = std::min(512u, cp.n_batch);
    } else {
        cp.n_batch = std::min(cp.n_batch, cp.n_ctx);
        cp.n_ubatch = std::min(cp.n_ubatch, std::max(1u, cp.n_ctx / 4));
    }
    if (h->ctx && llama_n_ctx(h->ctx) == cp.n_ctx) return (int)cp.n_ctx;
    if (h->ctx) {
        llama_free(h->ctx);
        h->ctx = nullptr;
    }
    h->ctx = llama_init_from_model(h->model, cp);
    h->ctx_info = keryx_ctx_info(h);
    if (!h->ctx) {
        keryx_set_error("context", "llama_init_from_model failed for a " + std::to_string(cp.n_ctx) + "-token context");
        return -1;
    }
    keryx_apply_full_last(h);
    return (int)llama_n_ctx(h->ctx);
}

// Frees the context (KV cache and compute buffers); the model and its weights stay.
KERYX_EXPORT void keryx_llama_context_release(KeryxLlama* h) {
    if (!h) return;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (h->ctx) llama_free(h->ctx);
    h->ctx = nullptr;
    h->ctx_info = keryx_ctx_info(h);
}

// Context parameters the engine ended up with, for the miner log.
KERYX_EXPORT const char* keryx_llama_context_info(KeryxLlama* h) { return h ? h->ctx_info.c_str() : ""; }

// Tensor i in CANONICAL order. *is_device = the data pointer is CUDA device memory (walkable
// in-place); 0 = host memory (the caller uploads its own device copy for the walk).
KERYX_EXPORT bool keryx_llama_tensor_info(KeryxLlama* h, size_t i, const char** name, void** data,
                                          size_t* nbytes, int* is_device) {
    if (!h || i >= h->names.size()) return false;
    const ggml_tensor* t = h->model->get_tensor(h->names[i].c_str());
    if (!t || !t->data) return false;
    *name = h->names[i].c_str();
    *data = t->data;
    *nbytes = ggml_nbytes(t);
#ifdef __APPLE__
    // Metal / Apple Silicon unified memory: tensor bytes are in an MTLBuffer that's both CPU- and
    // GPU-visible via the same address. The Metal PoM walk (Phase 3a) doesn't consume `data` for
    // its own gather (it pre-packs from GGUF), so the semantic here is "there's a live pointer
    // to the tensor bytes for anyone who wants to check byte-exactness against GGUF".
    *is_device = 1;
#else
    cudaPointerAttributes attr{};
    cudaPointerGetAttributes(&attr, t->data);
    *is_device = attr.type == cudaMemoryTypeDevice ? 1 : 0;
#endif
    return true;
}

// Generate up to max_tokens; writes UTF-8 into out (cap bytes, NUL-terminated). Returns written
// length, or -1 on error. Serialized — one generation at a time (OPoI challenges are rare).
// CUDA ordinal owning tensor i's bytes, or -1 (host memory, unified memory, unknown, or a
// context in error). The walk gathers over these pointers, so it must launch on this device.
KERYX_EXPORT int keryx_llama_tensor_device(KeryxLlama* h, size_t i) {
#ifdef __APPLE__
    (void)h; (void)i;
    return -1;
#else
    if (!h || i >= h->names.size()) return -1;
    const ggml_tensor* t = h->model->get_tensor(h->names[i].c_str());
    if (!t || !t->data) return -1;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, t->data) != cudaSuccess) return -1;
    return attr.type == cudaMemoryTypeDevice ? attr.device : -1;
#endif
}

// Returns the bytes written, or -1 (arguments / tokenizer), -2 (prompt longer than the context,
// detail in keryx_llama_last_error), -3 (prompt decode failed). The prompt is fed in batches of
// at most n_batch tokens; generation stops when the context is full.
KERYX_EXPORT int keryx_llama_generate(KeryxLlama* h, const char* prompt, int max_tokens, char* out, int cap) {
    if (!h || !prompt || !out || cap < 2) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (!keryx_has_ctx(h)) return -2;
    const llama_vocab* vocab = llama_model_get_vocab(h->model);

    std::vector<llama_token> toks(strlen(prompt) + 16);
    int n = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt), toks.data(), (int32_t)toks.size(), true, true);
    if (n <= 0) return -1;
    toks.resize(n);

    const int n_ctx = (int)llama_n_ctx(h->ctx);
    if (n > n_ctx - 16) {
        keryx_set_error("prompt", std::to_string(n) + " prompt tokens do not fit the " + std::to_string(n_ctx) + "-token context");
        return -2;
    }

    llama_memory_clear(llama_get_memory(h->ctx), true);
    // Penalty history must not carry over from earlier requests.
    llama_sampler_reset(h->smpl);
    keryx_trace_reset(h);
    // Deadline checked between tokens only.
    long deadline_ms = 0;
    if (const char* d = getenv("KERYX_LLAMA_GEN_DEADLINE_MS")) deadline_ms = atol(d);

    // Keep the load lines, drop the previous generation's report.
    const size_t load_end = h->timing.find("prompt ");
    if (load_end != std::string::npos) h->timing.erase(load_end);
    char line[256];
    snprintf(line, sizeof(line), "prompt %d tokens, max %d\n", n, max_tokens);
    h->timing += line;
    std::vector<double> step_ms;

    const auto t0 = std::chrono::steady_clock::now();
    if (keryx_feed_prompt(h, toks.data(), n) != 0) {
        h->timing += keryx_last_error + "\n";
        return -3;
    }
    const double prefill_ms = keryx_ms_since(t0);
    snprintf(line, sizeof(line), "prefill %.0f ms\n", prefill_ms);
    h->timing += line;

    int written = 0;
    int tokens = 0;
    for (int i = 0; i < max_tokens; i++) {
        llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
        tokens++;
        if (llama_vocab_is_eog(vocab, tok)) break;
        char piece[256];
        int pn = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (pn < 0) break;
        if (written + pn >= cap - 1) break;
        memcpy(out + written, piece, pn);
        written += pn;
        if (deadline_ms > 0) {
            const long elapsed = (long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed > deadline_ms) {
                keryx_last_error = "generation deadline exceeded after " + std::to_string(tokens) + " tokens";
                snprintf(line, sizeof(line), "deadline after %d tokens\n", tokens);
                h->timing += line;
                return -1;
            }
        }
        llama_batch batch = llama_batch_get_one(&tok, 1);
        keryx_trace_batch(h->trace, &tok, 1, n + i);
        const auto t_step = std::chrono::steady_clock::now();
        const int rc = llama_decode(h->ctx, batch);
        const double ms = keryx_ms_since(t_step);
        step_ms.push_back(ms);
        snprintf(line, sizeof(line), "tok %d %.0f ms\n", tokens, ms);
        h->timing += line;
        if (rc < 0) {
            keryx_last_error = "llama_decode failed (" + std::to_string(rc) + ")";
            h->timing += keryx_last_error + "\n";
            return -1;
        }
        if (rc != 0) break; // context full
    }
    const double total_ms = keryx_ms_since(t0);
    if (!step_ms.empty()) {
        std::vector<double> sorted = step_ms;
        std::sort(sorted.begin(), sorted.end());
        double sum = 0.0;
        for (double v : sorted) sum += v;
        snprintf(line, sizeof(line), "summary %d tokens %d bytes in %.0f ms: prefill %.0f ms, per token mean %.0f median %.0f min %.0f max %.0f ms\n",
                 tokens, written, total_ms, prefill_ms, sum / sorted.size(), sorted[sorted.size() / 2], sorted.front(), sorted.back());
    } else {
        snprintf(line, sizeof(line), "summary %d tokens %d bytes in %.0f ms: prefill %.0f ms\n", tokens, written, total_ms, prefill_ms);
    }
    h->timing += line;
    out[written] = 0;
    return written;
}

// Timing report of the load and the last generation on `h`: one line per step, see the miner log.
KERYX_EXPORT const char* keryx_llama_last_trace(KeryxLlama* h) { return h ? h->timing.c_str() : ""; }

// Like keryx_llama_generate, and records every token fed to the model (prompt, then each decoded
// token) in `tokens`: that sequence replays the response. Generation stops when `tokens` is full.
// The prompt is padded to `min_prompt` tokens, and padding positions are decoded after the answer
// until `answer bytes / answer_bytes_per_position` (at most `max_tokens`) have been generated.
// With `n_prefix > 0`, the fed prompt is `prompt` tokenized alone (it must give `head_tokens`
// tokens, else -8), then the `prefix` token ids, then `rest` tokenized without special tokens.
KERYX_EXPORT int keryx_llama_generate_traced(KeryxLlama* h, const char* prompt, const int32_t* prefix, int n_prefix,
                                             int head_tokens, const char* rest, int max_tokens, char* out, int cap,
                                             int32_t* tokens, int tokens_cap, int* n_prompt_out, int* n_fed_out,
                                             int min_prompt, int answer_bytes_per_position) {
    if (!h || !prompt || !out || cap < 2 || !tokens || tokens_cap < 1 || !n_prompt_out || !n_fed_out) return -1;
    if (n_prefix > 0 && (!prefix || !rest)) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (!keryx_has_ctx(h)) return -2;
    const llama_vocab* vocab = llama_model_get_vocab(h->model);

    std::vector<llama_token> toks(strlen(prompt) + 16);
    int n = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt), toks.data(), (int32_t)toks.size(), true, true);
    if (n <= 0) return -1;
    toks.resize(n);
    if (n_prefix > 0) {
        if (n != head_tokens) {
            keryx_set_error("prefix", "the prompt head tokenizes to " + std::to_string(n) + " tokens, " +
                                      std::to_string(head_tokens) + " expected");
            return -8;
        }
        const int n_vocab = llama_vocab_n_tokens(vocab);
        for (int i = 0; i < n_prefix; i++) {
            if (prefix[i] < 0 || prefix[i] >= n_vocab) {
                keryx_set_error("prefix", "prefix token out of the vocabulary");
                return -1;
            }
            toks.push_back((llama_token)prefix[i]);
        }
        std::vector<llama_token> rt(strlen(rest) + 16);
        const int nr = llama_tokenize(vocab, rest, (int32_t)strlen(rest), rt.data(), (int32_t)rt.size(), false, true);
        if (nr < 0) return -1;
        toks.insert(toks.end(), rt.begin(), rt.begin() + nr);
        n = (int)toks.size();
    }
    const llama_token pad = keryx_pad_token(vocab);
    if (min_prompt > n) {
        toks.resize((size_t)min_prompt, pad);
        n = min_prompt;
    }

    const int n_ctx = (int)llama_n_ctx(h->ctx);
    if (n > n_ctx - 16) {
        keryx_set_error("prompt", std::to_string(n) + " prompt tokens do not fit the " + std::to_string(n_ctx) + "-token context");
        return -2;
    }
    if (n > tokens_cap) {
        keryx_set_error("prompt", "token buffer too small for the prompt");
        return -1;
    }

    llama_memory_clear(llama_get_memory(h->ctx), true);
    llama_sampler_reset(h->smpl);
    if (keryx_trace_reset(h) != 0) {
        keryx_set_error("trace", "the trace could not be reset");
        return -5;
    }
    memcpy(tokens, toks.data(), (size_t)n * sizeof(int32_t));
    int fed = n;
    if (keryx_feed_prompt(h, toks.data(), n) != 0) return -3;
    int written = 0;
    for (int i = 0; i < max_tokens; i++) {
        llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char piece[256];
        int pn = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (pn < 0) break;
        if (written + pn >= cap - 1) break;
        memcpy(out + written, piece, pn);
        written += pn;
        if (fed >= tokens_cap) break;
        tokens[fed++] = tok;
        llama_batch batch = llama_batch_get_one(&tok, 1);
        keryx_trace_batch(h->trace, &tok, 1, fed - 1);
        if (llama_decode(h->ctx, batch) != 0) break;
    }
    if (answer_bytes_per_position > 0) {
        const int need = std::min(written / answer_bytes_per_position, max_tokens);
        while (fed - n < need && fed < tokens_cap && fed < n_ctx - 1) {
            llama_token tok = pad;
            tokens[fed++] = tok;
            llama_batch batch = llama_batch_get_one(&tok, 1);
            keryx_trace_batch(h->trace, &tok, 1, fed - 1);
            if (llama_decode(h->ctx, batch) != 0) break;
        }
    }
    out[written] = 0;
    *n_prompt_out = n;
    *n_fed_out = fed;
    return written;
}

// Token ids of `text` (no BOS), special tokens parsed when `parse_special`. Returns the count, or
// -1 (arguments), -6 (buffer).
KERYX_EXPORT int keryx_llama_tokenize(KeryxLlama* h, const char* text, int len, int parse_special, int32_t* out, int cap) {
    if (!h || !text || len < 0 || !out) return -1;
    const int n = llama_tokenize(llama_model_get_vocab(h->model), text, len, out, cap, false, parse_special != 0);
    return n < 0 ? -6 : n;
}

// Decision-head rows of the last prompt fed to a decision model: the marker positions, then the
// last position. Returns the row width, -1 (arguments or not a decision model), -6 (buffers).
KERYX_EXPORT int keryx_llama_decision_rows(KeryxLlama* h, uint32_t* positions, int pos_cap, float* rows, size_t rows_cap, int* n_rows) {
    if (!h || !n_rows) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (!h->decision || !h->decision_ok) return -1;
    const int width = llama_model_n_embd_out(h->model);
    const int n = (int)h->decision_pos.size();
    *n_rows = n;
    if (!positions || !rows || n > pos_cap || h->decision_rows.size() > rows_cap) return -6;
    memcpy(positions, h->decision_pos.data(), (size_t)n * sizeof(uint32_t));
    memcpy(rows, h->decision_rows.data(), h->decision_rows.size() * sizeof(float));
    return width;
}

// Logits of tokens `ids` at the last position of the last prompt fed to a plain model. Returns 0,
// -1 (arguments or a pointer-head model), -6 (no logits).
KERYX_EXPORT int keryx_llama_last_logits(KeryxLlama* h, const int32_t* ids, int n, float* out) {
    if (!h || !ids || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (!keryx_has_ctx(h) || h->decision) return -1;
    const float* l = llama_get_logits_ith(h->ctx, -1);
    if (!l) return -6;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(h->model));
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= n_vocab) return -1;
        out[i] = l[ids[i]];
    }
    return 0;
}

// Traced evaluation of `tokens` as a prompt with nothing generated; the trace is read with
// keryx_llama_trace_read. Returns 0 on success, -1 (arguments), -2 (context), -3 (decode),
// -5 (trace).
KERYX_EXPORT int keryx_llama_trace_tokens(KeryxLlama* h, const int32_t* tokens, int n_tokens) {
#ifdef __APPLE__
    (void)h; (void)tokens; (void)n_tokens;
    return -1;
#else
    if (!h || !h->traced || !tokens || n_tokens <= 0) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (!keryx_has_ctx(h)) return -2;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(h->model));
    for (int i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab) return -1;
    }
    if (n_tokens > (int)llama_n_ctx(h->ctx)) return -2;
    llama_memory_clear(llama_get_memory(h->ctx), true);
    llama_sampler_reset(h->smpl);
    if (keryx_trace_reset(h) != 0) return -5;
    return keryx_feed_prompt(h, tokens, n_tokens);
#endif
}

#ifndef __APPLE__
// Manifest each GPU's trace was last configured with by a range, empty when none.
static std::mutex keryx_range_cfg_mu;
static std::string keryx_range_cfg[16];
#endif

// Enables the canonical trace on the engine's GPU for the model described by `manifest`
// (`max_pos` positions per response; the context size when 0). Returns 0 on success.
KERYX_EXPORT int keryx_llama_trace_configure(KeryxLlama* h, const void* manifest, size_t manifest_len, int max_pos) {
#ifdef __APPLE__
    (void)h; (void)manifest; (void)manifest_len; (void)max_pos;
    return -1;
#else
    if (!h || !manifest) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (max_pos <= 0 && !keryx_has_ctx(h)) return -2;
    const uint32_t mp = max_pos > 0 ? (uint32_t)max_pos : (uint32_t)llama_n_ctx(h->ctx);
    const int rc = ggml_cuda_q8c_configure(h->gpu, manifest, manifest_len, mp);
    if (h->gpu >= 0 && h->gpu < 16) {
        std::lock_guard<std::mutex> cl(keryx_range_cfg_mu);
        keryx_range_cfg[h->gpu].clear();
    }
    h->traced = rc == 0;
    if (rc != 0) keryx_set_error("trace", "trace configuration failed (" + std::to_string(rc) + ")");
    return rc;
#endif
}

// Leaves per traced position, or -1 when the trace is not configured.
KERYX_EXPORT int keryx_llama_trace_leaf_count(KeryxLlama* h) {
#ifdef __APPLE__
    (void)h;
    return -1;
#else
    return h && h->traced ? ggml_cuda_q8c_leaf_count(h->gpu) : -1;
#endif
}

// Leaves (n_pos × leaf_count × 32 bytes) and ubatch sizes of the last traced run. Returns 0 on
// success; `n_pos` is set even when the buffers are null, to size them.
KERYX_EXPORT int keryx_llama_trace_read(KeryxLlama* h, uint8_t* leaves, size_t leaves_cap, uint32_t* ubatch,
                                        size_t ubatch_cap, uint32_t* n_pos) {
#ifdef __APPLE__
    (void)h; (void)leaves; (void)leaves_cap; (void)ubatch; (void)ubatch_cap; (void)n_pos;
    return -1;
#else
    if (!h || !h->traced) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    return ggml_cuda_q8c_read(h->gpu, leaves, leaves_cap, ubatch, ubatch_cap, n_pos);
#endif
}

#ifndef __APPLE__
// Feeds `tokens` up to position `pos` with the batching of the original run. The caller holds
// `gen_lock` and has armed the captures.
static int keryx_replay_to(KeryxLlama* h, const int32_t* tokens, int n_prompt, uint32_t pos) {
    const int n_batch = std::max(1, (int)llama_n_batch(h->ctx));
    llama_token* toks = const_cast<llama_token*>(tokens);
    // The prompt is fed in the same n_batch chunks as the original run, up to the chunk holding `pos`.
    const int prompt_end = pos < (uint32_t)n_prompt ? std::min(n_prompt, ((int)pos / n_batch + 1) * n_batch) : n_prompt;
    for (int i = 0; i < prompt_end; i += n_batch) {
        llama_batch batch = llama_batch_get_one(toks + i, std::min(n_batch, prompt_end - i));
        if (llama_decode(h->ctx, batch) != 0) return -3;
    }
    for (int i = n_prompt; pos >= (uint32_t)n_prompt && i <= (int)pos; i++) {
        llama_batch batch = llama_batch_get_one(toks + i, 1);
        if (llama_decode(h->ctx, batch) != 0) return -3;
    }
    return 0;
}

static int keryx_replay_begin(KeryxLlama* h, int n_tokens) {
    if (!keryx_has_ctx(h)) return -2;
    if (n_tokens > (int)llama_n_ctx(h->ctx)) return -2;
    llama_memory_clear(llama_get_memory(h->ctx), true);
    llama_sampler_reset(h->smpl);
    if (h->sequenced && ggml_cuda_q8s_begin_response(h->gpu) != 0) return -5;
    return ggml_cuda_q8c_begin_response(h->gpu) != 0 ? -5 : 0;
}
#endif

// Replays the fed token sequence of a traced response up to position `pos` with the same batching
// and copies the bytes of leaves `leaf_x` and `leaf_y` at that position. Returns 0 on success,
// -1 (arguments), -2 (context), -3 (decode), -5 (trace), -6 (buffers), -7 (nothing captured).
KERYX_EXPORT int keryx_llama_replay(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt, uint32_t pos,
                                    uint32_t leaf_x, uint32_t leaf_y, uint8_t* x, size_t x_cap, uint8_t* y, size_t y_cap,
                                    uint32_t* x_len, uint32_t* y_len) {
#ifdef __APPLE__
    (void)h; (void)tokens; (void)n_tokens; (void)n_prompt; (void)pos; (void)leaf_x; (void)leaf_y;
    (void)x; (void)x_cap; (void)y; (void)y_cap; (void)x_len; (void)y_len;
    return -1;
#else
    if (!h || !h->traced || !tokens || n_prompt <= 0 || n_tokens < n_prompt || pos >= (uint32_t)n_tokens ||
        !x || !y || !x_len || !y_len) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    int rc = keryx_replay_begin(h, n_tokens);
    if (rc != 0) return rc;
    if (ggml_cuda_q8c_arm_capture(h->gpu, pos, leaf_x, leaf_y) != 0) return -5;
    rc = keryx_replay_to(h, tokens, n_prompt, pos);
    if (rc != 0) return rc;
    return ggml_cuda_q8c_read_capture(h->gpu, x, x_cap, y, y_cap, x_len, y_len);
#endif
}

// Replays a traced response up to the last of `n` positions and copies leaf `leaf[k]` at
// position `pos[k]` into `out + k * slot_bytes`, its length into `lens[k]`. Same return codes as
// keryx_llama_replay.
KERYX_EXPORT int keryx_llama_replay_multi(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt,
                                          const uint32_t* pos, const uint32_t* leaf, uint32_t n, uint32_t slot_bytes,
                                          uint8_t* out, size_t out_cap, uint32_t* lens) {
#ifdef __APPLE__
    (void)h; (void)tokens; (void)n_tokens; (void)n_prompt; (void)pos; (void)leaf; (void)n; (void)slot_bytes;
    (void)out; (void)out_cap; (void)lens;
    return -1;
#else
    if (!h || !h->traced || !tokens || n_prompt <= 0 || n_tokens < n_prompt || !pos || !leaf || n == 0 || !out || !lens) return -1;
    uint32_t last = 0;
    for (uint32_t k = 0; k < n; k++) {
        if (pos[k] >= (uint32_t)n_tokens) return -1;
        last = std::max(last, pos[k]);
    }
    std::lock_guard<std::mutex> g(h->gen_lock);
    int rc = keryx_replay_begin(h, n_tokens);
    if (rc != 0) return rc;
    if (ggml_cuda_q8c_arm_captures(h->gpu, pos, leaf, n, slot_bytes) != 0) return -5;
    rc = keryx_replay_to(h, tokens, n_prompt, last);
    if (rc != 0) return rc;
    return ggml_cuda_q8c_read_captures(h->gpu, out, out_cap, lens, n);
#endif
}

// Enables the sequence leaves on the engine's GPU: `layers` holds `n` rows of (layer, kind, slot,
// heads, head_dim), `interval` positions between recurrent state checkpoints; `n` = 0 disables
// them. Returns 0 on success.
KERYX_EXPORT int keryx_llama_seq_configure(KeryxLlama* h, const uint32_t* layers, uint32_t n, uint32_t n_attn,
                                           uint32_t n_recur, uint32_t seq_heads, uint32_t interval) {
#ifdef __APPLE__
    (void)h; (void)layers; (void)n; (void)n_attn; (void)n_recur; (void)seq_heads; (void)interval;
    return -1;
#else
    if (!h || (n > 0 && !layers)) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (n == 0) {
        if (h->sequenced) ggml_cuda_q8s_release(h->gpu);
        h->sequenced = false;
        return 0;
    }
    if (!keryx_has_ctx(h)) return -2;
    const int rc = ggml_cuda_q8s_configure(h->gpu, layers, n, n_attn, n_recur, seq_heads, interval, llama_n_ubatch(h->ctx));
    h->sequenced = rc == 0;
    if (rc != 0) keryx_set_error("trace", "sequence leaf configuration failed (" + std::to_string(rc) + ")");
    return rc;
#endif
}

// Sequence leaf hashes of the last traced run (`n_leaves` × 32 bytes). Returns 0 on success.
KERYX_EXPORT int keryx_llama_seq_roots(KeryxLlama* h, uint8_t* out, size_t out_cap, uint32_t* n_leaves) {
#ifdef __APPLE__
    (void)h; (void)out; (void)out_cap; (void)n_leaves;
    return -1;
#else
    if (!h || !h->sequenced || !out || !n_leaves) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    return ggml_cuda_q8s_roots(h->gpu, out, out_cap, n_leaves);
#endif
}

// Replays a traced response to its end and copies bytes `[lo[k], hi[k])` of sequence leaf
// `stream[k]` end to end into `bytes` (`lens[k]` each), with the chunk chaining values of each leaf
// (`n_cvs[k]` × 32 bytes) into `cvs`. Same return codes as keryx_llama_replay.
KERYX_EXPORT int keryx_llama_seq_replay(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt,
                                        const uint32_t* stream, const uint64_t* lo, const uint64_t* hi, uint32_t n,
                                        uint32_t max_chunks, uint8_t* bytes, size_t bytes_cap, uint64_t* lens,
                                        uint8_t* cvs, size_t cvs_cap, uint32_t* n_cvs) {
#ifdef __APPLE__
    (void)h; (void)tokens; (void)n_tokens; (void)n_prompt; (void)stream; (void)lo; (void)hi; (void)n; (void)max_chunks;
    (void)bytes; (void)bytes_cap; (void)lens; (void)cvs; (void)cvs_cap; (void)n_cvs;
    return -1;
#else
    if (!h || !h->traced || !h->sequenced || !tokens || n_prompt <= 0 || n_tokens < n_prompt || !stream || !lo || !hi
        || n == 0 || !bytes || !lens || !cvs || !n_cvs) return -1;
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (ggml_cuda_q8s_arm(h->gpu, stream, lo, hi, n, max_chunks) != 0) return -5;
    int rc = keryx_replay_begin(h, n_tokens);
    if (rc != 0) return rc;
    rc = keryx_replay_to(h, tokens, n_prompt, (uint32_t)n_tokens - 1);
    if (rc != 0) return rc;
    uint32_t n_leaves = 0;
    std::vector<uint8_t> roots((size_t)2 * 1024 * 1024);
    if (ggml_cuda_q8s_roots(h->gpu, roots.data(), roots.size(), &n_leaves) != 0) return -5;
    return ggml_cuda_q8s_read_captures(h->gpu, bytes, bytes_cap, lens, cvs, cvs_cap, n_cvs, n) != 0 ? -6 : 0;
#endif
}

// One replay of a traced response for three kinds of capture: leaf `leaf[k]` at position `pos[k]`
// (at most `size[k]` bytes, laid out end to end in `out`); bytes `[lo[k], hi[k])` of sequence
// leaf `stream[k]` as keryx_llama_seq_replay; and leaf `r_leaf[r]` at every position of
// `[r_lo[r], r_hi[r])`, rows `r_size[r]` apart in `r_out`, ranges end to end, row lengths in
// `r_lens`. Any list may be empty. Same return codes as keryx_llama_replay.
KERYX_EXPORT int keryx_llama_replay_all_ranged(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt,
                                               const uint32_t* pos, const uint32_t* leaf, uint32_t n_caps, const uint32_t* size,
                                               uint8_t* out, size_t out_cap, uint32_t* lens,
                                               const uint32_t* stream, const uint64_t* lo, const uint64_t* hi, uint32_t n_spans,
                                               uint32_t max_chunks, uint8_t* bytes, size_t bytes_cap, uint64_t* span_lens,
                                               uint8_t* cvs, size_t cvs_cap, uint32_t* n_cvs,
                                               const uint32_t* r_leaf, const uint32_t* r_lo, const uint32_t* r_hi, const uint32_t* r_size,
                                               uint32_t n_ranges, uint8_t* r_out, size_t r_out_cap, uint32_t* r_lens, size_t r_lens_cap) {
#ifdef __APPLE__
    (void)h; (void)tokens; (void)n_tokens; (void)n_prompt; (void)pos; (void)leaf; (void)n_caps; (void)size;
    (void)out; (void)out_cap; (void)lens; (void)stream; (void)lo; (void)hi; (void)n_spans; (void)max_chunks;
    (void)bytes; (void)bytes_cap; (void)span_lens; (void)cvs; (void)cvs_cap; (void)n_cvs;
    (void)r_leaf; (void)r_lo; (void)r_hi; (void)r_size; (void)n_ranges; (void)r_out; (void)r_out_cap; (void)r_lens; (void)r_lens_cap;
    return -1;
#else
    if (!h || !h->traced || !tokens || n_prompt <= 0 || n_tokens < n_prompt || (n_caps == 0 && n_spans == 0 && n_ranges == 0)) return -1;
    if (n_caps > 0 && (!pos || !leaf || !size || !out || !lens)) return -1;
    if (n_ranges > 0 && (!r_leaf || !r_lo || !r_hi || !r_size || !r_out || !r_lens)) return -1;
    for (uint32_t r = 0; r < n_ranges; r++) {
        if (r_lo[r] >= r_hi[r] || r_hi[r] > (uint32_t)n_tokens) return -1;
    }
    if (n_spans > 0 && (!h->sequenced || !stream || !lo || !hi || !bytes || !span_lens || !cvs || !n_cvs)) return -1;
    for (uint32_t k = 0; k < n_caps; k++) {
        if (pos[k] >= (uint32_t)n_tokens) return -1;
    }
    std::lock_guard<std::mutex> g(h->gen_lock);
    if (n_spans > 0 && ggml_cuda_q8s_arm(h->gpu, stream, lo, hi, n_spans, max_chunks) != 0) return -5;
    int rc = keryx_replay_begin(h, n_tokens);
    if (rc != 0) return rc;
    if (n_caps > 0 && ggml_cuda_q8c_arm_captures_sized(h->gpu, pos, leaf, size, n_caps) != 0) return -5;
    if (n_ranges > 0 && ggml_cuda_q8c_arm_ranges(h->gpu, r_leaf, r_lo, r_hi, r_size, n_ranges) != 0) return -5;
    // spans hash whole streams: only a replay without spans stops at its last position
    uint32_t last = (uint32_t)n_tokens - 1;
    if (n_spans == 0) {
        last = 0;
        for (uint32_t k = 0; k < n_caps; k++) last = std::max(last, pos[k]);
        for (uint32_t r = 0; r < n_ranges; r++) last = std::max(last, r_hi[r] - 1);
    }
    rc = keryx_replay_to(h, tokens, n_prompt, last);
    if (rc != 0) return rc;
    if (n_caps > 0) {
        rc = ggml_cuda_q8c_read_captures(h->gpu, out, out_cap, lens, n_caps);
        if (rc != 0) return rc;
    }
    if (n_ranges > 0) {
        rc = ggml_cuda_q8c_read_ranges(h->gpu, r_out, r_out_cap, r_lens, r_lens_cap);
        if (rc != 0) return rc;
    }
    if (n_spans > 0) {
        uint32_t n_leaves = 0;
        std::vector<uint8_t> roots((size_t)2 * 1024 * 1024);
        if (ggml_cuda_q8s_roots(h->gpu, roots.data(), roots.size(), &n_leaves) != 0) return -5;
        if (ggml_cuda_q8s_read_captures(h->gpu, bytes, bytes_cap, span_lens, cvs, cvs_cap, n_cvs, n_spans) != 0) return -6;
    }
    return 0;
#endif
}

// keryx_llama_replay_all_ranged without ranges.
KERYX_EXPORT int keryx_llama_replay_all_sized(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt,
                                              const uint32_t* pos, const uint32_t* leaf, uint32_t n_caps, const uint32_t* size,
                                              uint8_t* out, size_t out_cap, uint32_t* lens,
                                              const uint32_t* stream, const uint64_t* lo, const uint64_t* hi, uint32_t n_spans,
                                              uint32_t max_chunks, uint8_t* bytes, size_t bytes_cap, uint64_t* span_lens,
                                              uint8_t* cvs, size_t cvs_cap, uint32_t* n_cvs) {
    return keryx_llama_replay_all_ranged(h, tokens, n_tokens, n_prompt, pos, leaf, n_caps, size, out, out_cap, lens, stream, lo, hi,
                                         n_spans, max_chunks, bytes, bytes_cap, span_lens, cvs, cvs_cap, n_cvs,
                                         nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr, 0);
}

// keryx_llama_replay_all_sized with every capture bounded by `slot_bytes`.
KERYX_EXPORT int keryx_llama_replay_all(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt,
                                        const uint32_t* pos, const uint32_t* leaf, uint32_t n_caps, uint32_t slot_bytes,
                                        uint8_t* out, size_t out_cap, uint32_t* lens,
                                        const uint32_t* stream, const uint64_t* lo, const uint64_t* hi, uint32_t n_spans,
                                        uint32_t max_chunks, uint8_t* bytes, size_t bytes_cap, uint64_t* span_lens,
                                        uint8_t* cvs, size_t cvs_cap, uint32_t* n_cvs) {
    const std::vector<uint32_t> size(n_caps, slot_bytes);
    return keryx_llama_replay_all_sized(h, tokens, n_tokens, n_prompt, pos, leaf, n_caps, size.data(), out, out_cap, lens,
                                        stream, lo, hi, n_spans, max_chunks, bytes, bytes_cap, span_lens, cvs, cvs_cap, n_cvs);
}

// Runs one tiny graph on `gpu` so a library without kernels for that device fails here rather
// than on the first request. ggml aborts the process on a missing kernel image: call from a
// child process. Returns 0 on success.
KERYX_EXPORT int keryx_llama_probe_device(int gpu) {
    keryx_last_error.clear();
    keryx_install_log_filter();
    if (gpu < 0 || gpu >= ggml_backend_cuda_get_device_count()) {
        keryx_set_error("probe", "no such CUDA device");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_cuda_init(gpu);
    if (!backend) {
        keryx_set_error("probe", "ggml_backend_cuda_init failed");
        return 2;
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor* c = ggml_add(ctx, a, b);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    int rc = 0;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        keryx_set_error("probe", "ggml_backend_alloc_ctx_tensors failed");
        rc = 3;
    } else {
        const float v[4] = { 1.f, 2.f, 3.f, 4.f };
        ggml_backend_tensor_set(a, v, 0, sizeof v);
        ggml_backend_tensor_set(b, v, 0, sizeof v);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            keryx_set_error("probe", "graph compute failed");
            rc = 4;
        } else {
            float out[4] = { 0.f, 0.f, 0.f, 0.f };
            ggml_backend_tensor_get(c, out, 0, sizeof out);
            if (out[0] != 2.f || out[3] != 8.f) {
                keryx_set_error("probe", "graph compute returned wrong values");
                rc = 5;
            }
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    ggml_backend_free(backend);
    return rc;
}

KERYX_EXPORT void keryx_llama_free(KeryxLlama* h) {
#ifndef __APPLE__
    if (h && h->traced) ggml_cuda_q8c_release(h->gpu);
    if (h && h->sequenced) ggml_cuda_q8s_release(h->gpu);
#endif
    if (!h) return;
    if (h->smpl) llama_sampler_free(h->smpl);
    if (h->ctx) llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    keryx_trace_close(h->trace);
    delete h;
}


// ── Network-model shard (H14) ─────────────────────────────────────────────────────────────────
// A shard GGUF holds a layer range of the network model and is not a model llama can run. The
// miner loads it ONCE on its mining GPU: the PoM walk gathers over these tensors exactly like
// over llama's (same info/device contract), and the layer range binds the same buffer by name —
// one VRAM copy for walk and service.
struct KeryxShard {
    gguf_context*          gguf = nullptr;
    ggml_context*          ctx  = nullptr;
    ggml_backend_buffer_t  buf  = nullptr;
    int                    gpu  = -1;
    std::vector<std::string> names;              // canonical (byte-lexicographic) order
    std::vector<ggml_tensor*> tensors;           // parallel to names
};

KERYX_EXPORT KeryxShard* keryx_shard_load(const char* gguf_path, int gpu) {
    keryx_last_error.clear();
    keryx_install_log_filter();
#ifdef __APPLE__
    (void)gguf_path; (void)gpu;
    keryx_set_error("shard", "shard serving is CUDA-only");
    return nullptr;
#else
    llama_backend_init();
    ggml_context* meta = nullptr;
    gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &meta };
    gguf_context* g = gguf_init_from_file(gguf_path, gp);
    if (!g || !meta) {
        keryx_set_error("shard", std::string("gguf_init_from_file failed for ") + gguf_path);
        if (g) gguf_free(g);
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(gpu);
    if (!buft) {
        keryx_set_error("shard", "no CUDA buffer type for gpu " + std::to_string(gpu));
        ggml_free(meta); gguf_free(g);
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(meta, buft);
    if (!buf) {
        keryx_set_error("shard", "ggml_backend_alloc_ctx_tensors_from_buft failed (out of memory?)");
        ggml_free(meta); gguf_free(g);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    FILE* f = fopen(gguf_path, "rb");
    if (!f) {
        keryx_set_error("shard", std::string("cannot open ") + gguf_path);
        ggml_backend_buffer_free(buf); ggml_free(meta); gguf_free(g);
        return nullptr;
    }
    const size_t data_off = gguf_get_data_offset(g);
    std::vector<uint8_t> chunk(64u << 20);
    const int64_t n = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n; i++) {
        const char* name = gguf_get_tensor_name(g, i);
        ggml_tensor* t = ggml_get_tensor(meta, name);
        if (!t || !t->data) {
            keryx_set_error("shard", std::string("tensor without device storage: ") + name);
            fclose(f); ggml_backend_buffer_free(buf); ggml_free(meta); gguf_free(g);
            return nullptr;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (nbytes != gguf_get_tensor_size(g, i)) {
            keryx_set_error("shard", std::string("tensor size mismatch: ") + name);
            fclose(f); ggml_backend_buffer_free(buf); ggml_free(meta); gguf_free(g);
            return nullptr;
        }
#if defined(_WIN32)
        _fseeki64(f, (long long)(data_off + gguf_get_tensor_offset(g, i)), SEEK_SET);
#else
        fseeko(f, (off_t)(data_off + gguf_get_tensor_offset(g, i)), SEEK_SET);
#endif
        size_t done = 0;
        while (done < nbytes) {
            const size_t want = std::min(chunk.size(), nbytes - done);
            if (fread(chunk.data(), 1, want, f) != want) {
                keryx_set_error("shard", std::string("short read in ") + name);
                fclose(f); ggml_backend_buffer_free(buf); ggml_free(meta); gguf_free(g);
                return nullptr;
            }
            ggml_backend_tensor_set(t, chunk.data(), done, want);
            done += want;
        }
    }
    fclose(f);
    auto* h = new KeryxShard();
    h->gguf = g; h->ctx = meta; h->buf = buf; h->gpu = gpu;
    for (int64_t i = 0; i < n; i++) h->names.push_back(gguf_get_tensor_name(g, i));
    std::sort(h->names.begin(), h->names.end());
    for (auto& nm : h->names) h->tensors.push_back(ggml_get_tensor(meta, nm.c_str()));
    return h;
#endif
}

KERYX_EXPORT size_t keryx_shard_tensor_count(KeryxShard* h) { return h ? h->names.size() : 0; }

KERYX_EXPORT bool keryx_shard_tensor_info(KeryxShard* h, size_t i, const char** name, void** data,
                                          size_t* nbytes, int* is_device) {
    if (!h || i >= h->names.size()) return false;
    const ggml_tensor* t = h->tensors[i];
    if (!t || !t->data) return false;
    *name = h->names[i].c_str();
    *data = t->data;
    *nbytes = ggml_nbytes(t);
    *is_device = 1;
    return true;
}

KERYX_EXPORT int keryx_shard_tensor_device(KeryxShard* h, size_t i) {
    if (!h || i >= h->names.size()) return -1;
    return h->gpu;
}

KERYX_EXPORT void keryx_shard_free(KeryxShard* h) {
    if (!h) return;
    if (h->buf) ggml_backend_buffer_free(h->buf);
    if (h->ctx) ggml_free(h->ctx);
    if (h->gguf) gguf_free(h->gguf);
    delete h;
}

// ── Layer range of the network model (protocol-restricted pipeline) ──────────────────────────────
// A link runs its own layers on a received hyper-connection residual and hands the residual (or,
// on the last range, the logits) back; nothing but numbers crosses the network.

#ifndef __APPLE__
extern "C" {
extern thread_local int32_t keryx_llama_range_start;
extern thread_local int32_t keryx_llama_range_end;
extern thread_local ggml_backend_buffer_t keryx_llama_local_resident_buf;
extern thread_local size_t                keryx_llama_local_resident_n;
extern thread_local const char * const *  keryx_llama_local_resident_names;
extern thread_local void * const *        keryx_llama_local_resident_datas;
extern thread_local const size_t *        keryx_llama_local_resident_nbytes;
}
#endif

#ifndef __APPLE__
struct KeryxRange {
    llama_model*   model = nullptr;
    llama_context* ctx   = nullptr;
    ggml_backend_buffer_t resident = nullptr;
    int  first = 0, last = 0;
    bool head  = false;
    int  n_hc  = 0;
    int  n_vocab = 0;
    int  n_ctx = 0;
    int  n_seq = 0;
    int  n_ubatch = 0;
    std::vector<int32_t> len;
    llama_sampler* smpl = nullptr;
    int  sample_seq = -1;
    int  gpu    = 0;
    bool traced = false;
    std::mutex mu;
};

static const int KERYX_RANGE_MAX_UBATCH = 512;

// Loads layers [first, last] of `gguf_path` on `gpu`. The `n_resident` tensors already held in
// device memory [resident_base, resident_base + resident_size) are bound by name, not loaded.
KERYX_EXPORT KeryxRange* keryx_range_load(const char* gguf_path, int gpu, int first, int last,
                                          void* resident_base, size_t resident_size, size_t n_resident,
                                          const char* const* names, void* const* datas, const size_t* nbytes,
                                          int n_ctx, int n_seq) {
    keryx_last_error.clear();
    keryx_install_log_filter();
    if (!gguf_path || first < 0 || last < first || n_ctx <= 0 || n_seq <= 0 || n_seq > 16
        || (n_resident > 0 && (!resident_base || !names || !datas || !nbytes))) {
        keryx_set_error("range", "bad range parameters");
        return nullptr;
    }
    for (size_t i = 0; i < n_resident; i++) {
        const char* d = (const char*) datas[i];
        const char* b = (const char*) resident_base;
        if (!names[i] || d < b || nbytes[i] > resident_size || (size_t) (d - b) > resident_size - nbytes[i]) {
            keryx_set_error("range", "resident tensor outside the resident buffer");
            return nullptr;
        }
    }
    llama_backend_init();
    ggml_backend_buffer_t resident = nullptr;
    if (n_resident > 0) {
        resident = ggml_backend_cuda_buffer_from_ptr(gpu, resident_base, resident_size);
        if (!resident) {
            keryx_set_error("range", "cannot wrap the resident buffer");
            return nullptr;
        }
    }
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.main_gpu = gpu;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    keryx_llama_range_start = first;
    keryx_llama_range_end = last;
    keryx_llama_local_resident_buf = resident;
    keryx_llama_local_resident_n = n_resident;
    keryx_llama_local_resident_names = names;
    keryx_llama_local_resident_datas = datas;
    keryx_llama_local_resident_nbytes = nbytes;
    llama_model* model = llama_model_load_from_file(gguf_path, mp);
    keryx_llama_range_start = -1;
    keryx_llama_range_end = -1;
    keryx_llama_local_resident_buf = nullptr;
    keryx_llama_local_resident_n = 0;
    keryx_llama_local_resident_names = nullptr;
    keryx_llama_local_resident_datas = nullptr;
    keryx_llama_local_resident_nbytes = nullptr;
    if (!model) {
        if (resident) ggml_backend_buffer_free(resident);
        keryx_set_error("range", std::string("llama_model_load_from_file failed for ") + gguf_path);
        return nullptr;
    }
    const int n_layer = llama_model_n_layer(model);
    if (last >= n_layer) {
        llama_model_free(model);
        if (resident) ggml_backend_buffer_free(resident);
        keryx_set_error("range", "range beyond the model's layers");
        return nullptr;
    }
    const bool head = last == n_layer - 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_seq_max = (uint32_t) n_seq;
    cp.n_ctx = (uint32_t) n_ctx * (uint32_t) n_seq;
    cp.n_batch = KERYX_RANGE_MAX_UBATCH;
    cp.n_ubatch = KERYX_RANGE_MAX_UBATCH;
    cp.swa_full = false;
    cp.kv_unified = false;
    cp.embeddings = !head;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = llama_init_from_model(model, cp);
    }
    if (!ctx) {
        llama_model_free(model);
        if (resident) ggml_backend_buffer_free(resident);
        keryx_set_error("range", "llama_init_from_model failed");
        return nullptr;
    }
    auto* r = new KeryxRange();
    r->model = model;
    r->ctx = ctx;
    r->resident = resident;
    r->first = first;
    r->last = last;
    r->head = head;
    r->n_hc = head ? (int) llama_model_n_embd_inp(model) : (int) llama_model_n_embd_out(model);
    r->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    r->n_ctx = n_ctx;
    r->n_seq = n_seq;
    r->n_ubatch = KERYX_RANGE_MAX_UBATCH;
    r->len.assign((size_t) n_seq, 0);
    r->gpu = gpu;
    if (head) r->smpl = keryx_make_sampler(model);
    return r;
}

// Residual floats per token and vocabulary size of a loaded range.
KERYX_EXPORT void keryx_range_dims(KeryxRange* r, int* n_hc, int* n_vocab, int* head) {
    if (!r) return;
    if (n_hc) *n_hc = r->n_hc;
    if (n_vocab) *n_vocab = r->n_vocab;
    if (head) *head = r->head ? 1 : 0;
}

// Forgets sequence `seq`.
KERYX_EXPORT void keryx_range_clear(KeryxRange* r, int seq) {
    if (!r || seq < 0 || seq >= r->n_seq) return;
    std::lock_guard<std::mutex> lock(r->mu);
    llama_memory_seq_rm(llama_get_memory(r->ctx), seq, -1, -1);
    r->len[(size_t) seq] = 0;
}

static int keryx_range_step_locked(KeryxRange* r, int seq, int pos0, int n, const int32_t* tokens, const float* in,
                                   float* out, size_t out_floats, uint8_t* leaves, size_t leaves_cap, uint32_t* ubatch,
                                   size_t ubatch_cap) {
    r->sample_seq = -1;
    if (seq < 0 || seq >= r->n_seq || n <= 0 || n > r->n_ubatch) return -2;
    if (pos0 != r->len[(size_t) seq] || pos0 + n > r->n_ctx) return -3;
    const bool from_tokens = r->first == 0;
    if (from_tokens ? (tokens == nullptr || in != nullptr) : (in == nullptr || tokens != nullptr)) return -4;
    if (from_tokens) {
        for (int i = 0; i < n; i++) {
            if (tokens[i] < 0 || tokens[i] >= r->n_vocab) return -5;
        }
    } else {
        const size_t m = (size_t) n * (size_t) r->n_hc;
        for (size_t i = 0; i < m; i++) {
            if (!std::isfinite(in[i])) return -6;
        }
    }
    const size_t want = r->head ? (size_t) r->n_vocab : (size_t) n * (size_t) r->n_hc;
    if (!out || out_floats != want) return -7;

    llama_batch batch = llama_batch_init(n, from_tokens ? 0 : r->n_hc, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; i++) {
        if (from_tokens) batch.token[i] = tokens[i];
        batch.pos[i] = pos0 + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i] = r->head ? (i == n - 1) : 1;
    }
    if (!from_tokens) {
        std::memcpy(batch.embd, in, (size_t) n * (size_t) r->n_hc * sizeof(float));
    }
#ifndef __APPLE__
    if (r->traced && ggml_cuda_q8c_set_pos(r->gpu, (uint32_t) pos0, (uint32_t) n) != 0) {
        llama_batch_free(batch);
        return -10;
    }
#else
    (void) leaves; (void) leaves_cap; (void) ubatch; (void) ubatch_cap;
#endif
    const int rc = llama_decode(r->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        llama_memory_seq_rm(llama_get_memory(r->ctx), seq, -1, -1);
        r->len[(size_t) seq] = 0;
        return -8;
    }
    const float* res = r->head ? llama_get_logits_ith(r->ctx, n - 1) : llama_get_embeddings(r->ctx);
    if (!res) {
        llama_memory_seq_rm(llama_get_memory(r->ctx), seq, -1, -1);
        r->len[(size_t) seq] = 0;
        return -9;
    }
    std::memcpy(out, res, want * sizeof(float));
#ifndef __APPLE__
    if (leaves && ggml_cuda_q8c_read_range(r->gpu, (uint32_t) pos0, (uint32_t) n, leaves, leaves_cap, ubatch, ubatch_cap) != 0) {
        llama_memory_seq_rm(llama_get_memory(r->ctx), seq, -1, -1);
        r->len[(size_t) seq] = 0;
        return -10;
    }
#endif
    r->len[(size_t) seq] += n;
    if (r->head) r->sample_seq = seq;
    return 0;
}

// Runs `n` tokens at positions [pos0, pos0+n) of sequence `seq` through the range. The first
// range takes `tokens`, the others the residual `in` (n × n_hc floats). Writes the residual
// (n × n_hc floats) or, for the head range, the last token's logits (n_vocab floats) to `out`.
// 0 on success; a negative code leaves the sequence cleared.
KERYX_EXPORT int keryx_range_step(KeryxRange* r, int seq, int pos0, int n, const int32_t* tokens, const float* in,
                                  float* out, size_t out_floats) {
    if (!r) return -1;
    std::lock_guard<std::mutex> lock(r->mu);
    return keryx_range_step_locked(r, seq, pos0, n, tokens, in, out, out_floats, nullptr, 0, nullptr, 0);
}

// keryx_range_step on a traced range, also copying the trace leaves (n × leaf count × 32 bytes) and
// ubatch sizes of the step's positions. -10 when the trace fails.
KERYX_EXPORT int keryx_range_step_traced(KeryxRange* r, int seq, int pos0, int n, const int32_t* tokens, const float* in,
                                         float* out, size_t out_floats, uint8_t* leaves, size_t leaves_cap,
                                         uint32_t* ubatch, size_t ubatch_cap) {
    if (!r || !leaves || !ubatch) return -1;
    std::lock_guard<std::mutex> lock(r->mu);
    if (!r->traced) return -10;
    return keryx_range_step_locked(r, seq, pos0, n, tokens, in, out, out_floats, leaves, leaves_cap, ubatch, ubatch_cap);
}

// Traces the range on its GPU for `manifest` (`max_pos` positions per sequence). 0 on success.
KERYX_EXPORT int keryx_range_trace_configure(KeryxRange* r, const void* manifest, size_t manifest_len, int max_pos) {
#ifndef __APPLE__
    if (!r || !manifest || max_pos <= 0 || r->gpu < 0 || r->gpu >= 16) return -1;
    std::lock_guard<std::mutex> lock(r->mu);
    std::lock_guard<std::mutex> cl(keryx_range_cfg_mu);
    std::string* cfg = keryx_range_cfg;
    const std::string want = std::string((const char*) manifest, manifest_len) + std::to_string(max_pos);
    int rc = 0;
    if (cfg[r->gpu] != want) {
        rc = ggml_cuda_q8c_configure(r->gpu, manifest, manifest_len, (uint32_t) max_pos);
        cfg[r->gpu] = rc == 0 ? want : std::string();
    }
    r->traced = rc == 0;
    if (rc != 0) keryx_set_error("range", "trace configuration failed (" + std::to_string(rc) + ")");
    return rc;
#else
    (void) r; (void) manifest; (void) manifest_len; (void) max_pos;
    keryx_set_error("range", "built without range traces");
    return -1;
#endif
}

// Leaves per traced position of the range, -1 when not traced.
KERYX_EXPORT int keryx_range_trace_leaf_count(KeryxRange* r) {
#ifndef __APPLE__
    return r && r->traced ? ggml_cuda_q8c_leaf_count(r->gpu) : -1;
#else
    (void) r;
    return -1;
#endif
}

// Arms the capture of leaf `leaf[k]` at position `pos[k]` for the next traced steps.
KERYX_EXPORT int keryx_range_arm_captures(KeryxRange* r, const uint32_t* pos, const uint32_t* leaf, uint32_t n,
                                          uint32_t slot_bytes) {
#ifndef __APPLE__
    if (!r || !r->traced) return -1;
    std::lock_guard<std::mutex> lock(r->mu);
    return ggml_cuda_q8c_arm_captures(r->gpu, pos, leaf, n, slot_bytes);
#else
    (void) r; (void) pos; (void) leaf; (void) n; (void) slot_bytes;
    return -1;
#endif
}

// Copies the armed captures into `out + k * slot_bytes`, their lengths into `lens`.
KERYX_EXPORT int keryx_range_read_captures(KeryxRange* r, uint8_t* out, size_t out_cap, uint32_t* lens, uint32_t n) {
#ifndef __APPLE__
    if (!r || !r->traced) return -1;
    std::lock_guard<std::mutex> lock(r->mu);
    return ggml_cuda_q8c_read_captures(r->gpu, out, out_cap, lens, n);
#else
    (void) r; (void) out; (void) out_cap; (void) lens; (void) n;
    return -1;
#endif
}

// Tokenizes `text` (`len` bytes) with the model's vocabulary, special tokens parsed. Returns the
// token count, or minus the count needed when `cap` is too small.
KERYX_EXPORT int keryx_range_tokenize(KeryxRange* r, const char* text, int len, int32_t* out, int cap) {
    if (!r || !text || len < 0 || cap < 0 || (!out && cap > 0)) return INT32_MIN;
    const llama_vocab* vocab = llama_model_get_vocab(r->model);
    return llama_tokenize(vocab, text, len, out, cap, true, true);
}

// Clears the head range's sampling history (start of a new generation).
KERYX_EXPORT void keryx_range_sampler_reset(KeryxRange* r) {
    if (!r || !r->smpl) return;
    std::lock_guard<std::mutex> lock(r->mu);
    llama_sampler_reset(r->smpl);
}

// Samples the next token of `seq` from the logits its last head step left; -1 when there are none.
KERYX_EXPORT int32_t keryx_range_sample(KeryxRange* r, int seq) {
    if (!r || !r->smpl) return -1;
    std::lock_guard<std::mutex> lock(r->mu);
    if (r->sample_seq != seq || seq < 0) return -1;
    r->sample_seq = -1;
    return llama_sampler_sample(r->smpl, r->ctx, -1);
}

// Text of token `tok` into `buf`: its byte length, -2 for an end-of-generation token, -1 on error.
KERYX_EXPORT int keryx_range_piece(KeryxRange* r, int32_t tok, char* buf, int cap) {
    if (!r || !buf || cap <= 0) return -1;
    const llama_vocab* vocab = llama_model_get_vocab(r->model);
    if (tok < 0 || tok >= llama_vocab_n_tokens(vocab)) return -1;
    if (llama_vocab_is_eog(vocab, tok)) return -2;
    const int n = llama_token_to_piece(vocab, tok, buf, cap, 0, true);
    return n < 0 ? -1 : n;
}

KERYX_EXPORT void keryx_range_free(KeryxRange* r) {
    if (!r) return;
    if (r->smpl) llama_sampler_free(r->smpl);
    if (r->ctx) llama_free(r->ctx);
    if (r->model) llama_model_free(r->model);
    if (r->resident) ggml_backend_buffer_free(r->resident);
    delete r;
}

#endif // __APPLE__

} // extern "C"
