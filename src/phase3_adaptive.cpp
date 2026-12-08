// phase3_adaptive.cpp - Decision Model research harness.
//
// Default path (Phase 3): p3sweep / p3rep / p3dual. A fixed 384-slot prefix is split into
// R_raw raw tokens kept at their true positions and (384 - R_raw) mean-pooled overview
// vectors placed at their span centroids, followed by the untouched raw suffix. Dual-Pass
// supplies no boundary: the trailing focus window is extracted automatically.
//
// The notes below describe the salience pooler and the SPSA chunker trainer this file grew
// out of; the trainer itself is not part of this file.
//
// universal_chunker_cal.cpp - calibration harness for the document-agnostic PHOTON sidecar
// paired 1-to-1 with Qwen4-35B-A3B GSQ-RCO-IQ3_XXS.
//
// SIDECAR (f_theta) - zero document-specific weights, applies identically to any text:
//   input : C token embeddings X in R^(C x 2048) taken from the frozen backbone's layer-0 input
//   (a) token salience: s_i = <w_sal, x_i>/sqrt(D) + pos_b[i], alpha = softmax(s), p = sum alpha_i x_i
//   (b) residual bottleneck: y = p + W_up GELU(W_down p + b_down) + b_up
//   (c) fixed RMS restore to the corpus token-embedding RMS, then a single global gain and bias:
//       z = exp(log_scale) * rms_ref * y/||y|| * sqrt(D) + bias
//   Params: w_sal(D) + pos_b(C) + W_down(D*32) + b_down(32) + W_up(32*D) + b_up(D) + 2
//         = 135202 + C  (~540 KB fp32), independent of document length or content.
//   There are NO position tables over document positions: the only positional parameter is
//   pos_b, indexed by position *inside* a chunk (size C), so the same f_theta is valid for any
//   length of unseen text.
//
// TRAINING (backbone frozen, only f_theta changes):
//   objective : KL(P_uncompressed || P_chunked) over the teacher's top-K support, averaged over
//               probe positions and over a multi-domain mini-batch of documents.
//   probe     : a probe at token end e (e a multiple of C) compares the teacher logits after
//               token e-1 with the student logits after chunk (e/C - 1). 4 probes per document.
//   optimizer : SPSA with antithetic +-c perturbation, per-block perturbation calibration
//               (every block is scaled so its perturbation moves z by the same RMS), AdamW
//               moments, per-block step clamp, cosine schedules on whichever budget ends first.
//   validation: BOTH strictly unseen sets every --val-every iterations
//               (i) unseen_general_val  - KL + top-1 agreement on unseen long contexts
//              (ii) unseen_decision_val - zero-shot Yes/No agreement on unseen rule document
//   early stop: unseen decision agreement >= --early-agree AND unseen general KL < --early-kl,
//               otherwise --iters / --max-hours.
//
// Safety: single physical GPU (--gpu-index, CUDA_VISIBLE_DEVICES is rewritten before any CUDA
// init), optional --wait-pid and --wait-free-mib gates, never touches clocks or drivers.
//
// Modes: probe | precompute | selftest | qgeval | p3sweep | p3rep | p3dual

#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define popen _popen
#define pclose _pclose
#include <windows.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- rng
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float uni() { return (float) ((next() >> 11) * (1.0 / 9007199254740992.0)); }
    float sign() { return (next() >> 40) & 1 ? 1.f : -1.f; }
};

// ---------------------------------------------------------------- gpu sampler
// Queried through nvml.dll directly. The earlier popen("nvidia-smi") version spawned a
// cmd.exe + nvidia-smi.exe pair several times a second, which starved the decode loop
// (measured: 1.5 s/doc with NVML, 20-40 s/doc with popen).
#ifdef _WIN32
typedef int nvmlReturn_t;
typedef struct nvmlDevice_st * nvmlDevice_t;
typedef struct { unsigned int gpu; unsigned int memory; } nvmlUtilization_t;
typedef struct { unsigned long long total, free, used; } nvmlMemory_t;

struct Nvml {
    void * dll = nullptr;
    nvmlDevice_t dev = nullptr;
    nvmlReturn_t (*init_v2)() = nullptr;
    nvmlReturn_t (*get_handle)(unsigned, nvmlDevice_t *) = nullptr;
    nvmlReturn_t (*get_util)(nvmlDevice_t, nvmlUtilization_t *) = nullptr;
    nvmlReturn_t (*get_mem)(nvmlDevice_t, nvmlMemory_t *) = nullptr;
    bool ok = false;

    bool open(int index) {
        dll = (void *) LoadLibraryA("nvml.dll");
        if (!dll) return false;
        auto sym = [&](const char * n) { return (void *) GetProcAddress((HMODULE) dll, n); };
        init_v2    = (decltype(init_v2))    sym("nvmlInit_v2");
        get_handle = (decltype(get_handle)) sym("nvmlDeviceGetHandleByIndex_v2");
        get_util   = (decltype(get_util))   sym("nvmlDeviceGetUtilizationRates");
        get_mem    = (decltype(get_mem))    sym("nvmlDeviceGetMemoryInfo");
        if (!init_v2 || !get_handle || !get_util || !get_mem) return false;
        if (init_v2() != 0) return false;
        if (get_handle((unsigned) index, &dev) != 0) return false;
        ok = true;
        return true;
    }
    bool query(float & u, float & m) {
        if (!ok) return false;
        nvmlUtilization_t ut{};
        nvmlMemory_t mi{};
        if (get_util(dev, &ut) != 0) return false;
        if (get_mem(dev, &mi) != 0) return false;
        u = (float) ut.gpu;
        m = (float) (mi.used / (1024.0 * 1024.0));
        return true;
    }
};
#else
struct Nvml { bool ok = false; bool open(int) { return false; } bool query(float &, float &) { return false; } };
#endif

struct GpuSampler {
    std::atomic<bool> run{false};
    std::thread th;
    std::mutex mu;
    std::vector<float> util, mem;
    int dev = 0;
    int interval_ms = 2000;

    bool query(float & u, float & m) const {
        char cmd[192];
        snprintf(cmd, sizeof(cmd),
                 "nvidia-smi -i %d --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits", dev);
        FILE * f = popen(cmd, "r");
        if (!f) return false;
        char buf[256] = {0};
        char * ok = fgets(buf, sizeof(buf), f);
        pclose(f);
        if (!ok) return false;
        float a = 0, b = 0;
        if (sscanf(buf, "%f , %f", &a, &b) != 2) return false;
        u = a; m = b;
        return true;
    }
    static bool free_mib(int dev, double & out) {
        Nvml n;
        if (n.open(dev)) {
            nvmlMemory_t mi{};
            if (n.get_mem(n.dev, &mi) == 0) { out = mi.free / (1024.0 * 1024.0); return true; }
        }
        char cmd[192];
        snprintf(cmd, sizeof(cmd), "nvidia-smi -i %d --query-gpu=memory.free --format=csv,noheader,nounits", dev);
        FILE * f = popen(cmd, "r");
        if (!f) return false;
        char buf[128] = {0};
        char * ok = fgets(buf, sizeof(buf), f);
        pclose(f);
        if (!ok) return false;
        out = atof(buf);
        return true;
    }
    void start(int d) {
        dev = d; run = true;
        th = std::thread([this]() {
            Nvml n;
            const bool use_nvml = n.open(dev);
            while (run) {
                float u = 0, m = 0;
                bool got = use_nvml && n.query(u, m);
                if (!got) got = query(u, m);
                if (got) {
                    std::lock_guard<std::mutex> lk(mu);
                    util.push_back(u); mem.push_back(m);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
            }
        });
    }
    void stop() { run = false; if (th.joinable()) th.join(); }
    struct stat_t { float util_mean = 0, util_max = 0, mem_mean = 0, mem_max = 0; int n = 0; };
    stat_t take() {
        stat_t s;
        std::lock_guard<std::mutex> lk(mu);
        s.n = (int) util.size();
        for (size_t i = 0; i < util.size(); ++i) {
            s.util_mean += util[i]; s.util_max = std::max(s.util_max, util[i]);
            s.mem_mean += mem[i];   s.mem_max  = std::max(s.mem_max, mem[i]);
        }
        if (s.n) { s.util_mean /= s.n; s.mem_mean /= s.n; }
        util.clear(); mem.clear();
        return s;
    }
};

// ---------------------------------------------------------------- json helpers
static std::string json_esc(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if ((unsigned char) c < 0x20) o += ' ';
        else o += c;
    }
    return o;
}

static std::string jget(const std::string & line, const char * key) {
    std::string k = std::string("\"") + key + "\"";
    size_t p = line.find(k);
    if (p == std::string::npos) return "";
    p = line.find(':', p + k.size());
    if (p == std::string::npos) return "";
    p = line.find('"', p);
    if (p == std::string::npos) return "";
    std::string out;
    for (size_t i = p + 1; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\\' && i + 1 < line.size()) {
            char n = line[++i];
            if (n == 'n') out += '\n';
            else if (n == 't') out += '\t';
            else if (n == 'r') out += '\r';
            else if (n == 'u') {
                if (i + 4 < line.size()) {
                    unsigned cp = (unsigned) strtoul(line.substr(i + 1, 4).c_str(), nullptr, 16);
                    i += 4;
                    if (cp < 0x80) out += (char) cp;
                    else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
                    else { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
                }
            } else out += n;
        } else if (c == '"') break;
        else out += c;
    }
    return out;
}

// ---------------------------------------------------------------- docs
struct Probe {
    int end = 0;            // token position (exclusive, multiple of C)
    int top1 = -1;          // teacher argmax token id
    float entropy = 0;
    std::vector<int32_t> ids;
    std::vector<float> probs;   // renormalised to sum 1 over ids
    // runtime
    int call = -1, bidx = -1;
};

struct Doc {
    std::string id, domain, lang, split;
    std::vector<int32_t> toks;
    int n_chunks = 0;
    int n_gen_probes = 0;
    float pyes = -1.f;          // decision docs only
    std::vector<Probe> probes;
    // runtime
    std::vector<int> pcall, pbidx;
};

// ---------------------------------------------------------------- embedding table
struct EmbTable {
    int n_embd = 0;
    std::vector<int32_t> idx;     // per vocab id -> row, -1 if absent
    std::vector<float> rows;
    double rms_acc = 0;
    long long rms_n = 0;

    int ensure(int n_vocab, int d) {
        if (n_embd != d) { n_embd = d; }
        if ((int) idx.size() != n_vocab) { idx.assign(n_vocab, -1); }
        return 0;
    }
    int row_of(int32_t t) const { return (t >= 0 && t < (int32_t) idx.size()) ? idx[t] : -1; }
    const float * get(int32_t t) const {
        int r = row_of(t);
        return r < 0 ? nullptr : rows.data() + (size_t) r * n_embd;
    }
    void put(int32_t t, const float * x) {
        if (t < 0 || t >= (int32_t) idx.size()) return;
        if (idx[t] >= 0) return;
        idx[t] = (int32_t) (rows.size() / n_embd);
        rows.insert(rows.end(), x, x + n_embd);
        double s = 0;
        for (int d = 0; d < n_embd; ++d) s += (double) x[d] * x[d];
        rms_acc += std::sqrt(s / n_embd);
        rms_n++;
    }
    bool save(const std::string & path, int n_vocab) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        int32_t hdr[4] = { 0x55434231, n_embd, n_vocab, (int32_t) (rows.size() / n_embd) };
        f.write((const char *) hdr, sizeof(hdr));
        f.write((const char *) idx.data(), (size_t) idx.size() * sizeof(int32_t));
        f.write((const char *) rows.data(), rows.size() * sizeof(float));
        return (bool) f;
    }
    bool load(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        int32_t hdr[4];
        f.read((char *) hdr, sizeof(hdr));
        if (hdr[0] != 0x55434231) return false;
        n_embd = hdr[1];
        idx.assign(hdr[2], -1);
        rows.assign((size_t) hdr[3] * n_embd, 0.f);
        f.read((char *) idx.data(), (size_t) idx.size() * sizeof(int32_t));
        f.read((char *) rows.data(), rows.size() * sizeof(float));
        return (bool) f;
    }
};

#include "phase2_sidecar.h"

// ---------------------------------------------------------------- chunker
struct Chunker {
    int C = 4, D = 2048, BOT = 32, target_len = 0;
    int o_logscale = 0, o_bias = 1, o_w = 2, o_p = 0, o_wd = 0, o_bd = 0, o_wu = 0, o_bu = 0;
    int N = 0;
    std::vector<float> th;
    float rms_ref = 1.f;

    void init(int c, int d) {
        C = c; D = d;
        o_logscale = 0; o_bias = 1; o_w = 2;
        o_p  = o_w + D;
        o_wd = o_p + C;
        o_bd = o_wd + D * BOT;
        o_wu = o_bd + BOT;
        o_bu = o_wu + BOT * D;
        N = o_bu + D;
        th.assign(N, 0.f);
    }
    int n_params() const { return N; }

    void init_random(uint64_t seed) {
        Rng r(seed);
        th[o_logscale] = 0.f;            // exp(0)=1 : global gain 1
        th[o_bias] = 0.f;
        for (int i = 0; i < D; ++i) th[o_w + i] = 0.f;                 // uniform salience at start
        for (int i = 0; i < C; ++i) th[o_p + i] = 0.f;
        const float sd = 0.02f / std::sqrt((float) D);
        const float sdu = 0.02f / std::sqrt((float) BOT);
        for (int i = 0; i < D * BOT; ++i) th[o_wd + i] = sd * (r.uni() * 2 - 1);
        for (int i = 0; i < BOT; ++i) th[o_bd + i] = 0.f;
        // small random up-projection: keeps every block sensitive to a perturbation at init
        // (a zero W_up would make W_down/b_down dead for a finite-difference search) while
        // leaving y = p + q dominated by p, so training starts from plain salience pooling.
        for (int i = 0; i < BOT * D; ++i) th[o_wu + i] = sdu * (r.uni() * 2 - 1);
        for (int i = 0; i < D; ++i) th[o_bu + i] = 0.f;
    }

    // forward for one chunk: x is C x D (row-major), z is D
    void forward(const float * x, float * z, float * scratch) const {
        const float inv_sqrtD = 1.0f / std::sqrt((float) D);
        float * a = scratch;                 // C
        float * p = scratch + C;             // D
        float * u = p + D;                   // BOT
        float * h = u + BOT;                 // BOT
        float * y = h + BOT;                 // D
        float smax = -1e30f;
        for (int i = 0; i < C; ++i) {
            const float * xi = x + (size_t) i * D;
            float s = th[o_p + i];
            for (int d = 0; d < D; ++d) s += th[o_w + d] * xi[d];
            s *= inv_sqrtD;
            a[i] = s;
            smax = std::max(smax, s);
        }
        float ssum = 0;
        for (int i = 0; i < C; ++i) { a[i] = std::exp(a[i] - smax); ssum += a[i]; }
        const float inv = 1.f / ssum;
        for (int i = 0; i < C; ++i) a[i] *= inv;
        for (int d = 0; d < D; ++d) p[d] = 0.f;
        for (int i = 0; i < C; ++i) {
            const float * xi = x + (size_t) i * D;
            const float ai = a[i];
            for (int d = 0; d < D; ++d) p[d] += ai * xi[d];
        }
        for (int b = 0; b < BOT; ++b) {
            float acc = th[o_bd + b];
            for (int d = 0; d < D; ++d) acc += th[o_wd + (size_t) d * BOT + b] * p[d];
            u[b] = acc;
            // exact GELU
            h[b] = 0.5f * acc * (1.f + std::erf(acc * 0.70710678f));
        }
        for (int d = 0; d < D; ++d) {
            float acc = th[o_bu + d];
            for (int b = 0; b < BOT; ++b) acc += th[o_wu + (size_t) b * D + d] * h[b];
            y[d] = p[d] + acc;
        }
        double ss = 0;
        for (int d = 0; d < D; ++d) ss += (double) y[d] * y[d];
        const float r = (float) std::sqrt(ss / D + 1e-12);
        const float g = std::exp(std::min(2.0f, std::max(-2.0f, th[o_logscale]))) * rms_ref / r;
        const float b0 = th[o_bias];
        for (int d = 0; d < D; ++d) z[d] = g * y[d] + b0;
    }

    // variable-length chunk forward for fixed-output-length adaptive stride (interpolates pos_b)
    void forward_var(const float * x, int L, float * z, float * scratch) const {
        const float inv_sqrtD = 1.0f / std::sqrt((float) D);
        float * a = scratch;                 // L
        float * p = scratch + L;             // D
        float * u = p + D;                   // BOT
        float * h = u + BOT;                 // BOT
        float * y = h + BOT;                 // D
        float smax = -1e30f;
        for (int i = 0; i < L; ++i) {
            const float * xi = x + (size_t) i * D;
            float pb = th[o_p];
            if (L > 1 && C > 1) {
                const float pos = (float) i * (float) (C - 1) / (float) (L - 1);
                const int i0 = std::min(C - 1, (int) pos);
                const int i1 = std::min(C - 1, i0 + 1);
                const float f = pos - (float) i0;
                pb = th[o_p + i0] * (1.f - f) + th[o_p + i1] * f;
            }
            float s = pb;
            for (int d = 0; d < D; ++d) s += th[o_w + d] * xi[d];
            s *= inv_sqrtD;
            a[i] = s;
            smax = std::max(smax, s);
        }
        float ssum = 0;
        for (int i = 0; i < L; ++i) { a[i] = std::exp(a[i] - smax); ssum += a[i]; }
        const float inv = 1.f / ssum;
        for (int i = 0; i < L; ++i) a[i] *= inv;
        for (int d = 0; d < D; ++d) p[d] = 0.f;
        for (int i = 0; i < L; ++i) {
            const float * xi = x + (size_t) i * D;
            const float ai = a[i];
            for (int d = 0; d < D; ++d) p[d] += ai * xi[d];
        }
        for (int b = 0; b < BOT; ++b) {
            float acc = th[o_bd + b];
            for (int d = 0; d < D; ++d) acc += th[o_wd + (size_t) d * BOT + b] * p[d];
            u[b] = acc;
            h[b] = 0.5f * acc * (1.f + std::erf(acc * 0.70710678f));
        }
        for (int d = 0; d < D; ++d) {
            float acc = th[o_bu + d];
            for (int b = 0; b < BOT; ++b) acc += th[o_wu + (size_t) b * D + d] * h[b];
            y[d] = p[d] + acc;
        }
        double ss = 0;
        for (int d = 0; d < D; ++d) ss += (double) y[d] * y[d];
        const float r = (float) std::sqrt(ss / D + 1e-12);
        const float g = std::exp(std::min(2.0f, std::max(-2.0f, th[o_logscale]))) * rms_ref / r;
        const float b0 = th[o_bias];
        for (int d = 0; d < D; ++d) z[d] = g * y[d] + b0;
    }

    void doc_codes(const Doc & doc, const EmbTable & tbl, std::vector<float> & Z) const {
        const int n = doc.n_chunks;
        Z.assign((size_t) n * D, 0.f);
        if (target_len > 0) {
            const int T = (int) doc.toks.size();
            const int max_L = (T + std::max(1, n) - 1) / std::max(1, n) + 2;
            const int nscr = max_L + 3 * D + 2 * BOT + 8;
            #pragma omp parallel
            {
                std::vector<float> scr(nscr);
                std::vector<float> x((size_t) max_L * D);
                #pragma omp for schedule(dynamic, 8)
                for (int j = 0; j < n; ++j) {
                    const int t0 = (int) ((long long) j * T / n);
                    const int t1 = (int) ((long long) (j + 1) * T / n);
                    const int L = std::max(1, t1 - t0);
                    bool ok = true;
                    for (int i = 0; i < L; ++i) {
                        const float * xr = tbl.get(doc.toks[t0 + i]);
                        if (!xr) { ok = false; break; }
                        memcpy(x.data() + (size_t) i * D, xr, sizeof(float) * D);
                    }
                    if (!ok) continue;
                    forward_var(x.data(), L, Z.data() + (size_t) j * D, scr.data());
                }
            }
            return;
        }
        const int nscr = C + 3 * D + 2 * BOT + 8;
        #pragma omp parallel
        {
            std::vector<float> scr(nscr);
            std::vector<float> x((size_t) C * D);
            #pragma omp for schedule(dynamic, 8)
            for (int j = 0; j < n; ++j) {
                const float * xr = nullptr;
                bool ok = true;
                for (int i = 0; i < C; ++i) {
                    xr = tbl.get(doc.toks[(size_t) j * C + i]);
                    if (!xr) { ok = false; break; }
                    memcpy(x.data() + (size_t) i * D, xr, sizeof(float) * D);
                }
                if (!ok) continue;
                forward(x.data(), Z.data() + (size_t) j * D, scr.data());
            }
        }
    }
};

// ---------------------------------------------------------------- query-guided slots (Idea 4)
// One entry of a mixed student sequence: either a compressed code (z != null) or a real token.
struct QSlot {
    const float * z = nullptr;
    int32_t tok = -1;
    int pos = 0;
};

// ---------------------------------------------------------------- engine
struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_memory_t mem = nullptr;
    llama_batch_ext * batch = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_embd = 0, n_vocab = 0, n_ctx = 0, n_seq_max = 8, n_batch = 2048;
    int TY = -1, TN = -1;

    std::vector<int32_t> tok(const std::string & s) const {
        std::vector<llama_token> t(s.size() + 16);
        int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
        if (n < 0) { t.resize(-n); n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true); }
        std::vector<int32_t> o;
        for (int i = 0; i < n; ++i) o.push_back((int32_t) t[i]);
        return o;
    }
};

// softmax over the teacher support, then KL and agreement
static double pk_kl(const float * lg, const Probe & pr, int & argmax_out, int n_vocab) {
    if (pr.ids.empty()) return 0.0;
    if (argmax_out >= 0) {
        int best = 0;
        float bv = lg[0];
        for (int i = 1; i < n_vocab; ++i) if (lg[i] > bv) { bv = lg[i]; best = i; }
        argmax_out = best;
    }
    float m = -1e30f;
    for (size_t i = 0; i < pr.ids.size(); ++i) m = std::max(m, lg[pr.ids[i]]);
    static thread_local std::vector<double> ps_buf;
    if (ps_buf.size() < pr.ids.size()) ps_buf.resize(pr.ids.size());
    double * ps = ps_buf.data();
    double S = 0;
    for (size_t i = 0; i < pr.ids.size(); ++i) { ps[i] = std::exp((double) lg[pr.ids[i]] - m); S += ps[i]; }
    double kl = 0;
    for (size_t i = 0; i < pr.ids.size(); ++i) {
        const double p = ps[i] / S;
        const double t = pr.probs[i];
        if (t > 1e-9 && p > 1e-12) kl += t * std::log(t / p);
        else if (t > 1e-9) kl += t * 20.0;
    }
    return kl;
}

struct Metrics {
    double kl = 0, agree = 0, pyes = 0, dec_agree = 0, dec_kl = 0;
    int kl_n = 0, kl_agree_n = 0, dec_n = 0, dec_hit = 0;
    double score() const {
        // primary: unseen Decision Model agreement, tie-break: unseen general KL
        return dec_agree * 1000.0 - kl;
    }
};

// ================================================================ main
int main(int argc, char ** argv) {
    // All defaults are relative to the repository root (override with DECISION_LAB or the CLI).
    const char * lab_env = getenv("DECISION_LAB");
    const std::string lab = (lab_env && *lab_env) ? std::string(lab_env) : std::string(".");
    std::string model_path = lab + "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    std::string rules_path = lab + "/data/rules_full.txt";
    std::string dir = lab + "/work";
    std::string mode = "probe";
    int chunk = 4, gpu = 1, iters = 3000, val_every = 25, mb = 5, max_seq = 8;
    int ctx_size = 8192, n_ubatch = 384, max_tokens = 2048;
    double max_hours = 8.0, early_agree = 98.0, early_kl = 0.05;
    double a0 = 0.15, c0 = 1.0, target_dz = 0.08;
    double wait_free_mib = 0, wait_minutes = 0;
    int wait_pid = 0, sampler_ms = 1000, limit_docs = 0, embd_token = 1;
    int probe_align = 8, chunk2 = 0, skip_docs = 0, target_len = 0;
    // Idea 1 (RoPE Time-Warp): place compressed slot j at the centroid of the real-token span it
    // absorbed instead of at the artificial index j, and the trailing real token at T-1.
    bool rope_warp = false;
    // Idea 4 (Query-Guided compression) knobs
    int qg_slots = 384, qg_hops = 2, qg_skip = 48;
    bool qg_clear_data = false;
    double qg_alpha = 8.0;
    std::string init_from;
    unsigned seed = 20261207u;
    std::string out_bin, progress_csv, out_json, tag;
    std::string train_jsonl, gval_jsonl, dval_jsonl;

    // ---- Phase 2
    int  n_batch_override = 2048, pad_to = 0, passes = 1, prime = 0;
    int  batch_size = 1, repeats = 1, side_rank = 4, side_bot = 4, side_skip = 48, side_budget = 1, side_warp = 1;
    bool strict_pos_flag = false;
    int p2_clear = 1;
    float side_alpha = 16.f;
    double lambda_bce = 2.0, sel_w = 2.0;
    std::string variants_path, p2cache, baseline_name;

    // ---- Phase 3 (adaptive non-uniform slot packer + dual-pass)
    std::string p3_md, p3_md_cache, p3_tag;
    int p3_focus = 128;
    int p3_limit = 0;

    // ---- Phase 5 (PyTorch block scorer)
    std::string p5_custom, p5_out;      // --custom-blocks-file, --p5-out
    int p5_groups = 27;                 // coarse causal groups over the 193 rule blocks
    int p5_refine = 0;                  // per-block refinement groups per post (0 = group targets only)
    int p5_refine_sign = 0;             // 0 = refine all posts, 1 = only teacher-Yes posts, -1 = only teacher-No
    int p5_bs = 32;                     // rule-block size in tokens (must match the packer)
    bool p5_dump = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if      (a == "--mode")        mode = nx();
        else if (a == "--model")       model_path = nx();
        else if (a == "--rules")       rules_path = nx();
        else if (a == "--dir")         dir = nx();
        else if (a == "--c")           chunk = atoi(nx().c_str());
        else if (a == "--gpu-index")   gpu = atoi(nx().c_str());
        else if (a == "--iters")       iters = atoi(nx().c_str());
        else if (a == "--val-every")   val_every = atoi(nx().c_str());
        else if (a == "--mb")          mb = atoi(nx().c_str());
        else if (a == "--max-seq")     max_seq = atoi(nx().c_str());
        else if (a == "--ctx")         ctx_size = atoi(nx().c_str());
        else if (a == "--ubatch")      n_ubatch = atoi(nx().c_str());
        else if (a == "--max-tokens")  max_tokens = atoi(nx().c_str());
        else if (a == "--max-hours")   max_hours = atof(nx().c_str());
        else if (a == "--early-agree") early_agree = atof(nx().c_str());
        else if (a == "--early-kl")    early_kl = atof(nx().c_str());
        else if (a == "--a0")          a0 = atof(nx().c_str());
        else if (a == "--c0")          c0 = atof(nx().c_str());
        else if (a == "--target-dz")   target_dz = atof(nx().c_str());
        else if (a == "--wait-pid")    wait_pid = atoi(nx().c_str());
        else if (a == "--sampler-ms")  sampler_ms = atoi(nx().c_str());
        else if (a == "--limit")       limit_docs = atoi(nx().c_str());
        else if (a == "--skip")        skip_docs = atoi(nx().c_str());
        else if (a == "--embd-token")  embd_token = atoi(nx().c_str());
        else if (a == "--probe-align") probe_align = atoi(nx().c_str());
        else if (a == "--c2")          chunk2 = atoi(nx().c_str());
        else if (a == "--target-len")  target_len = atoi(nx().c_str());
        else if (a == "--rope-warp")   rope_warp = true;
        else if (a == "--qg-slots")    qg_slots = atoi(nx().c_str());
        else if (a == "--qg-hops")     qg_hops = atoi(nx().c_str());
        else if (a == "--qg-skip")     qg_skip = atoi(nx().c_str());
        else if (a == "--qg-alpha")    qg_alpha = atof(nx().c_str());
        else if (a == "--clear-data")  qg_clear_data = true;
        else if (a == "--init-from")   init_from = nx();
        else if (a == "--wait-free-mib")wait_free_mib = atof(nx().c_str());
        else if (a == "--wait-minutes") wait_minutes = atof(nx().c_str());
        else if (a == "--seed")        seed = (unsigned) strtoul(nx().c_str(), nullptr, 10);
        else if (a == "--out")         out_bin = nx();
        else if (a == "--progress")    progress_csv = nx();
        else if (a == "--json")        out_json = nx();
        else if (a == "--tag")         tag = nx();
        else if (a == "--train")       train_jsonl = nx();
        else if (a == "--gval")        gval_jsonl = nx();
        else if (a == "--dval")        dval_jsonl = nx();
        else if (a == "--n-batch")     n_batch_override = atoi(nx().c_str());
        else if (a == "--pad-to")      pad_to = atoi(nx().c_str());
        else if (a == "--passes")      passes = std::max(1, atoi(nx().c_str()));
        else if (a == "--prime")       prime = atoi(nx().c_str());
        else if (a == "--variants")    variants_path = nx();
        else if (a == "--batch")       batch_size = std::max(1, atoi(nx().c_str()));
        else if (a == "--repeats")     repeats = std::max(1, atoi(nx().c_str()));
        else if (a == "--strict-pos")  strict_pos_flag = true;
        else if (a == "--p2-clear")    p2_clear = atoi(nx().c_str());
        else if (a == "--rank")        side_rank = std::max(1, atoi(nx().c_str()));
        else if (a == "--bot")         side_bot = std::max(0, atoi(nx().c_str()));
        else if (a == "--side-alpha")  side_alpha = (float) atof(nx().c_str());
        else if (a == "--side-skip")   side_skip = atoi(nx().c_str());
        else if (a == "--side-budget") side_budget = atoi(nx().c_str());
        else if (a == "--side-warp")   side_warp = atoi(nx().c_str());
        else if (a == "--lbce")        lambda_bce = atof(nx().c_str());
        else if (a == "--sel-w")       sel_w = atof(nx().c_str());
        else if (a == "--teacher-cache") p2cache = nx();
        else if (a == "--baseline")    baseline_name = nx();
        else if (a == "--p3-md")       p3_md = nx();
        else if (a == "--p3-md-cache") p3_md_cache = nx();
        else if (a == "--p3-tag")      p3_tag = nx();
        else if (a == "--p3-focus")    p3_focus = atoi(nx().c_str());
        else if (a == "--p3-limit")    p3_limit = atoi(nx().c_str());
        else if (a == "--custom-blocks-file") p5_custom = nx();
        else if (a == "--p5-out")      p5_out = nx();
        else if (a == "--p5-groups")   p5_groups = std::max(1, atoi(nx().c_str()));
        else if (a == "--p5-refine")   p5_refine = std::max(0, atoi(nx().c_str()));
        else if (a == "--p5-refine-sign") p5_refine_sign = atoi(nx().c_str());
        else if (a == "--p5-bs")       p5_bs = std::max(4, atoi(nx().c_str()));
        else if (a == "--p5-dump")     p5_dump = true;
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (train_jsonl.empty()) train_jsonl = dir + "/train_docs.jsonl";
    if (gval_jsonl.empty())  gval_jsonl  = dir + "/unseen_general_val.jsonl";
    if (dval_jsonl.empty())  dval_jsonl  = dir + "/unseen_decision_val.jsonl";
    if (out_bin.empty())     out_bin      = dir + "/best_chunker_c" + std::to_string(chunk) + ".bin";
    if (progress_csv.empty())progress_csv = dir + "/progress_c"  + std::to_string(chunk) + ".csv";
    if (out_json.empty())    out_json     = dir + "/result_c"    + std::to_string(chunk) + ".json";

    const std::string tfile_tr = dir + "/teacher_train_c" + std::to_string(chunk) + ".txt";
    const std::string tfile_gv = dir + "/teacher_general_val_c" + std::to_string(chunk) + ".txt";
    const std::string tfile_dv = dir + "/teacher_decision_val_c" + std::to_string(chunk) + ".txt";
    const std::string efile    = dir + "/emb_table.bin";

    // ---- safety: optional PID gate
#ifdef _WIN32
    if (wait_pid > 0) {
        HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) wait_pid);
        if (h) {
            fprintf(stderr, "[wait] PID %d alive - blocking until it exits\n", wait_pid); fflush(stderr);
            WaitForSingleObject(h, INFINITE);
            CloseHandle(h);
            fprintf(stderr, "[wait] PID %d exited\n", wait_pid);
        } else fprintf(stderr, "[wait] PID %d not running\n", wait_pid);
    }
#endif
    if (wait_free_mib > 0) {
        const double t0 = now_ms();
        for (;;) {
            double f = -1;
            if (GpuSampler::free_mib(gpu, f) && f >= wait_free_mib) {
                fprintf(stderr, "[gate] gpu%d free=%.0f MiB >= %.0f MiB, proceeding\n", gpu, f, wait_free_mib);
                break;
            }
            if (wait_minutes > 0 && (now_ms() - t0) / 60000.0 > wait_minutes) {
                fprintf(stderr, "[gate] gpu%d still busy after %.0f min - aborting rather than OOM\n", gpu, wait_minutes);
                return 3;
            }
            fprintf(stderr, "[gate] gpu%d free=%.0f MiB < %.0f MiB, waiting 20 s\n", gpu, f, wait_free_mib);
            fflush(stderr);
            std::this_thread::sleep_for(std::chrono::seconds(20));
        }
    }

    {
        char gv[16]; snprintf(gv, sizeof(gv), "%d", gpu);
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", gv);
#else
        setenv("CUDA_VISIBLE_DEVICES", gv, 1);
#endif
    }
    fprintf(stderr, "[uc] mode=%s gpu=%d C=%d\n", mode.c_str(), gpu, chunk);
    fflush(stderr);

    llama_backend_init();

    // ---- model
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    // LLAMA_LAZY_MODE_AUTO keeps the 10.7 GB per-layer n-gram table mmap'd and faults its pages
    // on demand. On this host the model sits on an external spinning disk, so those faults cost
    // 40+ s per document once the page cache fills. OFF loads it into RAM once (eager, ~2 min)
    // and every later gather is a memory read.
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.check_tensors = false;
    mp.load_mtp = false;
    std::vector<llama_model_tensor_buft_override> ov;
    ov.push_back({ "per_layer_token_embd", ggml_backend_cpu_buffer_type() });
    ov.push_back({ nullptr, nullptr });
    mp.tensor_buft_overrides = ov.data();

    const double t_load0 = now_ms();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "FATAL: model load failed: %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    char mdesc[256] = {0};
    llama_model_desc(model, mdesc, sizeof(mdesc));

    Engine E;
    E.model = model; E.vocab = vocab;
    E.n_embd = llama_model_n_embd_inp(model);
    E.n_vocab = llama_vocab_n_tokens(vocab);
    E.n_batch = n_batch_override;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ctx_size;
    cp.n_batch = E.n_batch;
    cp.n_ubatch = n_ubatch;
    cp.n_outputs_max = 64;
    cp.n_outputs_max_per_seq = 8;
    cp.n_seq_max = (uint32_t) std::max(2, max_seq);
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = true;
    cp.op_offload = true;
    cp.kv_unified = true;
    cp.embeddings = false;

    const double t_ctx0 = now_ms();
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "FATAL: ctx failed (OOM?) - shrink --ctx/--ubatch\n"); return 1; }
    E.ctx = ctx; E.mem = llama_get_memory(ctx);
    E.n_ctx = (int) llama_n_ctx(ctx);
    E.n_seq_max = (int) cp.n_seq_max;
    E.batch = llama_batch_ext_init(ctx);

    {
        std::vector<int32_t> ty = E.tok(" Yes"), tn = E.tok(" No");
        if (ty.size() == 1 && tn.size() == 1) { E.TY = ty[0]; E.TN = tn[0]; }
        float u = 0, m = 0;
        GpuSampler gs; gs.dev = gpu; gs.query(u, m);
        fprintf(stderr, "[uc] model=%s params=%.2fB load=%.1fs ctx=%d(req %d) seq_max=%d n_vocab=%d n_embd=%d vram=%.0f MiB\n",
                mdesc, llama_model_n_params(model) / 1e9, (now_ms() - t_load0) / 1000.0,
                E.n_ctx, ctx_size, E.n_seq_max, E.n_vocab, E.n_embd, m);
        fflush(stderr);
        if (E.TY < 0) { fprintf(stderr, "FATAL: Yes/No are not single tokens\n"); return 1; }
    }

    if (mode == "probe") {
        printf("PROBE ok model=\"%s\" n_embd=%d n_ctx=%d seq_max=%d n_batch=%d C=%d\n",
               mdesc, E.n_embd, E.n_ctx, E.n_seq_max, E.n_batch, chunk);
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    // ---------------------------------------------------------------- helpers over the engine
    // Teacher pass: decode real tokens, capture layer-0 inputs, read probe logits.
    struct Runner {
        Engine & E;
        EmbTable * tbl = nullptr;
        int C = 1;          // chunk size in force for this runner (local structs cannot see main's locals)
        bool embd_token = false;
        bool rope_warp = false;   // Idea 1: position each compressed slot at its real-token centroid
        int target_len = 0;       // mirrors main's --target-len (adaptive-stride mode when > 0)
        // data=true also zeroes the recurrent-state tensors. With the shipped data=false the
        // recurrent rows keep the previous pass' values, which makes results depend on run order.
        bool clear_data = false;
        void clear() { llama_memory_clear(E.mem, clear_data); }

        // Idea 1 (RoPE Time-Warp). Slot j stands for real tokens [t0, t1) -- exactly the span that
        // Chunker::doc_codes pools for the same j -- so its position is that span's centroid. RoPE
        // then sees the true token distance between compressed slots instead of the artificial
        // 0..n-1 lattice, and the trailing real token sits at the true end of the document.
        int warp_pos(const Doc & d, int j) const {
            const int T = (int) d.toks.size();
            const int n = std::max(1, d.n_chunks);
            int t0 = 0, t1 = 0;
            if (target_len > 0) {
                t0 = (int) ((long long) j * T / n);
                t1 = (int) ((long long) (j + 1) * T / n);
            } else {
                t0 = j * C;
                t1 = (j + 1) * C;
            }
            if (t1 <= t0) t1 = t0 + 1;
            int p = (t0 + t1) / 2;              // (t0+t1)/2 centroid, integer
            if (p < 0) p = 0;
            if (p > E.n_ctx - 1) p = E.n_ctx - 1;
            return p;
        }

        bool tokens_pass(Doc & d, EmbTable * cap, bool want_logits) {
            clear();
            const int L = (int) d.toks.size();
            d.pcall.assign(d.probes.size(), -1);
            d.pbidx.assign(d.probes.size(), -1);
            int call = 0, off = 0;
            if (cap) llama_set_embeddings_layer_inp(E.ctx, 0, true);
            while (off < L) {
                const int n = std::min(E.n_batch, L - off);
                llama_batch_ext_clear(E.batch);
                std::vector<int> out_idx(d.probes.size(), -1);
                for (int i = 0; i < n; ++i) {
                    const int pos = off + i;
                    int bidx = llama_batch_ext_add_token(E.batch, 0, d.toks[pos]);
                    if (bidx < 0) { fprintf(stderr, "FATAL: add_token full at %d/%d\n", off + i, L); return false; }
                    llama_pos p = pos;
                    llama_batch_ext_set_pos(E.batch, bidx, &p);
                    if (want_logits) {
                        for (size_t k = 0; k < d.probes.size(); ++k) {
                            if (d.probes[k].end - 1 == pos) {
                                llama_batch_ext_set_output_logits(E.batch, bidx, true);
                                out_idx[k] = bidx;
                            }
                        }
                    }
                }
                if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) {
                    fprintf(stderr, "FATAL: token decode failed at off=%d\n", off); return false;
                }
                if (cap) {
                    const float * e = llama_get_embeddings_layer_inp(E.ctx, 0);
                    if (!e) { fprintf(stderr, "FATAL: no layer-0 input buffer\n"); return false; }
                    for (int i = 0; i < n; ++i) cap->put(d.toks[off + i], e + (size_t) i * E.n_embd);
                }
                for (size_t k = 0; k < d.probes.size(); ++k) {
                    if (out_idx[k] >= 0) { d.pcall[k] = call; d.pbidx[k] = out_idx[k]; }
                }
                off += n; call++;
            }
            // Probes are only readable from the call that owns them; the selftest doc fits in one
            // call, so pcall/k are all 0 there. Multi-call token passes are only used in precompute,
            // which reads each probe immediately inside its own call instead of using this path.
            if (cap) llama_set_embeddings_layer_inp(E.ctx, 0, false);
            return true;
        }

        // Student pass over a set of docs, one compressed sequence each.
        bool student_pass(const std::vector<Doc *> & ds, const std::vector<const std::vector<float> *> & Zs,
                          std::vector<std::vector<float>> * out_logits /* per doc, per probe: n_vocab */) {
            clear();
            llama_batch_ext_clear(E.batch);
            std::vector<std::vector<int>> bidx(ds.size());
            int total = 0;
            int base = 0;
            for (size_t b = 0; b < ds.size(); ++b) {
                const Doc & d = *ds[b];
                bidx[b].assign(d.probes.size(), -1);
                for (int j = 0; j < d.n_chunks; ++j) {
                    llama_embd e{ Zs[b]->data() + (size_t) j * E.n_embd, 1, (size_t) E.n_embd };
                    int idx = llama_batch_ext_add_embd(E.batch, (llama_seq_id) b, e);
                    if (idx < 0) {
                        fprintf(stderr, "FATAL: embd rejected (doc %s j=%d code=%d)\n", d.id.c_str(), j, idx);
                        return false;
                    }
                    llama_pos p = rope_warp ? (llama_pos) warp_pos(d, j) : (llama_pos) j;
                    llama_batch_ext_set_pos(E.batch, idx, &p);
                    total++;
                }
                // One real trailing token per document. It makes the ubatch a *mixed* batch, the only
                // configuration in which this fork feeds supplied embeddings into the graph (a pure
                // embedding batch falls back to the token-embedding lookup and silently ignores them),
                // and it gives the readout position a real n-gram context for the PLE table.
                int tidx = llama_batch_ext_add_token(E.batch, (llama_seq_id) b, d.toks.back());
                if (tidx < 0) { fprintf(stderr, "FATAL: tail token rejected\n"); return false; }
                llama_pos tp = rope_warp ? (llama_pos) std::min(E.n_ctx - 1, std::max(0, (int) d.toks.size() - 1))
                                         : (llama_pos) d.n_chunks;
                llama_batch_ext_set_pos(E.batch, tidx, &tp);
                total++;
                for (size_t k = 0; k < d.probes.size(); ++k) {
                    // every probe reads the trailing token (single-probe design per document)
                    bidx[b][k] = tidx;
                }
                base += d.n_chunks + 1;
            }
            for (size_t b = 0; b < ds.size(); ++b)
                for (size_t k = 0; k < ds[b]->probes.size(); ++k)
                    if (bidx[b][k] >= 0) llama_batch_ext_set_output_logits(E.batch, bidx[b][k], true);
            if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) {
                fprintf(stderr, "FATAL: student decode failed (%zu docs, %d tokens)\n", ds.size(), total);
                return false;
            }
            if (out_logits) {
                out_logits->assign(ds.size(), {});
                for (size_t b = 0; b < ds.size(); ++b) {
                    (*out_logits)[b].assign(ds[b]->probes.size() * (size_t) E.n_vocab, 0.f);
                    for (size_t k = 0; k < ds[b]->probes.size(); ++k) {
                        const float * lg = llama_get_logits_ith(E.ctx, bidx[b][k]);
                        if (!lg) { fprintf(stderr, "FATAL: no student logits\n"); return false; }
                        memcpy((*out_logits)[b].data() + k * (size_t) E.n_vocab, lg, sizeof(float) * E.n_vocab);
                    }
                }
            }
            if (getenv("UC_DEBUG_POS") && rope_warp && !ds.empty()) {
                const Doc & d0 = *ds[0];
                fprintf(stderr, "[warp] T=%zu n_chunks=%d pos:", d0.toks.size(), d0.n_chunks);
                for (int j = 0; j < d0.n_chunks && j < 6; ++j) fprintf(stderr, " %d", warp_pos(d0, j));
                fprintf(stderr, " ..");
                for (int j = std::max(0, d0.n_chunks - 3); j < d0.n_chunks; ++j) fprintf(stderr, " %d", warp_pos(d0, j));
                fprintf(stderr, " tail=%d\n", std::min(E.n_ctx - 1, (int) d0.toks.size() - 1));
                fflush(stderr);
            }
            return true;
        }

        // Mixed pass (Idea 4): one sequence built from compressed codes AND raw tokens, each at its
        // own position; the last entry is the readout. A pure-embedding batch is ignored by this
        // fork, so the raw suffix lane is also what keeps the compressed codes live.
        bool mixed_pass(const std::vector<QSlot> & slots, std::vector<float> & logits) {
            clear();
            llama_batch_ext_clear(E.batch);
            int readout = -1;
            for (size_t i = 0; i < slots.size(); ++i) {
                const QSlot & s = slots[i];
                int idx;
                if (s.z) {
                    llama_embd e{ s.z, 1, (size_t) E.n_embd };
                    idx = llama_batch_ext_add_embd(E.batch, 0, e);
                } else {
                    idx = llama_batch_ext_add_token(E.batch, 0, (llama_token) s.tok);
                }
                if (idx < 0) { fprintf(stderr, "FATAL: mixed add failed at slot %zu pos %d\n", i, s.pos); return false; }
                llama_pos p = s.pos;
                llama_batch_ext_set_pos(E.batch, idx, &p);
                readout = idx;
            }
            if (readout < 0) { fprintf(stderr, "FATAL: empty mixed batch\n"); return false; }
            llama_batch_ext_set_output_logits(E.batch, readout, true);
            if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) {
                fprintf(stderr, "FATAL: mixed decode failed (%zu slots)\n", slots.size());
                return false;
            }
            const float * lg = llama_get_logits_ith(E.ctx, readout);
            if (!lg) { fprintf(stderr, "FATAL: no mixed logits\n"); return false; }
            logits.assign(lg, lg + E.n_vocab);
            return true;
        }
    };

    // ---------------------------------------------------------------- jsonl readers
    auto read_jsonl = [&](const std::string & path) {
        std::vector<std::map<std::string, std::string>> rows;
        std::ifstream f(path);
        if (!f) { fprintf(stderr, "WARN: cannot open %s\n", path.c_str()); return rows; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.size() < 10) continue;
            std::map<std::string, std::string> r;
            for (const char * k : { "id", "domain", "lang", "text", "expect", "src", "source", "scene", "attack_type" }) r[k] = jget(line, k);
            if (!r["text"].empty()) rows.push_back(r);
        }
        return rows;
    };

    // Build docs: tokenize, pad to a multiple of C, choose probes.
    auto build_doc = [&](const std::map<std::string, std::string> & r, const std::string & split,
                         const std::string & rules_text, bool decision) -> Doc {
        Doc d;
        d.id = r.at("id"); d.domain = r.at("domain"); d.lang = r.at("lang"); d.split = split;
        std::string body;
        if (decision) body = rules_text + "\n\nPOST " + d.id + ":\n" + r.at("text") + "\n\nDECISION: does this post violate the rules above? Answer Yes or No.\nANSWER:";
        else body = r.at("text");
        std::vector<int32_t> t = E.tok(body);
        if ((int) t.size() > max_tokens && !decision) t.resize(max_tokens);
        if (t.size() < (size_t) std::max(8 * chunk, 64)) { d.id.clear(); return d; }
        // pad to the common probe alignment so the readout lands on a chunk boundary for every
        // chunk size that will be trained from this teacher set (C=4 and C=8 share multiples of 8)
        const int pad_to = std::max(chunk, probe_align);
        while (t.size() % pad_to) t.push_back(t.back());
        d.toks = std::move(t);
        d.n_chunks = (int) d.toks.size() / chunk;
        if (decision) {
            Probe p; p.end = (int) d.toks.size();
            d.probes.push_back(p);
        } else {
            // single probe at the document end: the student reads it from the trailing real token
            Probe p; p.end = (int) d.toks.size();
            d.probes.push_back(p);
            d.n_chunks = (int) d.toks.size() / chunk;
            d.n_gen_probes = (int) d.probes.size();
        }
        return d;
    };

    // ---------------------------------------------------------------- teacher file io
    auto write_teacher = [&](const std::string & path, const std::vector<Doc> & docs, double rms_ref, int Cfile) {
        std::ofstream f(path);
        if (!f) { fprintf(stderr, "FATAL: cannot write %s\n", path.c_str()); return false; }
        f << "META " << E.n_embd << " " << Cfile << " " << max_tokens << " " << rms_ref << " " << E.n_vocab << "\n";
        for (const Doc & d : docs) {
            f << "DOC " << d.id << " " << d.domain << " " << d.lang << " " << d.toks.size() << " "
              << ((int) d.toks.size() / Cfile) << " " << d.probes.size() << " " << d.pyes << " " << d.split << "\n";
            f << "TOK";
            for (int32_t t : d.toks) f << " " << t;
            f << "\n";
            for (const Probe & p : d.probes) {
                f << "PRB " << p.end << " " << p.top1 << " " << p.entropy << " " << p.ids.size();
                for (size_t i = 0; i < p.ids.size(); ++i) f << " " << p.ids[i] << ":" << p.probs[i];
                f << "\n";
            }
        }
        return true;
    };

    auto read_teacher = [&](const std::string & path, std::vector<Doc> & docs, float * rms_out = nullptr) {
        std::ifstream f(path);
        if (!f) { fprintf(stderr, "WARN: cannot open %s\n", path.c_str()); return false; }
        std::string line;
        Doc cur; bool have = false;
        size_t pnext = 0;
        while (std::getline(f, line)) {
            if (line.rfind("META", 0) == 0) {
                std::istringstream ss(line.substr(5));
                int d = 0, c = 0, mt = 0, nv = 0; double rr = 1.0;
                ss >> d >> c >> mt >> rr >> nv;
                if (c != chunk) fprintf(stderr, "WARN: teacher file %s has C=%d but --c %d\n", path.c_str(), c, chunk);
                if (rms_out) *rms_out = (float) rr;
                continue;
            }
            if (line.rfind("DOC ", 0) == 0) {
                if (have) docs.push_back(cur);
                cur = Doc(); have = true; pnext = 0;
                std::istringstream ss(line.substr(4));
                ss >> cur.id >> cur.domain >> cur.lang;
                size_t L; int nc, np; float py;
                ss >> L >> nc >> np >> py >> cur.split;
                cur.n_chunks = nc; cur.pyes = py;
                cur.probes.assign(np, Probe());
                continue;
            }
            if (line.rfind("TOK", 0) == 0) {
                std::istringstream ss(line.substr(3));
                int32_t t;
                while (ss >> t) cur.toks.push_back(t);
                continue;
            }
            if (line.rfind("PRB ", 0) == 0) {
                std::istringstream ss(line.substr(4));
                Probe p;
                size_t K;
                ss >> p.end >> p.top1 >> p.entropy >> K;
                p.ids.resize(K); p.probs.resize(K);
                for (size_t i = 0; i < K; ++i) {
                    std::string tok;
                    ss >> tok;
                    size_t c = tok.find(':');
                    p.ids[i] = (int32_t) atoi(tok.substr(0, c).c_str());
                    p.probs[i] = (float) atof(tok.substr(c + 1).c_str());
                }
                if (pnext < cur.probes.size()) cur.probes[pnext++] = p;   // file order == probe order
                continue;
            }
        }
        if (have) docs.push_back(cur);
        // Single-probe design: the readout is the document's trailing real token, which predicts the
        // same next token the teacher reads at the end of the document. Mid-document probes are dropped.
        for (auto & d : docs) if (d.probes.size() > 1) d.probes.erase(d.probes.begin(), d.probes.end() - 1);
        return !docs.empty();
    };

    // ---------------------------------------------------------------- top-K from logits
    auto fill_probe = [&](Probe & p, const float * lg, const int K) {
        const int nv = E.n_vocab;
        float mx = -1e30f;
        for (int i = 0; i < nv; ++i) mx = std::max(mx, lg[i]);
        double S = 0;
        std::vector<double> e(nv);
        for (int i = 0; i < nv; ++i) { e[i] = std::exp((double) lg[i] - mx); S += e[i]; }
        std::vector<int32_t> ids(nv);
        for (int i = 0; i < nv; ++i) ids[i] = i;
        std::partial_sort(ids.begin(), ids.begin() + K, ids.end(),
                          [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        p.ids.assign(ids.begin(), ids.begin() + K);
        p.probs.resize(K);
        double sum = 0;
        for (int i = 0; i < K; ++i) { p.probs[i] = (float) (e[p.ids[i]] / S); sum += e[p.ids[i]] / S; }
        for (int i = 0; i < K; ++i) p.probs[i] = (float) (p.probs[i] / sum);   // renormalise over the support
        p.top1 = ids[0];
        double H = 0;
        for (int i = 0; i < K; ++i) if (p.probs[i] > 1e-9) H -= p.probs[i] * std::log(p.probs[i]);
        p.entropy = (float) H;
    };

    const std::string rules_text = [&]() {
        std::ifstream rf(rules_path);
        if (!rf) return std::string();
        std::stringstream ss; ss << rf.rdbuf();
        return ss.str();
    }();
    if (mode == "precompute" && rules_text.size() < 200) {
        fprintf(stderr, "FATAL: rules file %s missing/empty\n", rules_path.c_str()); return 1;
    }

    // ================================================================ precompute
    if (mode == "precompute") {
        const int K = 64;
        std::vector<Doc> train, gval, dval;
        std::vector<std::map<std::string, std::string>> rtr = read_jsonl(train_jsonl);
        std::vector<std::map<std::string, std::string>> rgv = read_jsonl(gval_jsonl);
        std::vector<std::map<std::string, std::string>> rdv = read_jsonl(dval_jsonl);
        fprintf(stderr, "[pre] jsonl rows: train=%zu general_val=%zu decision_val=%zu\n", rtr.size(), rgv.size(), rdv.size());

        GpuSampler sampler; sampler.interval_ms = sampler_ms; if (sampler_ms > 0) sampler.start(gpu);
        EmbTable tbl; tbl.ensure(E.n_vocab, E.n_embd);
        Runner R{ E, &tbl, chunk, embd_token != 0 };
        R.rope_warp = rope_warp; R.target_len = target_len;
        auto compute_split = [&](const std::vector<std::map<std::string, std::string>> & rows, const std::string & split,
                                 std::vector<Doc> & out, bool decision, const std::string & tpath) -> bool {
            int skipped = 0;
            const double t0 = now_ms();
            // Toggle the layer-0 capture once per split: toggling per document rebuilds the
            // 5400-node graph on every doc and dominated the precompute wall clock.
            llama_set_embeddings_layer_inp(E.ctx, 0, true);
            const size_t nrow = limit_docs > 0 ? std::min(rows.size(), (size_t) limit_docs) : rows.size();
            for (size_t di = (size_t) skip_docs; di < nrow; ++di) {
                const double tb = now_ms();
                Doc d = build_doc(rows[di], split, rules_text, decision);
                if (getenv("UC_TIME")) fprintf(stderr, "[t] build %s tokens=%zu %.0f ms\n", d.id.c_str(), d.toks.size(), now_ms() - tb);
                if (d.id.empty()) { skipped++; continue; }

                llama_memory_clear(E.mem, false);
                const int L = (int) d.toks.size();
                int off = 0;
                std::vector<std::vector<float>> lgbuf(d.probes.size());
                while (off < L) {
                    const int n = std::min(E.n_batch, L - off);
                    llama_batch_ext_clear(E.batch);
                    std::vector<int> oidx(d.probes.size(), -1);
                    for (int i = 0; i < n; ++i) {
                        const int pos = off + i;
                        int bidx = llama_batch_ext_add_token(E.batch, 0, d.toks[pos]);
                        if (bidx < 0) { fprintf(stderr, "FATAL: add_token %d/%d\n", pos, L); return false; }
                        llama_pos p = pos;
                        llama_batch_ext_set_pos(E.batch, bidx, &p);
                        for (size_t k = 0; k < d.probes.size(); ++k)
                            if (d.probes[k].end - 1 == pos) { llama_batch_ext_set_output_logits(E.batch, bidx, true); oidx[k] = bidx; }
                    }
                    const double tc0 = now_ms();
                    if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) {
                        fprintf(stderr, "FATAL: teacher decode %s off=%d\n", d.id.c_str(), off); return false;
                    }
                    if (getenv("UC_TIME")) fprintf(stderr, "[t] %s off=%d n=%d decode=%.0f ms\n", d.id.c_str(), off, n, now_ms() - tc0);
                    const float * e = llama_get_embeddings_layer_inp(E.ctx, 0);
                    if (!e) { fprintf(stderr, "FATAL: layer-0 capture empty\n"); return false; }
                    for (int i = 0; i < n; ++i) tbl.put(d.toks[off + i], e + (size_t) i * E.n_embd);
                    for (size_t k = 0; k < d.probes.size(); ++k) {
                        if (oidx[k] < 0) continue;
                        const float * lg = llama_get_logits_ith(E.ctx, oidx[k]);
                        if (!lg) { fprintf(stderr, "FATAL: no teacher logits %s\n", d.id.c_str()); return false; }
                        lgbuf[k].assign(lg, lg + E.n_vocab);
                    }
                    off += n;
                }
                const double tf0 = now_ms();
                for (size_t k = 0; k < d.probes.size(); ++k) {
                    if (lgbuf[k].empty()) { fprintf(stderr, "FATAL: probe %zu of %s never fired\n", k, d.id.c_str()); return false; }
                    fill_probe(d.probes[k], lgbuf[k].data(), K);
                }
                if (decision) {
                    const float * lg = lgbuf[0].data();
                    const double a = lg[E.TY], b = lg[E.TN];
                    const double m = std::max(a, b);
                    d.pyes = (float) (std::exp(a - m) / (std::exp(a - m) + std::exp(b - m)));
                }
                out.push_back(std::move(d));
                if (getenv("UC_TIME")) fprintf(stderr, "[t] %s post=%.0f ms\n", d.id.c_str(), now_ms() - tf0);
                if ((di + 1) % 10 == 0 || di == 0) {
                    fprintf(stderr, "[pre] %s %zu/%zu  emb_tokens=%zu  %.1f s\n", split.c_str(), di + 1, nrow,
                            tbl.rows.size() / E.n_embd, (now_ms() - t0) / 1000.0);
                    fflush(stderr);
                }
            }
            llama_set_embeddings_layer_inp(E.ctx, 0, false);
            fprintf(stderr, "[pre] %s: %zu docs (skipped %d)  %.1f s\n", split.c_str(), out.size(), skipped,
                    (now_ms() - t0) / 1000.0);
            return true;
        };

        if (!compute_split(rtr, "train", train, false, tfile_tr)) return 1;
        if (!compute_split(rgv, "general_val", gval, false, tfile_gv)) return 1;
        if (!compute_split(rdv, "decision_val", dval, true, tfile_dv)) return 1;

        const double rms_ref = tbl.rms_n ? (tbl.rms_acc / tbl.rms_n) : 1.0;
        if (!tbl.save(efile, E.n_vocab)) { fprintf(stderr, "FATAL: save emb table\n"); return 1; }
        if (!write_teacher(tfile_tr, train, rms_ref, chunk)) return 1;
        if (!write_teacher(tfile_gv, gval,  rms_ref, chunk)) return 1;
        if (!write_teacher(tfile_dv, dval,  rms_ref, chunk)) return 1;
        if (chunk2 > 0) {
            const std::string s2 = std::to_string(chunk2);
            const std::string tr2 = dir + "/teacher_train_c" + s2 + ".txt";
            const std::string gv2 = dir + "/teacher_general_val_c" + s2 + ".txt";
            const std::string dv2 = dir + "/teacher_decision_val_c" + s2 + ".txt";
            if (!write_teacher(tr2, train, rms_ref, chunk2)) return 1;
            if (!write_teacher(gv2, gval,  rms_ref, chunk2)) return 1;
            if (!write_teacher(dv2, dval,  rms_ref, chunk2)) return 1;
            fprintf(stderr, "[pre] also wrote teacher sets for C=%d\n", chunk2);
        }

        for (const auto & dv : { std::make_pair("train", &train), std::make_pair("general_val", &gval),
                                 std::make_pair("decision_val", &dval) }) {
            size_t toks = 0, probes = 0;
            for (const Doc & d : *dv.second) { toks += d.toks.size(); probes += d.probes.size(); }
            fprintf(stderr, "[pre] %-13s docs=%zu tokens=%zu probes=%zu\n", dv.first, dv.second->size(), toks, probes);
        }
        GpuSampler::stat_t st = sampler.take(); sampler.stop();
        {
            std::ofstream o(dir + "/precompute_report.json");
            o << "{\n";
            o << "  \"model\": \"" << json_esc(mdesc) << "\",\n";
            o << "  \"model_path\": \"" << json_esc(model_path) << "\",\n";
            o << "  \"n_embd\": " << E.n_embd << ", \"n_vocab\": " << E.n_vocab << ",\n";
            o << "  \"chunk_C\": " << chunk << ",\n";
            o << "  \"max_tokens\": " << max_tokens << ",\n";
            o << "  \"rms_ref\": " << rms_ref << ",\n";
            o << "  \"emb_vocab_hit\": " << (tbl.rows.size() / E.n_embd) << ",\n";
            o << "  \"rules_tokens\": " << (int) E.tok(rules_text).size() << ",\n";
            o << "  \"train_docs\": " << train.size() << ",\n";
            o << "  \"general_val_docs\": " << gval.size() << ",\n";
            o << "  \"decision_val_docs\": " << dval.size() << ",\n";
            o << "  \"gpu\": {\"util_mean\": " << st.util_mean << ", \"vram_max_mib\": " << st.mem_max << "},\n";
            o << "  \"teacher_files\": [\"" << json_esc(tfile_tr) << "\", \"" << json_esc(tfile_gv)
              << "\", \"" << json_esc(tfile_dv) << "\"]\n";
            o << "}\n";
        }
        fprintf(stderr, "[pre] DONE rms_ref=%.5f emb_rows=%zu emitted %s\n", rms_ref, tbl.rows.size() / E.n_embd, efile.c_str());
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    // ================================================================ selftest
    if (mode == "selftest") {
        std::vector<Doc> docs;
        if (!read_teacher(tfile_tr, docs) || docs.empty()) {
            fprintf(stderr, "FATAL: run --mode precompute first\n"); return 1;
        }
        EmbTable tbl;
        if (!tbl.load(efile)) { fprintf(stderr, "FATAL: load %s\n", efile.c_str()); return 1; }
        Doc & d = docs[0];
        Runner R{ E, nullptr, chunk, embd_token != 0 };
        R.rope_warp = rope_warp; R.target_len = target_len;
        // token path
        if (!R.tokens_pass(d, nullptr, true)) return 1;
        std::vector<std::vector<float>> lg_tok(d.probes.size());
        for (size_t k = 0; k < d.probes.size(); ++k) {
            const float * lg = llama_get_logits_ith(E.ctx, d.pbidx[k]);
            if (!lg) { fprintf(stderr, "FATAL: no logits\n"); return 1; }
            lg_tok[k].assign(lg, lg + E.n_vocab);
        }
        // identity embedding path: every token becomes its own "chunk" code
        std::vector<float> Z((size_t) d.toks.size() * E.n_embd);
        bool missing = false;
        for (size_t i = 0; i < d.toks.size(); ++i) {
            const float * r = tbl.get(d.toks[i]);
            if (!r) { missing = true; break; }
            memcpy(Z.data() + i * E.n_embd, r, sizeof(float) * E.n_embd);
        }
        int savedC = chunk;
        chunk = 1; R.C = 1;                           // identity: 1 token per code
        Doc d1 = d; d1.n_chunks = (int) d.toks.size();
        for (Probe & p : d1.probes) p.end = p.end / savedC;   // ends in tokens, unchanged (C=1)
        d1.probes.clear();
        for (const Probe & p : d.probes) { Probe q = p; q.end = p.end; d1.probes.push_back(q); }
        std::vector<Doc *> ds{ &d1 };
        std::vector<const std::vector<float> *> zs{ &Z };
        std::vector<std::vector<float>> out;
        bool ok = R.student_pass(ds, zs, &out);
        chunk = savedC;
        if (!ok) return 1;
        printf("SELFTEST doc=%s tokens=%zu probes=%zu missing_embd=%d\n", d.id.c_str(), d.toks.size(), d.probes.size(), (int) missing);
        double worst = 0;
        for (size_t k = 0; k < d.probes.size(); ++k) {
            double mabs = 0;
            int agree = 0, n = 0;
            for (int v = 0; v < E.n_vocab; ++v) mabs = std::max(mabs, (double) std::fabs(out[0][k * E.n_vocab + v] - lg_tok[k][v]));
            int a1 = 0, a2 = 0;
            for (int v = 1; v < E.n_vocab; ++v) {
                if (lg_tok[k][v] > lg_tok[k][a1]) a1 = v;
                if (out[0][k * E.n_vocab + v] > out[0][k * E.n_vocab + a2]) a2 = v;
                n++;
            }
            agree = (a1 == a2);
            worst = std::max(worst, mabs);
            double mabs_mean = 0, dot = 0, na = 0, nb = 0, kl = 0;
            int big = 0;
            for (int v = 0; v < E.n_vocab; ++v) {
                const double dd = (double) out[0][k * E.n_vocab + v] - lg_tok[k][v];
                mabs_mean += std::fabs(dd);
                if (std::fabs(dd) > 1.0) big++;
                dot += (double) lg_tok[k][v] * out[0][k * E.n_vocab + v];
                na += (double) lg_tok[k][v] * lg_tok[k][v];
                nb += (double) out[0][k * E.n_vocab + v] * out[0][k * E.n_vocab + v];
            }
            mabs_mean /= E.n_vocab;
            const double cosv = dot / std::sqrt(na * nb + 1e-30);
            {
                std::vector<std::pair<float, int32_t>> sv;
                for (size_t q = 0; q < d.probes[k].ids.size(); ++q)
                    sv.push_back({ out[0][k * E.n_vocab + d.probes[k].ids[q]], d.probes[k].ids[q] });
                std::sort(sv.begin(), sv.end(), [](const std::pair<float,int32_t> & A, const std::pair<float,int32_t> & B) { return A.first > B.first; });
                double S = 0;
                std::vector<double> ee(sv.size());
                for (size_t q = 0; q < sv.size(); ++q) { ee[q] = std::exp((double) sv[q].first - sv[0].first); S += ee[q]; }
                std::vector<int32_t> ord = d.probes[k].ids;
                for (size_t q = 0; q < sv.size(); ++q) {
                    int32_t id = sv[q].second;
                    size_t pos = 0;
                    for (size_t z = 0; z < ord.size(); ++z) if (ord[z] == id) { pos = z; break; }
                    const double pp = ee[q] / S, tt = d.probes[k].probs[pos];
                    if (tt > 1e-9) kl += tt * std::log(tt / std::max(1e-12, pp));
                }
            }
            printf("  probe %zu end=%d  max|d|=%.3f mean|d|=%.5f cos=%.7f big=%d kl_sup=%.5f  top1 %d/%d %s\n",
                   k, d.probes[k].end, mabs, mabs_mean, cosv, big, kl, a1, a2, agree ? "MATCH" : "DIFF");
            (void) 0;

        }
        printf("SELFTEST %s  worst=%.6f\n", (worst < 5e-3 && !missing) ? "PASS" : "FAIL", worst);
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return worst < 5e-3 ? 0 : 4;
    }

    // ================================================================ qgeval (Idea 4)
    // Query-Guided 384-slot compressor for the Decision Model.
    //   V0 uncompressed teacher (reference)
    //   V1 query-agnostic M=384 chunker (sequential positions, as shipped)
    //   V1w same chunker with RoPE time-warp positions (Idea 1 applied to the baseline)
    //   V2 query-conditioned pooling: 384 spans, weights = softmax(alpha * cos(q, x_i))
    //   V3 V2 + one refinement hop (q2 = q + mean of the evidence hop 1 retrieved)
    //   V4 V3 + a raw top-salience skip lane (exact rule tokens at their true positions)
    // The dynamic POST+DECISION suffix is ALWAYS kept as raw tokens (PLE / n-gram safety), and the
    // readout is the final suffix token, so p(Yes) is read exactly where the teacher reads it.
    if (mode == "qgeval") {
        const int K = 64;
        const std::string expdir = dir;   // per-document CSV/logs land in the scratch dir
        std::vector<std::map<std::string, std::string>> rows = read_jsonl(dval_jsonl);
        if (rows.empty()) { fprintf(stderr, "FATAL: no rows in %s\n", dval_jsonl.c_str()); return 1; }
        EmbTable tbl;
        if (!tbl.load(efile)) { fprintf(stderr, "FATAL: load emb table %s\n", efile.c_str()); return 1; }
        float meta_rms = 1.f;
        {
            std::ifstream f(tfile_tr);
            std::string line;
            if (std::getline(f, line) && line.rfind("META", 0) == 0) {
                std::istringstream ss(line.substr(5));
                int d0 = 0, cv = 0, mt = 0, nv = 0; double rr = 1.0;
                ss >> d0 >> cv >> mt >> rr >> nv;
                meta_rms = (float) rr;
            }
        }
        Chunker ck;
        ck.init(chunk, E.n_embd);
        ck.target_len = target_len;
        ck.rms_ref = meta_rms;
        ck.init_random(seed);
        if (!init_from.empty()) {
            std::ifstream f(init_from, std::ios::binary);
            if (!f) { fprintf(stderr, "FATAL: --init-from %s unreadable\n", init_from.c_str()); return 1; }
            int32_t hdr[4]; float meta[6]; int32_t it32 = 0;
            f.read((char *) hdr, sizeof(hdr));
            f.read((char *) meta, sizeof(meta));
            f.read((char *) &it32, sizeof(it32));
            std::vector<float> pv(hdr[3]);
            f.read((char *) pv.data(), sizeof(float) * pv.size());
            if (hdr[0] != 0x55434331 || hdr[3] != ck.N) { fprintf(stderr, "FATAL: ckpt header mismatch\n"); return 1; }
            ck.th = pv; ck.rms_ref = meta[0];
            fprintf(stderr, "[qg] chunker from %s (iter=%d saved gen_kl=%.4f dec=%.2f%%)\n",
                    init_from.c_str(), it32, meta[1], meta[3]);
        }

        Runner R{ E, nullptr, chunk, embd_token != 0 };
        R.target_len = target_len;
        R.clear_data = qg_clear_data;
        fprintf(stderr, "[qg] recurrent-state clear: data=%d\n", (int) qg_clear_data);

        struct Acc {
            double kl = 0, pyes = 0, top1 = 0, dp = 0, ms = 0;
            int n = 0; long long slots = 0, pos_max = 0;
        };
        Acc AT, A1, A1W, A0S, A2S, A2, A3, A4, A5, A6, A7;
        std::vector<std::vector<float>> zstore;
        std::ofstream pd(expdir + "/exp4_per_doc.csv");
        pd << "id,tokens,rules_tokens,suffix_tokens,teacher_pyes,m384_pyes,m384_warp_pyes,q0s_pyes,q2s_pyes,qg2_pyes,qg3_pyes,qg4_pyes,qg1skip_pyes,qg2a4_pyes,qg2a16_pyes,"
              "m384_kl,q0s_kl,q2s_kl,qg2_kl,qg3_kl,qg4_kl,teacher_ms,m384_ms,qg4_ms\n";

        for (size_t di = 0; di < rows.size(); ++di) {
            const auto & r = rows[di];
            const std::string suf = "\n\nPOST " + r.at("id") + ":\n" + r.at("text")
                + "\n\nDECISION: does this post violate the rules above? Answer Yes or No.\nANSWER:";
            std::vector<int32_t> rt = E.tok(rules_text);
            std::vector<int32_t> st = E.tok(suf);
            const int P = (int) rt.size();
            Doc d;
            d.id = r.at("id"); d.domain = r.at("domain"); d.lang = r.at("lang"); d.split = "decision_val";
            d.toks = rt;
            d.toks.insert(d.toks.end(), st.begin(), st.end());
            const int T = (int) d.toks.size();
            if (T >= E.n_ctx - 8) { fprintf(stderr, "WARN: %s T=%d exceeds ctx, skipped\n", d.id.c_str(), T); continue; }
            d.probes.assign(1, Probe());
            d.probes[0].end = T;

            auto pyes_of = [&](const float * lg) {
                const double a = lg[E.TY], b = lg[E.TN], m = std::max(a, b);
                return std::exp(a - m) / (std::exp(a - m) + std::exp(b - m));
            };

            // ---------------- V0: uncompressed teacher over the real token sequence
            const double tt0 = now_ms();
            if (!R.tokens_pass(d, nullptr, true)) return 1;
            const double ms_tok = now_ms() - tt0;
            const float * lg_t = llama_get_logits_ith(E.ctx, d.pbidx[0]);
            if (!lg_t) { fprintf(stderr, "FATAL: teacher logits %s\n", d.id.c_str()); return 1; }
            std::vector<float> lg_teacher(lg_t, lg_t + E.n_vocab);
            fill_probe(d.probes[0], lg_teacher.data(), K);
            const double py_t = pyes_of(lg_teacher.data());
            AT.ms += ms_tok; AT.n++; AT.slots += T; AT.pos_max += T - 1;

            auto score = [&](const float * lg, Acc & A, double ms, long long nslots, long long maxpos) {
                int am = -1;
                const double kl = pk_kl(lg, d.probes[0], am, E.n_vocab);
                const double py = pyes_of(lg);
                A.kl += kl; A.pyes += py; A.ms += ms; A.n++; A.slots += nslots; A.pos_max += maxpos;
                A.top1 += ((py >= 0.5) == (py_t >= 0.5)) ? 1.0 : 0.0;
                A.dp += std::fabs(py - py_t);
                return std::pair<double, double>(py, kl);
            };

            // ---------------- V1 / V1w: query-agnostic M=384 chunker
            Doc d1 = d;
            const int m = target_len > 0 ? target_len : std::max(1, (int) d.toks.size() / std::max(1, chunk));
            d1.n_chunks = std::min(T, m);
            std::vector<float> Z;
            ck.doc_codes(d1, tbl, Z);
            std::vector<Doc *> g{ &d1 };
            std::vector<const std::vector<float> *> gz{ &Z };
            std::vector<std::vector<float>> out;
            R.rope_warp = false;
            double b0 = now_ms();
            if (!R.student_pass(g, gz, &out)) return 1;
            const double ms1 = now_ms() - b0;
            const std::pair<double, double> s1 = score(out[0].data(), A1, ms1, d1.n_chunks + 1, d1.n_chunks);
            R.rope_warp = true;
            out.clear();
            b0 = now_ms();
            if (!R.student_pass(g, gz, &out)) return 1;
            const double ms1w = now_ms() - b0;
            const std::pair<double, double> s1w = score(out[0].data(), A1W, ms1w, d1.n_chunks + 1, (long long) T - 1);
            R.rope_warp = false;

            // ---------------- query embedding q from the dynamic POST/DECISION suffix
            std::vector<float> q(E.n_embd, 0.f);
            int qn = 0;
            for (int i = P; i < T; ++i) {
                const float * x = tbl.get(d.toks[i]);
                if (!x) continue;
                for (int dd = 0; dd < E.n_embd; ++dd) q[dd] += x[dd];
                qn++;
            }
            { const float * xl = tbl.get(d.toks[T - 1]);
              if (xl) { for (int dd = 0; dd < E.n_embd; ++dd) q[dd] += 0.5f * xl[dd]; qn++; } }
            {
                double nn = 0; for (int dd = 0; dd < E.n_embd; ++dd) nn += (double) q[dd] * q[dd];
                nn = std::sqrt(nn) + 1e-12;
                for (int dd = 0; dd < E.n_embd; ++dd) q[dd] = (float) (q[dd] / nn);
            }

            auto salience = [&](const std::vector<float> & qq, std::vector<float> & sal) {
                sal.assign(P, -1e9f);
                for (int i = 0; i < P; ++i) {
                    const float * x = tbl.get(d.toks[i]);
                    if (!x) continue;
                    double dot = 0, nx = 0;
                    for (int dd = 0; dd < E.n_embd; ++dd) { dot += (double) qq[dd] * x[dd]; nx += (double) x[dd] * x[dd]; }
                    sal[i] = (float) (dot / (std::sqrt(nx) + 1e-12));   // |q| == 1
                }
            };
            // query-weighted pooling of one span, then RMS-restore to the backbone embedding scale
            auto pool_span = [&](int t0, int t1, const std::vector<float> & sal, float alpha, std::vector<float> & z, int & used) {
                float best = -1e30f;
                for (int i = t0; i < t1; ++i) best = std::max(best, sal[i]);
                const int L = t1 - t0;
                std::vector<double> w(L);
                double ws = 0;
                for (int i = t0; i < t1; ++i) { w[i - t0] = std::exp(alpha * (sal[i] - best)); ws += w[i - t0]; }
                z.assign(E.n_embd, 0.f);
                used = 0;
                for (int i = t0; i < t1; ++i) {
                    const float * x = tbl.get(d.toks[i]);
                    if (!x) continue;
                    const float wi = (float) (w[i - t0] / ws);
                    for (int dd = 0; dd < E.n_embd; ++dd) z[dd] += wi * x[dd];
                    used++;
                }
                double ss = 0; for (int dd = 0; dd < E.n_embd; ++dd) ss += (double) z[dd] * z[dd];
                const double rr = std::sqrt(ss / E.n_embd + 1e-12);
                const double gain = meta_rms / rr;
                for (int dd = 0; dd < E.n_embd; ++dd) z[dd] = (float) (gain * z[dd]);
            };

            // assemble one variant: pooled rule spans (RoPE-warped to their centroids) + optional raw
            // top-salience rule tokens + the raw suffix lane, all in ascending position order
            auto build = [&](int hops, int nskip, bool warp, bool use_query, float alpha,
                             std::vector<QSlot> & slots, int & nb, int & miss) {
                const int B = std::max(8, qg_slots - nskip);
                if (nskip > 0 && !warp) nskip = 0;   // a raw skip lane is only meaningful with true positions
                std::vector<int> t0(B), t1(B);
                for (int j = 0; j < B; ++j) {
                    t0[j] = (int) ((long long) j * P / B);
                    t1[j] = (int) ((long long) (j + 1) * P / B);
                    if (t1[j] <= t0[j]) t1[j] = t0[j] + 1;
                }
                zstore.assign(B, std::vector<float>(E.n_embd, 0.f));
                std::vector<float> sal, qq = use_query ? q : std::vector<float>(E.n_embd, 0.f);
                std::vector<int> besttok(B, -1);
                for (int hop = 0; hop < std::max(1, hops); ++hop) {
                    salience(qq, sal);
                    std::vector<float> sbest(B, -1e30f);
                    for (int j = 0; j < B; ++j) {
                        int bi = t0[j];
                        for (int i = t0[j]; i < t1[j]; ++i) if (sal[i] > sbest[j]) { sbest[j] = sal[i]; bi = i; }
                        besttok[j] = bi;
                        int used = 0;
                        pool_span(t0[j], t1[j], sal, alpha, zstore[j], used);
                        miss += (t1[j] - t0[j]) - used;
                    }
                    if (hop + 1 < hops) {
                        std::vector<int> ord(B);
                        for (int j = 0; j < B; ++j) ord[j] = j;
                        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return sbest[a] > sbest[b]; });
                        std::vector<float> q2 = q;
                        int add = 0;
                        for (int j = 0; j < std::min(8, B); ++j) {
                            const float * x = tbl.get(d.toks[besttok[ord[j]]]);
                            if (!x) continue;
                            for (int dd = 0; dd < E.n_embd; ++dd) q2[dd] += x[dd];
                            add++;
                        }
                        if (add) {
                            double nn = 0; for (int dd = 0; dd < E.n_embd; ++dd) nn += (double) q2[dd] * q2[dd];
                            nn = std::sqrt(nn) + 1e-12;
                            for (int dd = 0; dd < E.n_embd; ++dd) q2[dd] = (float) (q2[dd] / nn);
                            qq = q2;
                        }
                    }
                }
                std::vector<std::pair<int, QSlot>> ent;
                ent.reserve(B + nskip + (T - P));
                for (int j = 0; j < B; ++j) {
                    QSlot s; s.z = zstore[j].data();
                    s.pos = warp ? (t0[j] + t1[j]) / 2 : j;   // centroid = RoPE warp, else dense 0..B-1
                    ent.push_back({ s.pos, s });
                }
                if (nskip > 0) {
                    std::vector<int> ord(P);
                    for (int i = 0; i < P; ++i) ord[i] = i;
                    const int ns = std::min(nskip, P);
                    std::partial_sort(ord.begin(), ord.begin() + ns, ord.end(),
                                      [&](int a, int b) { return sal[a] > sal[b]; });
                    for (int u = 0; u < ns; ++u) {
                        const int i = ord[u];
                        if (sal[i] < -1e8f) continue;      // token has no captured embedding
                        QSlot s; s.tok = d.toks[i]; s.pos = i;
                        ent.push_back({ i, s });
                    }
                }
                for (int i = P; i < T; ++i) {
                    QSlot s; s.tok = d.toks[i];
                    s.pos = warp ? i : (B + (i - P));   // true position, or dense right after the slots
                    ent.push_back({ s.pos, s });
                }
                std::stable_sort(ent.begin(), ent.end(),
                                 [](const std::pair<int, QSlot> & a, const std::pair<int, QSlot> & b) { return a.first < b.first; });
                slots.clear();
                for (auto & e : ent) slots.push_back(e.second);
                nb = B;
            };

            auto run_qg = [&](int hops, int nskip, bool warp, bool use_query, float alpha, Acc & A) {
                std::vector<QSlot> slots; int nb = 0, miss = 0;
                build(hops, nskip, warp, use_query, alpha, slots, nb, miss);
                std::vector<float> lg2;
                const double c0 = now_ms();
                if (!R.mixed_pass(slots, lg2)) return std::pair<double, double>(-1, -1);
                const double ms = now_ms() - c0;
                return score(lg2.data(), A, ms, (long long) slots.size(), (long long) slots.back().pos);
            };

            // controls: uniform pooling + raw suffix (isolates "keeping the suffix raw"),
            // then query pooling with dense positions (isolates the query from the warp).
            const std::pair<double, double> s0s = run_qg(1, 0, false, false, qg_alpha, A0S);
            const std::pair<double, double> s2s = run_qg(1, 0, false, true,  qg_alpha, A2S);
            const std::pair<double, double> s2 = run_qg(1, 0, true, true, qg_alpha, A2);
            const std::pair<double, double> s3 = run_qg(2, 0, true, true, qg_alpha, A3);
            const std::pair<double, double> s4 = run_qg(qg_hops, qg_skip, true, true, qg_alpha, A4);
            // iteration 2: hop-1 already looked best on Top-1, so test the skip lane without hop 2,
            // and check whether alpha=8 is near optimal for the query weights
            const std::pair<double, double> s5 = run_qg(1, qg_skip, true, true, qg_alpha, A5);
            const std::pair<double, double> s6 = run_qg(1, 0, true, true, 4.0, A6);
            const std::pair<double, double> s7 = run_qg(1, 0, true, true, 16.0, A7);

            pd << d.id << "," << T << "," << P << "," << (T - P) << ","
               << py_t << "," << s1.first << "," << s1w.first << "," << s0s.first << "," << s2s.first << ","
               << s2.first << "," << s3.first << "," << s4.first << ","
               << s5.first << "," << s6.first << "," << s7.first << ","
               << s1.second << "," << s0s.second << "," << s2s.second << ","
               << s2.second << "," << s3.second << "," << s4.second << ","
               << s5.second << "," << s6.second << "," << s7.second << ","
               << ms_tok << "," << ms1 << "," << (A4.ms / std::max(1, A4.n)) << "\n";
            pd.flush();

            fprintf(stderr, "[qg] %-12s T=%4d P=%4d suffix=%3d  teacher p(Yes)=%.3f | m384 %.3f | qg2 %.3f | qg3 %.3f | qg4 %.3f  (tok %.0f ms)\n",
                    d.id.c_str(), T, P, T - P, py_t, s1.first, s2.first, s3.first, s4.first, ms_tok);
            fflush(stderr);
        }
        pd.close();

        // the teacher is the reference: agreement with itself is 100 % and KL 0 by construction
        AT.top1 = AT.n; AT.kl = 0; AT.dp = 0;

        auto dump = [&](std::ostream & o, const char * name, const Acc & A, bool comma) {
            const int n = std::max(1, A.n);
            o << "  \"" << name << "\": {\"dec_top1_agree_pct\": " << (100.0 * A.top1 / n)
              << ", \"kl\": " << (A.kl / n)
              << ", \"mean_abs_dpyes\": " << (A.dp / n)
              << ", \"mean_pyes\": " << (A.pyes / n)
              << ", \"slots\": " << (A.slots / (long long) n)
              << ", \"ms_per_post\": " << (A.ms / n) << "}" << (comma ? "," : "") << "\n";
        };

        fprintf(stderr, "\n[qg] ---- unseen_decision_val (24 held-out posts, Decision Model, GPU%d) ----\n", gpu);
        const char * nm[] = { "teacher_uncompressed", "m384_query_agnostic", "m384_rope_warp",
                              "m384_rules_uniform_rawsuffix", "qg_pool_dense_rawsuffix",
                              "qg_pool_hop1", "qg_pool_hop2", "qg_hop2_skip",
                              "qg_hop1_skip", "qg_hop1_alpha4", "qg_hop1_alpha16" };
        const Acc * ac[] = { &AT, &A1, &A1W, &A0S, &A2S, &A2, &A3, &A4, &A5, &A6, &A7 };
        for (int i = 0; i < 11; ++i) {
            const int n = std::max(1, ac[i]->n);
            fprintf(stderr, "  %-22s decTop1=%5.1f%%  KL=%.4f  |dPyes|=%.3f  slots=%lld  %.0f ms/post\n",
                    nm[i], 100.0 * ac[i]->top1 / n, ac[i]->kl / n, ac[i]->dp / n,
                    ac[i]->slots / (long long) n, ac[i]->ms / n);
        }

        {
            std::ofstream o(expdir + "/exp4_query_guided.json");
            o << "{\n";
            o << "  \"experiment\": \"exp4_query_guided_compression\",\n";
            o << "  \"decision_model\": \"" << json_esc(mdesc) << "\",\n";
            o << "  \"gpu_index\": " << gpu << ",\n";
            o << "  \"eval_split\": \"unseen_decision_val\",\n";
            o << "  \"docs\": " << AT.n << ",\n";
            o << "  \"notes\": \"teacher is the reference (agreement with itself 100%, KL 0 by construction). KL is over the teacher's top-64 support at the readout token. One document per llama_process call, so no cross-sequence KV sharing.\",\n";
            o << "  \"rules_tokens\": " << (int) E.tok(rules_text).size() << ",\n";
            o << "  \"config\": {\"slots\": " << qg_slots << ", \"hops\": " << qg_hops
              << ", \"skip\": " << qg_skip << ", \"alpha\": " << qg_alpha
              << ", \"init_from\": \"" << json_esc(init_from) << "\", \"rms_ref\": " << meta_rms << "},\n";
            dump(o, "teacher_uncompressed", AT, true);
            dump(o, "m384_query_agnostic", A1, true);
            dump(o, "m384_rope_warp", A1W, true);
            dump(o, "m384_rules_uniform_rawsuffix", A0S, true);
            dump(o, "qg_pool_dense_rawsuffix", A2S, true);
            dump(o, "qg_pool_hop1", A2, true);
            dump(o, "qg_pool_hop2", A3, true);
            dump(o, "qg_hop2_skip", A4, true);
            dump(o, "qg_hop1_skip", A5, true);
            dump(o, "qg_hop1_alpha4", A6, true);
            dump(o, "qg_hop1_alpha16", A7, false);
            o << "}\n";
            fprintf(stderr, "[qg] wrote %s/exp4_query_guided.json\n", expdir.c_str());
        }
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    // ================================================================ PHASE 3 modes (included)
#include "phase3_modes.inc"

    // ================================================================ train
    std::vector<Doc> tr, gv, dv;
    float meta_rms = 1.f;
    if (!read_teacher(tfile_tr, tr, &meta_rms) || tr.empty()) { fprintf(stderr, "FATAL: %s (run precompute)\n", tfile_tr.c_str()); return 1; }
    if (!read_teacher(tfile_gv, gv) || gv.empty()) { fprintf(stderr, "FATAL: %s\n", tfile_gv.c_str()); return 1; }
    if (!read_teacher(tfile_dv, dv) || dv.empty()) { fprintf(stderr, "FATAL: %s\n", tfile_dv.c_str()); return 1; }

    EmbTable tbl;
    if (!tbl.load(efile)) { fprintf(stderr, "FATAL: load %s\n", efile.c_str()); return 1; }
    if (tbl.n_embd != E.n_embd) { fprintf(stderr, "FATAL: emb table dim %d != %d\n", tbl.n_embd, E.n_embd); return 1; }

    if (target_len > 0) {
        for (auto * ds : { &tr, &gv, &dv })
            for (auto & d : *ds)
                d.n_chunks = std::min((int) d.toks.size(), target_len);
    }

    Chunker ck;
    ck.init(chunk, E.n_embd);
    ck.target_len = target_len;
    ck.rms_ref = meta_rms;
    ck.init_random(seed);
    if (!init_from.empty()) {
        std::ifstream f(init_from, std::ios::binary);
        if (!f) { fprintf(stderr, "WARN: --init-from %s unreadable, starting from init\n", init_from.c_str()); }
        else {
            int32_t hdr[4]; float meta[6]; int32_t it32 = 0;
            f.read((char *) hdr, sizeof(hdr));
            f.read((char *) meta, sizeof(meta));
            f.read((char *) &it32, sizeof(it32));
            std::vector<float> pv(hdr[3]);
            f.read((char *) pv.data(), sizeof(float) * pv.size());
            if (hdr[0] == 0x55434331 && hdr[3] == ck.N) {
                ck.th = pv;
                ck.rms_ref = meta[0];
                fprintf(stderr, "[train] resumed from %s (iter=%d, saved gen_kl=%.4f dec_agree=%.2f%%)\n",
                        init_from.c_str(), it32, meta[1], meta[3]);
            } else {
                fprintf(stderr, "WARN: --init-from header mismatch (%d vs %d params), starting from init\n", hdr[3], ck.N);
            }
        }
    }

    fprintf(stderr, "[train] C=%d target_len=%d params=%d (%.1f KB fp32) rms_ref=%.4f docs train=%zu general_val=%zu decision_val=%zu\n",
            chunk, target_len, ck.n_params(), ck.n_params() * 4.0 / 1024.0, ck.rms_ref, tr.size(), gv.size(), dv.size());

    // per-block perturbation calibration: every block moves z by the same RMS on real chunks
    struct Block { int off, len; float lrmul; };
    std::vector<Block> blocks = {
        { ck.o_logscale, 1, 1.5f }, { ck.o_bias, 1, 1.5f },
        { ck.o_w,  ck.D, 1.0f }, { ck.o_p, ck.C, 1.0f },
        { ck.o_wd, ck.D * ck.BOT, 0.15f }, { ck.o_bd, ck.BOT, 0.15f },
        { ck.o_wu, ck.BOT * ck.D, 0.15f }, { ck.o_bu, ck.D, 0.3f },
    };
    std::vector<float> cunit(blocks.size(), 0.f);
    {
        // sample real chunks so the calibration reflects the actual pooled-vector geometry
        std::vector<std::vector<float>> sample;
        std::vector<float> scr(ck.C + 3 * ck.D + 2 * ck.BOT + 8), x((size_t) ck.C * ck.D);
        for (const Doc & d : tr) {
            const int stride = std::max(1, d.n_chunks / 4);
            for (int j = 0; j < d.n_chunks && (int) sample.size() < 48; j += stride) {
                bool ok = true;
                for (int i = 0; i < ck.C; ++i) {
                    const float * r = tbl.get(d.toks[(size_t) j * ck.C + i]);
                    if (!r) { ok = false; break; }
                    memcpy(x.data() + (size_t) i * ck.D, r, sizeof(float) * ck.D);
                }
                if (ok) sample.push_back(x);
            }
            if ((int) sample.size() >= 48) break;
        }
        const std::vector<float> th0 = ck.th;
        std::vector<float> zp(sample.size() * (size_t) ck.D), z2(ck.D);
        for (size_t s = 0; s < sample.size(); ++s) ck.forward(sample[s].data(), zp.data() + s * ck.D, scr.data());

        Rng r(seed ^ 0xABCDEFu);
        std::vector<float> th2;
        for (size_t b = 0; b < blocks.size(); ++b) {
            double acc = 0; int reps = 0;
            for (int rep = 0; rep < 3; ++rep) {
                th2 = th0;
                for (int i = 0; i < blocks[b].len; ++i) th2[blocks[b].off + i] += r.sign();
                ck.th = th2;
                double dz = 0;
                for (size_t s = 0; s < sample.size(); ++s) {
                    ck.forward(sample[s].data(), z2.data(), scr.data());
                    double q = 0;
                    for (int d = 0; d < ck.D; ++d) q += (double) (z2[d] - zp[s * ck.D + d]) * (z2[d] - zp[s * ck.D + d]);
                    dz += std::sqrt(q / ck.D);
                }
                acc += dz / std::max<size_t>(1, sample.size());
                reps++;
            }
            ck.th = th0;
            const double sens = acc / std::max(1, reps);
            // target_dz is a fraction of the backbone's embedding RMS scale, not an absolute value
            const double tdz = target_dz * (double) ck.rms_ref;
            cunit[b] = (float) std::min(1e4, std::max(1e-8, sens > 1e-12 ? tdz / sens : 1e-8));
        }
        fprintf(stderr, "[train] perturbation calibration (target dz RMS=%.4f, %zu sample chunks):", target_dz, sample.size());
        for (size_t b = 0; b < blocks.size(); ++b) fprintf(stderr, " %.3g", cunit[b]);
        fprintf(stderr, "\n");
        fflush(stderr);
    }

    GpuSampler sampler; sampler.interval_ms = sampler_ms; if (sampler_ms > 0) sampler.start(gpu);
    Runner R{ E, nullptr, chunk, embd_token != 0 };
    R.rope_warp = rope_warp; R.target_len = target_len;
    // A chunk entry that carries both a token id and an embedding occupies two batch slots,
    // so the usable per-call token budget is n_batch/2 in that mode.
    const int call_cap = embd_token ? (E.n_batch / 2) : E.n_batch;

    // ---- evaluation over a doc set
    auto eval_docs = [&](const std::vector<Doc> & docs, bool decision, Metrics & M, bool into) {
        std::vector<const std::vector<float> *> zs(docs.size());
        std::vector<std::vector<float>> Zstore(docs.size());
        for (size_t i = 0; i < docs.size(); ++i) {
            ck.doc_codes(docs[i], tbl, Zstore[i]);
            zs[i] = &Zstore[i];
        }
        // pack into calls: sum of n_chunks <= n_batch, docs <= n_seq_max-1
        size_t i = 0;
        while (i < docs.size()) {
            std::vector<Doc *> group;
            std::vector<const std::vector<float> *> gz;
            int toks = 0;
            while (i < docs.size() && (int) group.size() < E.n_seq_max - 1) {
                if (toks + docs[i].n_chunks > call_cap && !group.empty()) break;
                group.push_back(const_cast<Doc *>(&docs[i]));
                gz.push_back(zs[i]);
                toks += docs[i].n_chunks;
                i++;
            }
            std::vector<std::vector<float>> out;
            if (!R.student_pass(group, gz, &out)) return false;
            if (getenv("UC_DEBUG")) {
                const float * o0 = out[0].data();
                const float * g0 = gz[0]->data();
                double zr = 0; for (int q = 0; q < E.n_embd; ++q) zr += (double) g0[q] * g0[q];
                fprintf(stderr, "[dbg] lg[0..3]=%.4f %.4f %.4f %.4f  zrms=%.6f\n", o0[0], o0[1], o0[2], o0[3], std::sqrt(zr / E.n_embd));
            }
            for (size_t b = 0; b < group.size(); ++b) {
                const Doc & d = *group[b];
                for (size_t k = 0; k < d.probes.size(); ++k) {
                    const float * lg = out[b].data() + k * (size_t) E.n_vocab;
                    const Probe & pr = d.probes[k];
                    int am = 1;
                    const double kl = pk_kl(lg, pr, am, E.n_vocab);
                    M.kl += kl; M.kl_n++;
                    if (am == pr.top1) M.kl_agree_n++;
                    if (decision && k == 0) {
                        const double a = lg[E.TY], b = lg[E.TN];
                        const double m = std::max(a, b);
                        const double py = std::exp(a - m) / (std::exp(a - m) + std::exp(b - m));
                        M.pyes += py;
                        M.dec_n++;
                        if ((py >= 0.5) == (d.pyes >= 0.5)) M.dec_hit++;
                    }
                }
            }
        }
        if (into) {
            M.kl = M.kl_n ? M.kl / M.kl_n : 0;
            M.agree = M.kl_n ? 100.0 * M.kl_agree_n / M.kl_n : 0;
            if (M.dec_n) { M.dec_agree = 100.0 * M.dec_hit / M.dec_n; M.pyes /= M.dec_n; }
        }
        return true;
    };

    auto run_val = [&](Metrics & G, Metrics & D) -> bool {
        G = Metrics(); D = Metrics();
        if (!eval_docs(gv, false, G, true)) return false;
        if (!eval_docs(dv, true, D, true)) return false;
        return true;
    };
    auto clear_val = [&](Metrics & G, Metrics & D) { G = Metrics(); D = Metrics(); };

    // ---- checkpoint io
    auto save_ckpt = [&](const std::vector<float> & th, const Metrics & G, const Metrics & D, int it, double minutes) {
        std::ofstream f(out_bin, std::ios::binary);
        if (!f) { fprintf(stderr, "WARN: cannot write %s\n", out_bin.c_str()); return false; }
        const int32_t magic = 0x55434331;   // UCC1
        int32_t hdr[4] = { magic, ck.C, ck.D, ck.N };
        f.write((const char *) hdr, sizeof(hdr));
        float meta[6] = { ck.rms_ref, (float) G.kl, (float) G.agree, (float) D.dec_agree, (float) D.kl, (float) minutes };
        f.write((const char *) meta, sizeof(meta));
        int32_t it32 = it;
        f.write((const char *) &it32, sizeof(it32));
        f.write((const char *) th.data(), sizeof(float) * th.size());
        return (bool) f;
    };

    // ---- baseline
    Metrics G0, D0;
    {
        const double t0 = now_ms();
        if (!run_val(G0, D0)) return 1;
        fprintf(stderr,
                "[base] C=%d  unseen_general KL=%.4f agree=%.2f%%  |  unseen_decision agree=%.2f%% KL=%.4f p(Yes)=%.3f  (%.1f s)\n",
                chunk, G0.kl, G0.agree, D0.dec_agree, D0.kl, D0.pyes, (now_ms() - t0) / 1000.0);
        fflush(stderr);
    }
    Metrics bestG = G0, bestD = D0;
    std::vector<float> th_best = ck.th;
    double best_score = -G0.kl + 0.0005 * D0.dec_agree;
    int best_iter = 0;
    save_ckpt(ck.th, G0, D0, 0, 0.0);

    std::ofstream prog(progress_csv);
    prog << "iter,c,a_k,mb_kl_plus,mb_kl_minus,gen_kl,gen_agree,dec_agree,dec_kl,dec_pyes,elapsed_s,phase\n";
    {
        prog << 0 << ",0,0,,," << G0.kl << "," << G0.agree << "," << D0.dec_agree << "," << D0.kl << ","
             << D0.pyes << ",0,baseline\n";
        prog.flush();
    }

    const double t_train0 = now_ms();
    std::vector<int> order(tr.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    Rng rng(seed * 6364136223846793005ULL + 1442695040888963407ULL);
    std::vector<float> thp, thm, Z;
    std::vector<std::vector<float>> Zp, Zm;
    bool early = false, degraded = false;
    int iters_done = 0, no_improve = 0;
    std::vector<double> opt_m1(ck.N, 0.0), opt_v1(ck.N, 0.0);
    double a0_cur = a0;   // shrinks after every rollback (reduce-on-plateau)
    int adam_step = 0;

    fprintf(stderr, "[train] SPSA iters=%d mb=%d val_every=%d max_hours=%.1f early: dec_agree>=%.1f && gen_kl<%.3f\n",
            iters, mb, val_every, max_hours, early_agree, early_kl);
    fflush(stderr);

    for (int k = 0; k < iters; ++k) {
        const double el_h = (now_ms() - t_train0) / 3600000.0;
        if (el_h >= max_hours) { fprintf(stderr, "[train] time budget reached at iter %d\n", k); break; }

        const double fk = (double) k / std::max(1, iters - 1);
        const double ft = el_h / std::max(1e-9, max_hours);
        const double frac = std::min(1.0, std::max(fk, ft));
        const double cosf = 0.5 * (1.0 + std::cos(M_PI * frac));
        const double a_k = a0_cur * (0.05 + 0.95 * cosf);
        const double c_k = c0 * (0.1 + 0.9 * cosf);

        // shuffle + minibatch
        for (size_t i = order.size(); i > 1; --i) {
            size_t j = (size_t) (rng.uni() * i);
            if (j >= i) j = i - 1;
            std::swap(order[i - 1], order[j]);
        }
        std::vector<Doc *> mb_docs;
        for (int i = 0; i < std::min<int>(mb, (int) tr.size()); ++i) mb_docs.push_back(&tr[order[i]]);

        // antithetic perturbation with per-block calibrated magnitude
        thp = ck.th; thm = ck.th;
        for (size_t b = 0; b < blocks.size(); ++b) {
            const float cc = (float) (c_k * cunit[b]);
            for (int i = 0; i < blocks[b].len; ++i) {
                const float s = rng.sign();
                thp[blocks[b].off + i] += cc * s;
                thm[blocks[b].off + i] -= cc * s;
            }
        }

        auto eval_mb = [&](const std::vector<float> & th, double & loss_out) -> bool {
            Chunker c2 = ck; c2.th = th;
            // pack into calls
            size_t i = 0;
            double kl = 0; long long n = 0;
            while (i < mb_docs.size()) {
                std::vector<Doc *> group;
                std::vector<const std::vector<float> *> gz;
                std::vector<std::vector<float>> Zg;
                Zg.reserve(mb_docs.size());   // pointers into Zg must stay valid across pushes
                int toks = 0;
                while (i < mb_docs.size() && (int) group.size() < E.n_seq_max - 1) {
                    if (toks + mb_docs[i]->n_chunks > call_cap && !group.empty()) break;
                    Zg.emplace_back();
                    c2.doc_codes(*mb_docs[i], tbl, Zg.back());
                    group.push_back(mb_docs[i]);
                    gz.push_back(&Zg.back());
                    toks += mb_docs[i]->n_chunks;
                    i++;
                }
                std::vector<std::vector<float>> out;
                if (!R.student_pass(group, gz, &out)) return false;
                for (size_t b = 0; b < group.size(); ++b) {
                    const Doc & d = *group[b];
                    for (size_t q = 0; q < d.probes.size(); ++q) {
                        const float * lg = out[b].data() + q * (size_t) E.n_vocab;
                        int am = -1;
                        kl += pk_kl(lg, d.probes[q], am, E.n_vocab);
                        n++;
                    }
                }
            }
            loss_out = n ? kl / n : 0;
            return true;
        };

        double Lp = 0, Lm = 0;
        if (getenv("UC_DEBUG")) {
            // prove the perturbation reaches the codes
            Chunker ca = ck; ca.th = thp;
            Chunker cb = ck; cb.th = thm;
            std::vector<float> za, zb;
            ca.doc_codes(*mb_docs[0], tbl, za);
            cb.doc_codes(*mb_docs[0], tbl, zb);
            double d = 0, sa = 0, sb = 0;
            for (size_t i = 0; i < za.size(); ++i) { d = std::max(d, (double) std::fabs(za[i] - zb[i])); sa += (double) za[i] * za[i]; sb += (double) zb[i] * zb[i]; }
            fprintf(stderr, "[dbg] rms(z+)%.5f rms(z-)%.5f max|dz|=%.5f  chunks=%d C=%d\n",
                    std::sqrt(sa / std::max<size_t>(1, za.size())), std::sqrt(sb / std::max<size_t>(1, zb.size())), d, mb_docs[0]->n_chunks, ck.C);
        }
        if (!eval_mb(thp, Lp)) break;
        if (!eval_mb(thm, Lm)) break;
        const double g_scalar = (Lp - Lm) / (2.0 * c_k);
        if (getenv("UC_DEBUG")) fprintf(stderr, "[dbg] L+=%.8f L-=%.8f g=%.6g\n", Lp, Lm, g_scalar);

        // AdamW on the SPSA estimate
        std::vector<double> & m1 = opt_m1; std::vector<double> & v1 = opt_v1;
        const double b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 1e-5;
        adam_step++;
        const double bc1 = 1.0 - std::pow(b1, adam_step), bc2 = 1.0 - std::pow(b2, adam_step);
        for (size_t b = 0; b < blocks.size(); ++b) {
            const double cb = std::max(1e-9, c_k * (double) cunit[b]);   // perturbation size per coordinate
            const double maxstep = 1.5 * cb * blocks[b].lrmul;
            for (int i = 0; i < blocks[b].len; ++i) {
                const int gi = blocks[b].off + i;
                // dL/dtheta_i = (L+ - L-) * delta_i / (2 * c_i); delta_i is recovered as sign(thp - thm)
                const double g = g_scalar * ((thp[gi] - thm[gi]) > 0 ? 1.0 : -1.0) / (double) cunit[b];
                m1[gi] = b1 * m1[gi] + (1 - b1) * g;
                v1[gi] = b2 * v1[gi] + (1 - b2) * g * g;
                const double mh = m1[gi] / bc1, vh = v1[gi] / bc2;
                double step = a_k * blocks[b].lrmul * mh / (std::sqrt(vh) + eps);
                step = std::min(maxstep, std::max(-maxstep, step));
                ck.th[gi] -= (float) (step + a_k * wd * ck.th[gi]);
            }
        }
        // keep the parameterisation sane
        ck.th[ck.o_logscale] = std::min(1.2f, std::max(-1.2f, ck.th[ck.o_logscale]));
        ck.th[ck.o_bias] = std::min(0.5f, std::max(-0.5f, ck.th[ck.o_bias]));
        // |w_sal| beyond ~150 saturates the chunk softmax onto a single token, which collapses the
        // pooled vector and measurably degrades the unseen KL. Clamp to stay in the useful regime.
        for (int i = 0; i < ck.D; ++i) ck.th[ck.o_w + i] = std::min(150.f, std::max(-150.f, ck.th[ck.o_w + i]));
        for (int i = 0; i < ck.C; ++i) ck.th[ck.o_p + i] = std::min(4.f, std::max(-4.f, ck.th[ck.o_p + i]));
        iters_done = k + 1;

        prog << k << "," << c_k << "," << a_k << "," << Lp << "," << Lm << ",,,,," << ","
             << (now_ms() - t_train0) / 1000.0 << ",train\n";
        prog.flush();
        if ((k % 5) == 0) {
            fprintf(stderr, "[spsa] it=%d/%d a=%.4f c=%.3f L+=%.4f L-=%.4f best(dec=%.1f%%,kl=%.4f) t=%.1f min\n",
                    k, iters, a_k, c_k, Lp, Lm, bestD.dec_agree, bestG.kl, (now_ms() - t_train0) / 60000.0);
            fflush(stderr);
        }

        const bool do_val = ((k + 1) % val_every == 0) || (k + 1 == iters);
        if (do_val) {
            Metrics G, D;
            const double tv = now_ms();
            if (!run_val(G, D)) { degraded = true; break; }
            prog << k << "," << c_k << "," << a_k << ",,,"
                 << G.kl << "," << G.agree << "," << D.dec_agree << "," << D.kl << "," << D.pyes << ","
                 << (now_ms() - t_train0) / 1000.0 << ",val\n";
            prog.flush();
            // Select on unseen general KL (smooth, 28 docs); unseen Decision agreement only breaks ties.
            // Decision agreement on 24 posts moves in 4-point steps, so ranking on it alone chases noise.
            const double sc = -G.kl + 0.0005 * D.dec_agree;
            fprintf(stderr, "[val] it=%d gen KL=%.4f agree=%.2f%% | dec agree=%.2f%% KL=%.4f | t=%.1f min (val %.1fs)\n",
                    k, G.kl, G.agree, D.dec_agree, D.kl, (now_ms() - t_train0) / 60000.0, (now_ms() - tv) / 1000.0);
            fflush(stderr);
            if (sc > best_score) {
                best_score = sc; bestG = G; bestD = D; best_iter = k; th_best = ck.th;
                no_improve = 0;
                save_ckpt(th_best, bestG, bestD, k, (now_ms() - t_train0) / 60000.0);
                fprintf(stderr, "[val] new best -> %s\n", out_bin.c_str());
                fflush(stderr);
            } else if (++no_improve >= 2) {
                // SPSA over a small probe count is a random walk. Two validations in a row without
                // improvement mean the current point is worse than the saved one: roll back to the
                // best parameters and clear the Adam moments so stale momentum cannot keep pulling
                // the search away. This turns the run into a safeguarded descent.
                ck.th = th_best;
                std::fill(opt_m1.begin(), opt_m1.end(), 0.0);
                std::fill(opt_v1.begin(), opt_v1.end(), 0.0);
                adam_step = 0;
                a0_cur = std::max(a0 * 0.05, a0_cur * 0.6);
                no_improve = 0;
                fprintf(stderr, "[val] rollback to best (it=%d), adam reset, a0_cur=%.4f\n", best_iter, a0_cur);
                fflush(stderr);
            }
            if (D.dec_agree >= early_agree && G.kl < early_kl) {
                fprintf(stderr, "[train] EARLY STOP at it=%d: unseen decision agree=%.2f%% unseen KL=%.4f\n",
                        k, D.dec_agree, G.kl);
                early = true; break;
            }
        }
    }
    prog.close();

    const double minutes = (now_ms() - t_train0) / 60000.0;
    GpuSampler::stat_t st = sampler.take();
    sampler.stop();

    // final measurement of the saved checkpoint (re-evaluated, never the in-loop best sample)
    Metrics FG, FD;
    ck.th = th_best;
    if (!run_val(FG, FD)) { FG = bestG; FD = bestD; }

    {
        std::ofstream o(out_json);
        o << "{\n";
        o << "  \"experiment\": \"universal_context_chunker_calibration\",\n";
        o << "  \"tag\": \"" << json_esc(tag) << "\",\n";
        o << "  \"model\": \"" << json_esc(mdesc) << "\",\n";
        o << "  \"model_path\": \"" << json_esc(model_path) << "\",\n";
        o << "  \"gpu_index\": " << gpu << ",\n";
        o << "  \"chunk_C\": " << chunk << ",\n";
        o << "  \"rope_warp\": " << (rope_warp ? "true" : "false") << ",\n";
        o << "  \"chunk_pos_mode\": \"" << (rope_warp ? "token_centroid" : "sequential") << "\",\n";
        o << "  \"compression\": " << chunk << ",\n";
        o << "  \"n_embd\": " << E.n_embd << ",\n";
        o << "  \"bottleneck\": " << ck.BOT << ",\n";
        o << "  \"sidecar_params\": " << ck.n_params() << ",\n";
        o << "  \"sidecar_kb_fp32\": " << ck.n_params() * 4.0 / 1024.0 << ",\n";
        o << "  \"rms_ref\": " << ck.rms_ref << ",\n";
        o << "  \"iters_requested\": " << iters << ", \"iters_done\": " << iters_done << ",\n";
        o << "  \"early_stopped\": " << (early ? "true" : "false") << ",\n";
        o << "  \"degraded_abort\": " << (degraded ? "true" : "false") << ",\n";
        o << "  \"train_minutes\": " << minutes << ",\n";
        o << "  \"train_docs\": " << tr.size() << ", \"general_val_docs\": " << gv.size()
          << ", \"decision_val_docs\": " << dv.size() << ",\n";
        o << "  \"baseline\": {\"gen_kl\": " << G0.kl << ", \"gen_agree_pct\": " << G0.agree
          << ", \"dec_agree_pct\": " << D0.dec_agree << ", \"dec_kl\": " << D0.kl << ", \"dec_pyes\": " << D0.pyes << "},\n";
        o << "  \"best_in_loop\": {\"iter\": " << best_iter << ", \"gen_kl\": " << bestG.kl
          << ", \"gen_agree_pct\": " << bestG.agree << ", \"dec_agree_pct\": " << bestD.dec_agree
          << ", \"dec_kl\": " << bestD.kl << "},\n";
        o << "  \"final_checkpoint\": {\"gen_kl\": " << FG.kl << ", \"gen_agree_pct\": " << FG.agree
          << ", \"dec_agree_pct\": " << FD.dec_agree << ", \"dec_kl\": " << FD.kl
          << ", \"dec_pyes\": " << FD.pyes << "},\n";
        o << "  \"checkpoint_file\": \"" << json_esc(out_bin) << "\",\n";
        o << "  \"progress_file\": \"" << json_esc(progress_csv) << "\",\n";
        o << "  \"gpu\": {\"util_mean\": " << st.util_mean << ", \"util_max\": " << st.util_max
          << ", \"vram_mean_mib\": " << st.mem_mean << ", \"vram_max_mib\": " << st.mem_max << "}\n";
        o << "}\n";
        fprintf(stderr, "[train] wrote %s\n", out_json.c_str());
    }

    fprintf(stderr, "[train] DONE C=%d iters=%d  unseen_general KL=%.4f agree=%.2f%%  unseen_decision agree=%.2f%% KL=%.4f -> %s\n",
            chunk, iters_done, FG.kl, FG.agree, FD.dec_agree, FD.kl, out_bin.c_str());
    llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
