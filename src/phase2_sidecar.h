// Phase 2 sidecar: Prelude (per-dim gate) + learned low-rank Query-Key scorer + residual Coda.
//
// Design constraint: at initialisation this must reproduce the Phase-1 zero-shot winner EXACTLY
// (gate = 1, W_q = 0, coda U = 0), so the trainable model starts on the known 88.9 %-gold
// configuration and can only be selected if it actually improves on it.
//
//   prelude   x~ = g ⊙ x                       (g init 1, 2048 params)
//   scorer    s_i = cos(q~,x~_i) + (Wq q~)·(Wk x~_i)/sqrt(R)   (Wq init 0, Wk rows unit-random)
//   pool      w_i ∝ exp(alpha · (s_i - max_span s)),  z_j = Σ w_i x~_i  → RMS-restored to rms_ref
//   coda      z ← z + U tanh(V z + b)          (U init 0)
//
// Wq is initialised to zero (not small-random) on purpose: s_learn is exactly 0 at step 0, which
// makes the start bit-identical to zero-shot, while ∂s/∂Wq ∝ Wk ≠ 0 keeps the SPSA direction alive.
// Param count at D=2048, R=4, BOT=4 is 34,821 (136 KB fp32).

struct QGSidecar {
    int D = 2048, R = 4, BOT = 4, N = 0;
    int o_wq = 0, o_wk = 0, o_g = 0, o_vd = 0, o_bd = 0, o_ud = 0, o_a = 0;
    float alpha_base = 16.f, rms_ref = 1.f;
    std::vector<float> th;

    void init(int d, int r, int bot, float ab, float rr, uint64_t seed) {
        D = d; R = r; BOT = bot; alpha_base = ab; rms_ref = rr;
        o_wq = 0; o_wk = o_wq + R * D; o_g = o_wk + R * D;
        o_vd = o_g + D; o_bd = o_vd + BOT * D; o_ud = o_bd + BOT;
        o_a  = o_ud + D * BOT;
        N = o_a + 1;
        th.assign(N, 0.f);
        init_random(seed);
    }

    void init_random(uint64_t seed) {
        Rng rng(seed ? seed : 12345u);
        for (int i = 0; i < N; ++i) th[i] = 0.f;
        // Wk rows: unit-norm random directions, so (Wk x) has O(1) scale like a cosine.
        for (int r = 0; r < R; ++r) {
            double n2 = 0;
            for (int d = 0; d < D; ++d) { float v = rng.uni() * 2.f - 1.f; th[o_wk + r * D + d] = v; n2 += (double) v * v; }
            const float s = (float) (1.0 / (std::sqrt(n2) + 1e-12));
            for (int d = 0; d < D; ++d) th[o_wk + r * D + d] *= s;
        }
        for (int d = 0; d < D; ++d) th[o_g + d] = 1.f;                 // prelude: identity
        for (int r = 0; r < BOT; ++r) {
            double n2 = 0;
            for (int d = 0; d < D; ++d) { float v = 0.01f * (rng.uni() * 2.f - 1.f); th[o_vd + r * D + d] = v; n2 += (double) v * v; }
        }
        for (int i = 0; i < BOT; ++i) th[o_bd + i] = 0.f;
        th[o_a] = 0.f;                                                  // alpha = alpha_base
    }

    int n_params() const { return N; }

    // salience over the first P tokens. q is the raw (un-gated) query vector, |q| == 1.
    void salience(const std::vector<int32_t> & toks, int P, const std::vector<float> & q,
                  const EmbTable & tbl, std::vector<float> & sal) const {
        sal.assign(P, -1e9f);
        std::vector<float> gq(D), xg(D), a(R);
        const float * g = th.data() + o_g;
        double nq = 0;
        for (int d = 0; d < D; ++d) { gq[d] = g[d] * q[d]; nq += (double) gq[d] * gq[d]; }
        const double nq_s = std::sqrt(nq) + 1e-12;
        for (int r = 0; r < R; ++r) {
            const float * w = th.data() + o_wq + r * D;
            double s = 0;
            for (int d = 0; d < D; ++d) s += (double) w[d] * gq[d];
            a[r] = (float) (s / nq_s);
        }
        const double rsqrt = 1.0 / std::sqrt((double) R);
        for (int i = 0; i < P; ++i) {
            const float * x = tbl.get(toks[i]);
            if (!x) continue;
            double nx = 0, dot = 0;
            for (int d = 0; d < D; ++d) { xg[d] = g[d] * x[d]; nx += (double) xg[d] * xg[d]; dot += (double) gq[d] * xg[d]; }
            const double nx_s = std::sqrt(nx) + 1e-12;
            double s = dot / (nq_s * nx_s);
            for (int r = 0; r < R; ++r) {
                const float * w = th.data() + o_wk + r * D;
                double b = 0;
                for (int d = 0; d < D; ++d) b += (double) w[d] * xg[d];
                s += (double) a[r] * b * rsqrt / nx_s;
            }
            sal[i] = (float) s;
        }
    }

    // pool B spans of [0,P), then coda. Z must be sized B*D by the caller.
    void pool(const std::vector<int32_t> & toks, int P, int B, const std::vector<float> & sal,
              const EmbTable & tbl, float alpha, std::vector<float> & Z, long long * miss = nullptr) const {
        Z.assign((size_t) B * D, 0.f);
        const float * g = th.data() + o_g;
        std::vector<double> w;
        for (int j = 0; j < B; ++j) {
            const int t0 = (int) ((long long) j * P / B);
            const int t1 = std::min(P, (int) ((long long) (j + 1) * P / B));
            const int L = std::max(1, t1 - t0);
            float best = -1e30f;
            for (int i = t0; i < t0 + L && i < P; ++i) best = std::max(best, sal[i]);
            w.assign(L, 0.0);
            double ws = 0;
            for (int i = t0; i < t0 + L && i < P; ++i) { w[i - t0] = std::exp(alpha * (sal[i] - best)); ws += w[i - t0]; }
            if (ws <= 0) ws = 1;
            float * z = Z.data() + (size_t) j * D;
            for (int i = t0; i < t0 + L && i < P; ++i) {
                const float * x = tbl.get(toks[i]);
                if (!x) continue;
                const float wi = (float) (w[i - t0] / ws);
                for (int d = 0; d < D; ++d) z[d] += wi * g[d] * x[d];
            }
            double ss = 0;
            for (int d = 0; d < D; ++d) ss += (double) z[d] * z[d];
            const double rr = std::sqrt(ss / D + 1e-12);
            const double gain = (double) rms_ref / rr;
            for (int d = 0; d < D; ++d) z[d] = (float) (gain * z[d]);
        }
        if (miss) *miss = 0;
        (void) toks; (void) P;
    }

    void coda(float * z) const {
        if (BOT <= 0) return;
        std::vector<float> h(BOT, 0.f);
        bool anyv = false, anyu = false;
        for (int r = 0; r < BOT; ++r) {
            double s = th[o_bd + r];
            for (int d = 0; d < D; ++d) s += (double) th[o_vd + r * D + d] * z[d];
            h[r] = (float) std::tanh(s);
            if (std::fabs(h[r]) > 0) anyv = true;
        }
        for (int d = 0; d < D && anyv; ++d) {
            double s = 0;
            for (int r = 0; r < BOT; ++r) s += (double) th[o_ud + d * BOT + r] * h[r];
            if (s != 0) anyu = true;
            z[d] += (float) s;
        }
        (void) anyu;
    }

    bool save(const std::string & path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        int32_t hdr[4] = { 0x51475332, D, R, BOT };   // "QGS2"
        f.write((const char *) hdr, sizeof(hdr));
        float meta[2] = { alpha_base, rms_ref };
        f.write((const char *) meta, sizeof(meta));
        f.write((const char *) th.data(), sizeof(float) * th.size());
        return (bool) f;
    }
    bool load(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        int32_t hdr[4]; float meta[2];
        f.read((char *) hdr, sizeof(hdr));
        if (hdr[0] != 0x51475332) return false;
        int d = hdr[1], r = hdr[2], bot = hdr[3];
        f.read((char *) meta, sizeof(meta));
        init(d, r, bot, meta[0], meta[1], 1u);
        f.read((char *) th.data(), sizeof(float) * th.size());
        return (bool) f;
    }
};
