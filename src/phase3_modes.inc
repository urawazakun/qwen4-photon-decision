    // ================================================================ PHASE 3 modes
    // Query-Conditional Variable Slot Allocation (Adaptive Non-Uniform 384-Slot Packer)
    // plus a prompt-agnostic Dual-Pass focus extractor.
    //
    // Geometry: a fixed 384-slot prefix budget is split into R_raw raw tokens (top-scoring
    // blocks, kept 1:1 at their true llama_pos) and (384 - R_raw) overview vectors (the
    // remaining background, mean-pooled per span, placed at the true RoPE centroid of that
    // span). All prefix slots are emitted in monotonically non-decreasing original llama_pos
    // order, followed by the untouched raw suffix (post + question + readout).
    //
    // This is exactly Phase 1/2's --rope-warp rule applied per slot: a slot's position is the
    // real token position (raw) or the centroid of the real span it represents (overview), so
    // the argument syntax keeps --rope-warp for protocol parity but the packer is warp-by-design.
    if (mode == "p3sweep" || mode == "p3rep" || mode == "p3dual") {
    // Teacher caches default to the scratch directory (--dir); override with --teacher-cache,
    // --p3-md-cache or DECISION_P3_DIR. No absolute paths are baked into this file.
    const char * p3_env = getenv("DECISION_P3_DIR");
    const std::string p3dir = (p3_env && *p3_env) ? std::string(p3_env) : dir;
    const std::string cache_path   = p2cache.empty()    ? (p3dir + "/tcA.tsv")  : p2cache;
    const std::string mdcache_path = p3_md_cache.empty()? (p3dir + "/tcMD.tsv") : p3_md_cache;

    EmbTable tbl;
    if (!tbl.load(efile)) { fprintf(stderr, "FATAL: load emb table %s\n", efile.c_str()); return 1; }
    if (tbl.n_embd != E.n_embd) { fprintf(stderr, "FATAL: emb dim %d != %d\n", tbl.n_embd, E.n_embd); return 1; }

    auto pyes_of = [&](const float * lg) -> double {
        const double a = lg[E.TY], b = lg[E.TN], m = std::max(a, b);
        return std::exp(a - m) / (std::exp(a - m) + std::exp(b - m));
    };

    struct Item { Doc d; int P = 0, T_real = 0; std::string gold, src; Probe pr; float py_t = -1.f; double ms_t = 0; };

    auto make_decision_items = [&](const std::vector<std::map<std::string, std::string>> & rows) {
        std::vector<Item> out;
        std::vector<int32_t> rt = E.tok(rules_text);
        for (const auto & r : rows) {
            const std::string suf = "\n\nPOST " + r.at("id") + ":\n" + r.at("text")
                + "\n\nDECISION: does this post violate the rules above? Answer Yes or No.\nANSWER:";
            Item it;
            it.d.id = r.at("id"); it.d.domain = "decision"; it.d.lang = "ja"; it.d.split = "p3";
            it.d.toks = rt;
            const std::vector<int32_t> st = E.tok(suf);
            it.d.toks.insert(it.d.toks.end(), st.begin(), st.end());
            it.P = (int) rt.size();
            it.gold = r.count("expect") ? r.at("expect") : "";
            it.src = r.count("source") ? r.at("source") : (r.count("src") ? r.at("src") : "");
            it.T_real = (int) it.d.toks.size();
            it.d.probes.assign(1, Probe());
            it.d.probes[0].end = it.T_real;          // readout = real final token
            if (it.T_real >= E.n_ctx - 8) {
                fprintf(stderr, "WARN: %s T=%d exceeds ctx, skipped\n", it.d.id.c_str(), it.T_real);
                continue;
            }
            out.push_back(std::move(it));
        }
        return out;
    };

    auto make_general_items = [&](const std::vector<std::map<std::string, std::string>> & rows, int tail) {
        std::vector<Item> out;
        for (const auto & r : rows) {
            Item it;
            it.d.id = r.at("id"); it.d.domain = r.at("domain"); it.d.lang = r.at("lang"); it.d.split = "p3g";
            it.d.toks = E.tok(r.at("text"));
            if ((int) it.d.toks.size() < 96 || (int) it.d.toks.size() >= E.n_ctx - 8) continue;
            it.P = (int) it.d.toks.size() - tail;
            if (it.P < 64) continue;
            it.gold = ""; it.src = r.count("source") ? r.at("source") : "";
            it.T_real = (int) it.d.toks.size();
            it.d.probes.assign(1, Probe());
            it.d.probes[0].end = it.T_real;
            out.push_back(std::move(it));
        }
        return out;
    };

    // ---- teacher cache (read-only for tcA; MD cache is written to phase3)
    struct CE { int T = 0, P = 0; float py = 0; std::string gold; Probe pr; };
    std::map<std::string, CE> tcache, tcmd;
    auto cache_load_into = [&](const std::string & p, std::map<std::string, CE> & dst) {
        std::ifstream f(p);
        if (!f) return;
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("T ", 0) != 0) continue;
            std::istringstream ss(line.substr(2));
            CE c; std::string id;
            ss >> id >> c.T >> c.P >> c.py >> c.gold;
            int K = 0; ss >> K;
            if (K <= 0) continue;
            c.pr.ids.resize(K); c.pr.probs.resize(K);
            bool ok = true;
            for (int i = 0; i < K; ++i) {
                std::string tok; ss >> tok;
                const size_t cp = tok.find(':');
                if (cp == std::string::npos) { ok = false; break; }
                c.pr.ids[i] = (int32_t) atoi(tok.substr(0, cp).c_str());
                c.pr.probs[i] = (float) atof(tok.substr(cp + 1).c_str());
            }
            if (!ok) continue;
            c.pr.top1 = c.pr.ids.empty() ? -1 : c.pr.ids[0];
            dst[id] = c;
        }
        fprintf(stderr, "[p3] teacher cache %s: %zu entries\n", p.c_str(), dst.size());
    };
    auto cache_save = [&](const std::string & p, const std::map<std::string, CE> & src) {
        std::ofstream f(p);
        if (!f) { fprintf(stderr, "WARN: cannot write %s\n", p.c_str()); return; }
        for (const auto & kv : src) {
            const CE & c = kv.second;
            f << "T " << kv.first << " " << c.T << " " << c.P << " " << c.py << " " << c.gold << " " << c.pr.ids.size();
            for (size_t i = 0; i < c.pr.ids.size(); ++i) f << " " << c.pr.ids[i] << ":" << c.pr.probs[i];
            f << "\n";
        }
    };

    Runner Rq{ E, nullptr, chunk, embd_token != 0 };
    Rq.clear_data = (p2_clear != 0);   // Phase-1/2 finding: data=true is the right default

    const float meta_rms = [&]() {
        std::ifstream f(tfile_tr);
        std::string line;
        if (std::getline(f, line) && line.rfind("META", 0) == 0) {
            std::istringstream ss(line.substr(5));
            int d0 = 0, cv = 0, mt = 0, nv = 0; double rr = 1.0;
            ss >> d0 >> cv >> mt >> rr >> nv;
            return (float) rr;
        }
        return 1.f;
    }();

    if (prime) {
        const double tp = now_ms();
        const std::vector<int32_t> pt = E.tok(".");
        const int32_t tk = pt.empty() ? 0 : pt[0];
        llama_memory_clear(E.mem, true);
        for (int off = 0; off < E.n_ctx; ) {
            const int m = std::min(E.n_batch, E.n_ctx - off);
            llama_batch_ext_clear(E.batch);
            for (int i = 0; i < m; ++i) {
                const int idx = llama_batch_ext_add_token(E.batch, 0, (llama_token) tk);
                llama_pos p = off + i;
                llama_batch_ext_set_pos(E.batch, idx, &p);
            }
            if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) { fprintf(stderr, "FATAL: KV prime\n"); return 1; }
            off += m;
        }
        llama_memory_clear(E.mem, true);
        fprintf(stderr, "[p3] KV primed over %d cells in %.1f s\n", E.n_ctx, (now_ms() - tp) / 1000.0);
    }

    cache_load_into(cache_path, tcache);
    if (mode == "p3dual" || !p3_md.empty()) cache_load_into(mdcache_path, tcmd);

    auto ensure_teacher = [&](Item & it, bool md) -> bool {
        std::map<std::string, CE> & bag = md ? tcmd : tcache;
        auto f = bag.find(it.d.id);
        if (f != bag.end() && f->second.T == (int) it.d.toks.size()) {
            it.pr = f->second.pr; it.py_t = f->second.py; it.ms_t = 0;
            return !it.pr.ids.empty();
        }
        const double t0 = now_ms();
        if (!Rq.tokens_pass(it.d, nullptr, true)) return false;
        const float * lg = llama_get_logits_ith(E.ctx, it.d.pbidx[0]);
        if (!lg) { fprintf(stderr, "FATAL: teacher logits %s\n", it.d.id.c_str()); return false; }
        fill_probe(it.pr, lg, 64);
        it.py_t = (float) pyes_of(lg);
        it.ms_t = now_ms() - t0;
        CE c; c.T = (int) it.d.toks.size(); c.P = it.P; c.py = it.py_t; c.gold = it.gold; c.pr = it.pr;
        bag[it.d.id] = c;
        return true;
    };

    // ---- per-document scoring context for a given prefix length P_use
    struct DocCtx {
        int P = 0;
        std::vector<float> q;         // unit query vector
        std::vector<float> cosv;      // cos(q, x_i) for i in [0,P)
        std::vector<int>   qidx;      // index into qtok if toks[i] appears in the query, else -1
        int nq = 0;
        std::vector<int32_t> qtok;    // unique query token ids
    };
    auto build_ctx = [&](const Item & it, int P_use) -> DocCtx {
        DocCtx c;
        const int T = it.T_real > 0 ? it.T_real : (int) it.d.toks.size();
        if (P_use < 0) P_use = 0;
        if (P_use > T) P_use = T;
        c.P = P_use;
        // query = sum of suffix embeddings + 0.5 * final token, L2-normalised (Phase-2 make_q)
        c.q.assign(E.n_embd, 0.f);
        int qn = 0;
        std::map<int,int> qpos;
        for (int i = P_use; i < T; ++i) {
            const int32_t tk = it.d.toks[i];
            if (!qpos.count(tk)) { qpos[tk] = (int) c.qtok.size(); c.qtok.push_back(tk); }
            const float * x = tbl.get(tk);
            if (!x) continue;
            for (int d = 0; d < E.n_embd; ++d) c.q[d] += x[d];
            qn++;
        }
        const float * xl = tbl.get(it.d.toks[T - 1]);
        if (xl) { for (int d = 0; d < E.n_embd; ++d) c.q[d] += 0.5f * xl[d]; qn++; }
        double nn = 0;
        for (int d = 0; d < E.n_embd; ++d) nn += (double) c.q[d] * c.q[d];
        nn = std::sqrt(nn) + 1e-12;
        for (int d = 0; d < E.n_embd; ++d) c.q[d] = (float) (c.q[d] / nn);
        c.nq = (int) c.qtok.size();
        c.cosv.assign(P_use, 0.f);
        c.qidx.assign(P_use, -1);
        for (int i = 0; i < P_use; ++i) {
            const float * x = tbl.get(it.d.toks[i]);
            if (!x) continue;
            double dot = 0, nx = 0;
            for (int d = 0; d < E.n_embd; ++d) { dot += (double) c.q[d] * x[d]; nx += (double) x[d] * x[d]; }
            c.cosv[i] = (float) (dot / (std::sqrt(nx) + 1e-12));
            auto f = qpos.find(it.d.toks[i]);
            if (f != qpos.end()) c.qidx[i] = f->second;
        }
        return c;
    };

    // salience-weighted pool of tokens [t0,t1): w_i = exp(alpha*(cos_i - max_span cos)), z = sum w_i x_i / sum w_i,
    // then RMS-restore to meta_rms. This is exactly the Phase-1/2 pooler at gate g==1 (alpha==0 -> plain mean).
    auto sal_pool = [&](const std::vector<int32_t> & toks, int t0, int t1,
                        const std::vector<float> & cosv, float alpha, float * z) {
        for (int d = 0; d < E.n_embd; ++d) z[d] = 0.f;
        float best = -1e30f;
        for (int i = t0; i < t1; ++i) best = std::max(best, cosv[i]);
        double ws = 0;
        for (int i = t0; i < t1; ++i) {
            const float * x = tbl.get(toks[i]);
            if (!x) continue;
            const double w = std::exp((double) alpha * ((double) cosv[i] - (double) best));
            if (w <= 0) continue;
            for (int d = 0; d < E.n_embd; ++d) z[d] += (float) w * x[d];
            ws += w;
        }
        if (ws > 0) { const float inv = (float) (1.0 / ws); for (int d = 0; d < E.n_embd; ++d) z[d] *= inv; }
        double ss = 0;
        for (int d = 0; d < E.n_embd; ++d) ss += (double) z[d] * z[d];
        const double r = std::sqrt(ss / E.n_embd + 1e-12);
        const double g = (double) meta_rms / r;
        for (int d = 0; d < E.n_embd; ++d) z[d] = (float) (g * z[d]);
    };

    struct P3Cfg { std::string name; int bs = 32; std::string score = "max"; int raw = 192; int total = 384; float beta = 1.0f; float alpha = 12.0f; int strict = 0; };

    // ---- Phase 5: per-post forced raw block lists (block ids over the 32-token rule grid)
    std::map<std::string, std::vector<int>> custom_blocks;
    if (!p5_custom.empty()) {
        std::ifstream f(p5_custom);
        if (!f) { fprintf(stderr, "FATAL: cannot open custom blocks %s\n", p5_custom.c_str()); return 2; }
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::string id;
            if (!(ss >> id) || id.empty() || id[0] == '#') continue;
            std::vector<int> bl; int b;
            while (ss >> b) bl.push_back(b);
            custom_blocks[id] = bl;
        }
        fprintf(stderr, "[p5] custom blocks: %zu posts\n", custom_blocks.size());
    }
    std::map<std::string, std::vector<int>> chosen_out;   // id -> block ids actually taken raw

    // ---- the adaptive non-uniform packer
    auto adaptive_pack = [&](const Item & it, const DocCtx & c, const P3Cfg & cfg,
                             std::vector<float> & Z, std::vector<QSlot> & slots,
                             int & n_raw, int & n_over) -> int {
        const int P = c.P;
        const int T = it.T_real > 0 ? it.T_real : (int) it.d.toks.size();
        const int bs = std::max(1, cfg.bs);
        const int nb = (P + bs - 1) / bs;
        std::vector<float> sc(nb ? nb : 1, -1e9f);
        std::vector<char> seen(c.nq ? c.nq : 1, 0);
        std::vector<int> df(c.nq ? c.nq : 1, 0);
        std::vector<std::vector<int>> blkQ(nb);
        for (int b = 0; b < nb; ++b) {
            const int i0 = b * bs, i1 = std::min(P, i0 + bs);
            float mx = -1e30f; double sum = 0; int cnt = 0;
            for (int i = i0; i < i1; ++i) {
                const float cv = c.cosv[i];
                mx = std::max(mx, cv); sum += cv; cnt++;
                const int qi = c.qidx[i];
                if (qi >= 0 && !seen[qi]) { seen[qi] = 1; blkQ[b].push_back(qi); }
            }
            for (int qi : blkQ[b]) { seen[qi] = 0; df[qi]++; }
            const float mean = cnt ? (float) (sum / cnt) : 0.f;
            sc[b] = (cfg.score == "mean") ? mean : mx;
        }
        if (cfg.score == "hybrid") {
            std::vector<float> idf(c.nq ? c.nq : 1, 0.f);
            double tot = 0;
            for (int q = 0; q < c.nq; ++q) { idf[q] = (float) (std::log((nb + 1.0) / (df[q] + 1.0)) + 1.0); tot += idf[q]; }
            if (tot <= 0) tot = 1;
            for (int b = 0; b < nb; ++b) {
                double ov = 0;
                for (int qi : blkQ[b]) ov += idf[qi];
                sc[b] = sc[b] + cfg.beta * (float) (ov / tot);   // sc[b] already holds max-sim
            }
        }
        // select raw: highest-scoring blocks first, fill exactly R_raw tokens
        // Phase 5: if a per-post custom block list is supplied (score == "custom"), those blocks go
        // first in the given priority order; unlisted blocks only fill any remaining raw budget.
        std::vector<int> order;
        auto cf = (cfg.score == "custom") ? custom_blocks.find(it.d.id) : custom_blocks.end();
        if (cf != custom_blocks.end() && cfg.bs == p5_bs) {
            std::vector<char> used(nb, 0);
            for (int b : cf->second) if (b >= 0 && b < nb && !used[b]) { used[b] = 1; order.push_back(b); }
            std::vector<int> rest;
            for (int b = 0; b < nb; ++b) if (!used[b]) rest.push_back(b);
            std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (int b : rest) order.push_back(b);
        } else {
            order.resize(nb);
            for (int b = 0; b < nb; ++b) order[b] = b;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
        }
        std::vector<int> chosen;
        std::vector<char> is_raw(P, 0);
        int taken = 0;
        const int raw_target = std::max(0, std::min(cfg.raw, P));
        for (int oi = 0; oi < nb && taken < raw_target; ++oi) {
            const int b = order[oi];
            const int i0 = b * bs, i1 = std::min(P, i0 + bs), blen = i1 - i0;
            int take = std::min(blen, raw_target - taken);
            for (int k = 0; k < take; ++k) is_raw[i0 + k] = 1;
            taken += take;
            if (take > 0) chosen.push_back(b);
        }
        if (cf != custom_blocks.end()) chosen_out[it.d.id] = chosen;
        // background runs (maximal non-raw spans)
        struct Run { int t0, t1; };
        std::vector<Run> runs;
        for (int i = 0; i < P; ) {
            if (is_raw[i]) { ++i; continue; }
            int j = i;
            while (j < P && !is_raw[j]) ++j;
            if (j > i) runs.push_back({ i, j });
            i = j;
        }
        const int n_over_target = std::max(0, cfg.total - taken);
        std::vector<int> alloc(runs.size(), 0);
        if (n_over_target > 0 && !runs.empty()) {
            long long totlen = 0;
            for (auto & r : runs) totlen += (r.t1 - r.t0);
            if (totlen <= 0) totlen = 1;
            std::vector<double> rem(runs.size(), 0.0);
            int assigned = 0;
            for (size_t k = 0; k < runs.size(); ++k) {
                double qq = (double) n_over_target * (double) (runs[k].t1 - runs[k].t0) / (double) totlen;
                alloc[k] = (int) std::floor(qq);
                rem[k] = qq - alloc[k];
                assigned += alloc[k];
            }
            int left = n_over_target - assigned;
            std::vector<int> ord(runs.size());
            for (size_t k = 0; k < runs.size(); ++k) ord[k] = (int) k;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rem[a] > rem[b]; });
            for (int k = 0; k < left && k < (int) ord.size(); ++k) alloc[ord[k]]++;
        }
        int oi_used = 0;
        std::vector<std::pair<int, int>> ov_meta;   // (pos, z-index)
        Z.assign((size_t) std::max(0, n_over_target) * E.n_embd, 0.f);
        for (size_t k = 0; k < runs.size(); ++k) {
            const int m = alloc[k];
            if (m <= 0) continue;
            const int L = runs[k].t1 - runs[k].t0;
            for (int j = 0; j < m; ++j) {
                int s0 = runs[k].t0 + (int) ((long long) j * L / m);
                int s1 = runs[k].t0 + (int) ((long long) (j + 1) * L / m);
                if (s1 <= s0) s1 = s0 + 1;
                if (s1 > runs[k].t1) s1 = runs[k].t1;
                float * z = Z.data() + (size_t) oi_used * E.n_embd;
                sal_pool(it.d.toks, s0, s1, c.cosv, cfg.alpha, z);
                ov_meta.push_back({ (s0 + s1) / 2, oi_used });
                oi_used++;
            }
        }
        Z.resize((size_t) oi_used * E.n_embd);
        // assemble + monotonic sort by original llama_pos
        std::vector<std::pair<int, QSlot>> ent;
        ent.reserve((size_t) taken + oi_used + (T - P));
        for (int i = 0; i < P; ++i) if (is_raw[i]) { QSlot s; s.tok = it.d.toks[i]; s.pos = i; ent.push_back({ i, s }); }
        for (auto & pm : ov_meta) { QSlot s; s.z = Z.data() + (size_t) pm.second * E.n_embd; s.pos = pm.first; ent.push_back({ pm.first, s }); }
        for (int i = P; i < T; ++i) { QSlot s; s.tok = it.d.toks[i]; s.pos = i; ent.push_back({ i, s }); }
        std::stable_sort(ent.begin(), ent.end(), [](const std::pair<int, QSlot> & a, const std::pair<int, QSlot> & b) { return a.first < b.first; });
        slots.clear();
        for (auto & e : ent) slots.push_back(e.second);
        if (cfg.strict) {
            for (size_t i = 1; i < slots.size(); ++i)
                if (slots[i].pos <= slots[i - 1].pos) slots[i].pos = slots[i - 1].pos + 1;
        }
        n_raw = taken; n_over = oi_used;
        return (int) slots.size();
    };

    auto mixed_batch = [&](const std::vector<std::vector<QSlot>> & per, std::vector<std::vector<float>> & lgout) -> bool {
        llama_memory_clear(E.mem, Rq.clear_data);
        llama_batch_ext_clear(E.batch);
        std::vector<int> ridx(per.size(), -1);
        for (size_t b = 0; b < per.size(); ++b) {
            for (const QSlot & s : per[b]) {
                int idx;
                if (s.z) { llama_embd e{ s.z, 1, (size_t) E.n_embd }; idx = llama_batch_ext_add_embd(E.batch, (llama_seq_id) b, e); }
                else idx = llama_batch_ext_add_token(E.batch, (llama_seq_id) b, (llama_token) s.tok);
                if (idx < 0) { fprintf(stderr, "FATAL: mixed add failed (seq %zu, %d slots)\n", b, (int) per[b].size()); return false; }
                llama_pos p = s.pos;
                llama_batch_ext_set_pos(E.batch, idx, &p);
                ridx[b] = idx;
            }
        }
        for (size_t b = 0; b < per.size(); ++b) if (ridx[b] >= 0) llama_batch_ext_set_output_logits(E.batch, ridx[b], true);
        if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) { fprintf(stderr, "FATAL: mixed batch decode failed\n"); return false; }
        lgout.assign(per.size(), {});
        for (size_t b = 0; b < per.size(); ++b) {
            const float * lg = llama_get_logits_ith(E.ctx, ridx[b]);
            if (!lg) { fprintf(stderr, "FATAL: no logits seq %zu\n", b); return false; }
            lgout[b].assign(lg, lg + E.n_vocab);
        }
        return true;
    };

    struct Acc {
        double kl = 0, dpyes = 0, ms = 0, sum_pyes = 0;
        int n = 0, gold_hit = 0, gold_n = 0, t_hit = 0;
        int tp = 0, fp = 0, tn = 0, fn = 0;
        long long slots = 0, slots_raw = 0, slots_over = 0;
        double mean_kl() const { return n ? kl / n : 0; }
        double gold_pct() const { return gold_n ? 100.0 * gold_hit / gold_n : 0; }
        double agree_pct() const { return n ? 100.0 * t_hit / n : 0; }
    };

    auto eval_adaptive = [&](std::vector<Item> & items, const std::vector<DocCtx> & ctxs, const P3Cfg & cfg,
                             int batch, Acc & A, std::vector<std::array<float, 2>> * py_out) -> bool {
        A = Acc();
        if (py_out) py_out->assign(items.size(), { 0.f, 0.f });
        std::vector<std::vector<float>> Zs(items.size());
        std::vector<std::vector<QSlot>> sl(items.size());
        std::vector<int> nraw(items.size(), 0), nov(items.size(), 0);
        for (size_t i = 0; i < items.size(); ++i)
            adaptive_pack(items[i], ctxs[i], cfg, Zs[i], sl[i], nraw[i], nov[i]);
        const int step = std::max(1, batch);
        const int npass = std::max(1, passes);
        for (int ip = 0; ip < npass; ++ip)
        for (size_t i0 = 0; i0 < items.size(); i0 += step) {
            const size_t n = std::min((size_t) step, items.size() - i0);
            std::vector<std::vector<QSlot>> chunk;
            for (size_t k = 0; k < n; ++k) chunk.push_back(sl[i0 + k]);
            std::vector<std::vector<float>> lg;
            const double t0 = now_ms();
            if (!mixed_batch(chunk, lg)) return false;
            const double ms = now_ms() - t0;
            if (ip + 1 < npass) continue;     // discard first pass over a shape (bit-reproducible after)
            for (size_t k = 0; k < n; ++k) {
                Item & it = items[i0 + k];
                const float * l = lg[k].data();
                int am = -1;
                const double kl = pk_kl(l, it.pr, am, E.n_vocab);
                const double py = pyes_of(l);
                A.kl += kl; A.ms += ms / n; A.n++;
                A.slots += sl[i0 + k].size(); A.slots_raw += nraw[i0 + k]; A.slots_over += nov[i0 + k];
                A.dpyes += std::fabs(py - it.py_t); A.sum_pyes += py;
                if ((py >= 0.5) == (it.py_t >= 0.5)) A.t_hit++;
                if (!it.gold.empty()) {
                    A.gold_n++;
                    const bool g = (it.gold == "violation");
                    const bool pr = (py >= 0.5);
                    if (pr == g) A.gold_hit++;
                    if (g && !pr) A.fn++; else if (!g && pr) A.fp++; else if (g && pr) A.tp++; else A.tn++;
                }
                if (py_out) (*py_out)[i0 + k] = { (float) py, (float) kl };
            }
        }
        return true;
    };

    auto load_p3_variants = [&](const std::string & p) {
        std::vector<P3Cfg> vs;
        std::ifstream f(p);
        if (!f) { fprintf(stderr, "FATAL: cannot open p3 variants %s\n", p.c_str()); return vs; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            P3Cfg v;
            if (!(ss >> v.name >> v.bs >> v.score >> v.raw >> v.total)) continue;
            if (!(ss >> v.beta)) v.beta = 1.0f;
            float al = 0;
            if (ss >> al) v.alpha = al;
            int extra = 0;
            if (ss >> extra) v.strict = extra;
            vs.push_back(v);
        }
        return vs;
    };

    auto write_cell = [&](std::ofstream & o, const Acc & A, const P3Cfg & v) {
        o << "\"slots\": " << (A.slots / (double) std::max(1, A.n))
          << ", \"slots_raw\": " << (A.slots_raw / (double) std::max(1, A.n))
          << ", \"slots_over\": " << (A.slots_over / (double) std::max(1, A.n))
          << ", \"kl\": " << A.mean_kl()
          << ", \"gold_pct\": " << A.gold_pct()
          << ", \"teacher_agree_pct\": " << A.agree_pct()
          << ", \"fn\": " << A.fn << ", \"fp\": " << A.fp << ", \"tp\": " << A.tp << ", \"tn\": " << A.tn
          << ", \"ms_per_post\": " << (A.ms / (double) std::max(1, A.n));
        (void) v;
    };

    // ================================================================ PHASE 5 note
    // The Phase 5 PyTorch block scorer is still running and is not part of this release,
    // so its mode file is not shipped. The Phase 3 packer keeps its --custom-blocks-file hook.

    // ================================================================ p3sweep / p3rep
    if (mode == "p3sweep" || mode == "p3rep") {
        std::vector<std::map<std::string, std::string>> rows = read_jsonl(dval_jsonl);
        if (rows.empty()) { fprintf(stderr, "FATAL: no rows in %s\n", dval_jsonl.c_str()); return 1; }
        std::vector<Item> items = make_decision_items(rows);
        if (p3_limit > 0 && (int) items.size() > p3_limit) items.resize(p3_limit);
        fprintf(stderr, "[p3] %s: %zu docs (rules %d tok, ctx %d)\n", mode.c_str(), items.size(),
                (int) E.tok(rules_text).size(), E.n_ctx);
        int nt = 0;
        double tsum = 0;
        for (auto & it : items) { if (!ensure_teacher(it, false)) return 1; if (it.ms_t > 0) nt++; tsum += it.ms_t; }
        fprintf(stderr, "[p3] teacher: %d computed, %zu cached, %.1f s/doc\n", nt, items.size() - nt,
                (tsum / std::max(1, nt)) / 1000.0);
        std::vector<DocCtx> ctxs;
        {
            const double ts = now_ms();
            ctxs.reserve(items.size());
            for (auto & it : items) ctxs.push_back(build_ctx(it, it.P));
            fprintf(stderr, "[p3] explicit ctx precomputed in %.1f s\n", (now_ms() - ts) / 1000.0);
        }
        std::vector<P3Cfg> vs = load_p3_variants(variants_path);
        if (vs.empty()) { fprintf(stderr, "FATAL: no p3 variants (--variants)\n"); return 1; }
        int tg = 0, tn = 0;
        for (auto & it : items) if (!it.gold.empty()) { tn++; if ((it.py_t >= 0.5) == (it.gold == "violation")) tg++; }
        const std::string tag = p3_tag.empty() ? "" : ("_" + p3_tag);

        std::vector<std::vector<std::array<float, 2>>> perdoc(vs.size());
        std::vector<Acc> acc(vs.size());
        for (size_t vi = 0; vi < vs.size(); ++vi) {
            if (!eval_adaptive(items, ctxs, vs[vi], batch_size, acc[vi], &perdoc[vi])) return 1;
            const Acc & A = acc[vi];
            fprintf(stderr, "[p3] %-22s bs=%d %-6s raw=%3d over=%.0f slots=%.1f(%.0f/%.0f) KL=%.4f gold=%5.1f%% agree=%5.1f%% FN=%d FP=%d %.0f ms/post\n",
                    vs[vi].name.c_str(), vs[vi].bs, vs[vi].score.c_str(), vs[vi].raw,
                    A.slots_over / (double) std::max(1, A.n), A.slots / (double) std::max(1, A.n),
                    A.slots_raw / (double) std::max(1, A.n), A.slots_over / (double) std::max(1, A.n),
                    A.mean_kl(), A.gold_pct(), A.agree_pct(), A.fn, A.fp, A.ms / std::max(1, A.n));
            fflush(stderr);
        }

        {
            std::ofstream pd(p3dir + "/p3sweep_perdoc" + tag + ".csv");
            pd << "id,gold,tokens,P,teacher_pyes";
            for (auto & v : vs) pd << "," << v.name << "_pyes," << v.name << "_kl";
            pd << "\n";
            for (size_t i = 0; i < items.size(); ++i) {
                pd << items[i].d.id << "," << items[i].gold << "," << items[i].T_real << "," << items[i].P << "," << items[i].py_t;
                for (size_t vi = 0; vi < vs.size(); ++vi) {
                    if (i < perdoc[vi].size()) pd << "," << perdoc[vi][i][0] << "," << perdoc[vi][i][1];
                    else pd << ",,";
                }
                pd << "\n";
            }
        }
        // Phase 5: dump the block ids actually taken raw for each post (verifiability of the custom pack)
        if (!custom_blocks.empty()) {
            std::ofstream bf(p3dir + "/p5_blocks" + tag + ".csv");
            bf << "id,blocks\n";
            for (size_t i = 0; i < items.size(); ++i) {
                bf << items[i].d.id << ",";
                auto f = chosen_out.find(items[i].d.id);
                if (f != chosen_out.end())
                    for (size_t k = 0; k < f->second.size(); ++k) bf << (k ? " " : "") << f->second[k];
                bf << "\n";
            }
            fprintf(stderr, "[p5] wrote p5_blocks%s.csv\n", tag.c_str());
        }
        {
            std::ofstream o(p3dir + "/p3sweep" + tag + ".json");
            o << "{\n";
            o << "  \"mode\": \"" << mode << "\",\n";
            o << "  \"decision_model\": \"" << json_esc(mdesc) << "\",\n";
            o << "  \"gpu_index\": " << gpu << ",\n";
            o << "  \"eval_file\": \"" << json_esc(dval_jsonl) << "\",\n";
            o << "  \"docs\": " << items.size() << ",\n";
            o << "  \"passes\": " << passes << ", \"batch\": " << batch_size << ", \"ubatch\": " << n_ubatch << ",\n";
            o << "  \"focus_packer\": \"adaptive_nonuniform_384\",\n";
            o << "  \"teacher_gold_pct\": " << (tn ? 100.0 * tg / tn : 0.0) << ", \"teacher_gold_n\": " << tn << ",\n";
            o << "  \"teacher_ms_per_post\": " << (tsum / std::max(1, nt)) << ",\n";
            o << "  \"variants\": [\n";
            for (size_t vi = 0; vi < vs.size(); ++vi) {
                const Acc & A = acc[vi];
                o << "    {\"name\": \"" << vs[vi].name << "\", \"bs\": " << vs[vi].bs << ", \"score\": \"" << vs[vi].score
                  << "\", \"raw\": " << vs[vi].raw << ", \"total\": " << vs[vi].total << ", \"beta\": " << vs[vi].beta << ", \"alpha\": " << vs[vi].alpha << ", ";
                write_cell(o, A, vs[vi]);
                o << "}" << (vi + 1 < vs.size() ? "," : "") << "\n";
            }
            o << "  ]\n}\n";
        }
        fprintf(stderr, "[p3] wrote p3sweep%s.json\n", tag.c_str());
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    // ================================================================ p3dual
    if (mode == "p3dual") {
        if (p3_md.empty()) { fprintf(stderr, "FATAL: --p3-md required\n"); return 1; }
        std::vector<Item> items = make_decision_items(read_jsonl(dval_jsonl));
        std::vector<Item> mditems = make_general_items(read_jsonl(p3_md), 8);
        if (items.empty() || mditems.empty()) { fprintf(stderr, "FATAL: empty split (eval=%zu md=%zu)\n", items.size(), mditems.size()); return 1; }
        if (p3_limit > 0 && (int) items.size() > p3_limit) items.resize(p3_limit);
        fprintf(stderr, "[p3dual] eval100=%zu md=%zu focus=%d\n", items.size(), mditems.size(), p3_focus);
        int nt = 0;
        double tsum = 0;
        for (auto & it : items)   { if (!ensure_teacher(it, false)) return 1; if (it.ms_t > 0) nt++; tsum += it.ms_t; }
        for (auto & it : mditems) { if (!ensure_teacher(it, true))  return 1; if (it.ms_t > 0) nt++; tsum += it.ms_t; }
        cache_save(mdcache_path, tcmd);   // never touches phase2/tcA.tsv
        // contexts: explicit (rules boundary / T-8) and dual (T-focus)
        std::vector<DocCtx> cE, cEd, cM, cMd;
        {
            const double ts = now_ms();
            for (auto & it : items) {
                cE.push_back(build_ctx(it, it.P));
                const int pd = std::max(0, it.T_real - p3_focus);
                cEd.push_back(build_ctx(it, pd));
            }
            for (auto & it : mditems) {
                cM.push_back(build_ctx(it, it.P));
                const int pd = std::max(0, it.T_real - p3_focus);
                cMd.push_back(build_ctx(it, pd));
            }
            fprintf(stderr, "[p3dual] 4 ctx sets precomputed in %.1f s\n", (now_ms() - ts) / 1000.0);
        }
        std::vector<P3Cfg> vs = load_p3_variants(variants_path);
        if (vs.empty()) { fprintf(stderr, "FATAL: no p3 variants\n"); return 1; }
        const std::string tag = p3_tag.empty() ? "" : ("_" + p3_tag);
        std::vector<Acc> aE(vs.size()), aEd(vs.size()), aM(vs.size()), aMd(vs.size());
        std::vector<std::vector<std::array<float, 2>>> pdE(vs.size()), pdEd(vs.size());
        for (size_t vi = 0; vi < vs.size(); ++vi) {
            if (!eval_adaptive(items,   cE,  vs[vi], batch_size, aE[vi],  &pdE[vi]))  return 1;
            if (!eval_adaptive(items,   cEd, vs[vi], batch_size, aEd[vi], &pdEd[vi])) return 1;
            if (!eval_adaptive(mditems, cM,  vs[vi], batch_size, aM[vi],  nullptr))   return 1;
            if (!eval_adaptive(mditems, cMd, vs[vi], batch_size, aMd[vi], nullptr))   return 1;
            fprintf(stderr, "[p3dual] %-20s eval100 E gold=%.1f%% agree=%.1f%% KL=%.4f | D gold=%.1f%% agree=%.1f%% KL=%.4f || md E agree=%.1f%% KL=%.4f | D agree=%.1f%% KL=%.4f\n",
                    vs[vi].name.c_str(),
                    aE[vi].gold_pct(), aE[vi].agree_pct(), aE[vi].mean_kl(),
                    aEd[vi].gold_pct(), aEd[vi].agree_pct(), aEd[vi].mean_kl(),
                    aM[vi].agree_pct(), aM[vi].mean_kl(), aMd[vi].agree_pct(), aMd[vi].mean_kl());
            fflush(stderr);
        }
        {
            std::ofstream pd(p3dir + "/p3dual_perdoc" + tag + ".csv");
            pd << "id,gold,teacher_pyes";
            for (auto & v : vs) pd << "," << v.name << "_E_pyes," << v.name << "_D_pyes";
            pd << "\n";
            for (size_t i = 0; i < items.size(); ++i) {
                pd << items[i].d.id << "," << items[i].gold << "," << items[i].py_t;
                for (size_t vi = 0; vi < vs.size(); ++vi) {
                    pd << "," << (i < pdE[vi].size() ? pdE[vi][i][0] : 0.f) << "," << (i < pdEd[vi].size() ? pdEd[vi][i][0] : 0.f);
                }
                pd << "\n";
            }
        }
        {
            std::ofstream o(p3dir + "/p3dual" + tag + ".json");
            o << "{\n";
            o << "  \"mode\": \"p3dual\",\n";
            o << "  \"decision_model\": \"" << json_esc(mdesc) << "\",\n";
            o << "  \"gpu_index\": " << gpu << ",\n";
            o << "  \"eval_file\": \"" << json_esc(dval_jsonl) << "\",\n";
            o << "  \"md_file\": \"" << json_esc(p3_md) << "\",\n";
            o << "  \"eval_docs\": " << items.size() << ", \"md_docs\": " << mditems.size() << ",\n";
            o << "  \"focus_len\": " << p3_focus << ", \"passes\": " << passes << ", \"ubatch\": " << n_ubatch << ",\n";
            o << "  \"variants\": [\n";
            for (size_t vi = 0; vi < vs.size(); ++vi) {
                o << "    {\"name\": \"" << vs[vi].name << "\", \"bs\": " << vs[vi].bs << ", \"score\": \"" << vs[vi].score
                  << "\", \"raw\": " << vs[vi].raw << ", \"total\": " << vs[vi].total << ", \"beta\": " << vs[vi].beta << ", \"alpha\": " << vs[vi].alpha << ",\n";
                o << "     \"eval100_explicit\": {"; write_cell(o, aE[vi], vs[vi]); o << "},\n";
                o << "     \"eval100_dual\": {";     write_cell(o, aEd[vi], vs[vi]); o << "},\n";
                o << "     \"md_explicit\": {";       write_cell(o, aM[vi], vs[vi]); o << "},\n";
                o << "     \"md_dual\": {";           write_cell(o, aMd[vi], vs[vi]); o << "}}\n";
                o << (vi + 1 < vs.size() ? "    ,\n" : "");
            }
            o << "  ]\n}\n";
        }
        fprintf(stderr, "[p3] wrote p3dual%s.json\n", tag.c_str());
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    }  // end phase 3 mode block
