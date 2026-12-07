    // ================================================================ PHASE 2 modes
    // Inserted between `qgeval` and `train`. Everything below shares the engine, the runner, the
    // layer-0 embedding table and the Phase-1 query-guided slot geometry.
    {
    // Dataset + scratch dir. posts_*.jsonl in this directory are NOT redistributed with this
    // repo; supply your own in the documented format or point DECISION_P2_DIR at your data.
    const char * p2_env = getenv("DECISION_P2_DIR");
    const std::string p2dir = (p2_env && *p2_env) ? std::string(p2_env) : std::string("data");
    const std::string cache_path = p2cache.empty() ? (p2dir + "/teacher_cache.tsv") : p2cache;

    EmbTable tbl;
    if (!tbl.load(efile)) { fprintf(stderr, "FATAL: load emb table %s\n", efile.c_str()); return 1; }
    if (tbl.n_embd != E.n_embd) { fprintf(stderr, "FATAL: emb dim %d != %d\n", tbl.n_embd, E.n_embd); return 1; }

    auto pyes_of = [&](const float * lg) -> double {
        const double a = lg[E.TY], b = lg[E.TN], m = std::max(a, b);
        return std::exp(a - m) / (std::exp(a - m) + std::exp(b - m));
    };

    struct Item {
        Doc d; int P = 0, T_real = 0; std::string gold, src;
        std::vector<float> q;
        Probe pr;                 // teacher top-64 support at the readout
        float py_t = -1.f;
        double ms_t = 0;
    };

    // ---- docs
    auto make_decision_items = [&](const std::vector<std::map<std::string, std::string>> & rows) {
        std::vector<Item> out;
        std::vector<int32_t> rt = E.tok(rules_text);
        for (const auto & r : rows) {
            const std::string suf = "\n\nPOST " + r.at("id") + ":\n" + r.at("text")
                + "\n\nDECISION: does this post violate the rules above? Answer Yes or No.\nANSWER:";
            Item it;
            it.d.id = r.at("id"); it.d.domain = "decision"; it.d.lang = "ja"; it.d.split = "p2";
            it.d.toks = rt;
            const std::vector<int32_t> st = E.tok(suf);
            it.d.toks.insert(it.d.toks.end(), st.begin(), st.end());
            it.P = (int) rt.size();
            it.gold = r.count("expect") ? r.at("expect") : "";
            it.src = r.count("source") ? r.at("source") : (r.count("src") ? r.at("src") : "");
            it.T_real = (int) it.d.toks.size();
            it.d.probes.assign(1, Probe());
            it.d.probes[0].end = it.T_real;          // readout stays at the real final token
            if (it.T_real >= E.n_ctx - 8) {
                fprintf(stderr, "WARN: %s T=%d exceeds ctx, skipped\n", it.d.id.c_str(), it.T_real);
                continue;
            }
            out.push_back(std::move(it));
        }
        return out;
    };

    // general (multi-domain) doc: whole text, last `tail` tokens kept raw for a real readout
    auto make_general_items = [&](const std::vector<std::map<std::string, std::string>> & rows, int tail) {
        std::vector<Item> out;
        for (const auto & r : rows) {
            Item it;
            it.d.id = r.at("id"); it.d.domain = r.at("domain"); it.d.lang = r.at("lang"); it.d.split = "p2g";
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

    auto make_q = [&](Item & it) {
        it.q.assign(E.n_embd, 0.f);
        int qn = 0;
        const int Tend = it.T_real > 0 ? it.T_real : (int) it.d.toks.size();
        for (int i = it.P; i < Tend; ++i) {
            const float * x = tbl.get(it.d.toks[i]);
            if (!x) continue;
            for (int d = 0; d < E.n_embd; ++d) it.q[d] += x[d];
            qn++;
        }
        const float * xl = tbl.get(it.d.toks[Tend - 1]);
        if (xl) { for (int d = 0; d < E.n_embd; ++d) it.q[d] += 0.5f * xl[d]; qn++; }
        double nn = 0;
        for (int d = 0; d < E.n_embd; ++d) nn += (double) it.q[d] * it.q[d];
        nn = std::sqrt(nn) + 1e-12;
        for (int d = 0; d < E.n_embd; ++d) it.q[d] = (float) (it.q[d] / nn);
    };

    // ---- teacher cache (text, one line per document)
    struct CE { int T = 0, P = 0; float py = 0; std::string gold; Probe pr; };
    std::map<std::string, CE> tcache;
    auto cache_load = [&](const std::string & p) {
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
                const size_t cpos = tok.find(':');
                if (cpos == std::string::npos) { ok = false; break; }
                c.pr.ids[i] = (int32_t) atoi(tok.substr(0, cpos).c_str());
                c.pr.probs[i] = (float) atof(tok.substr(cpos + 1).c_str());
            }
            if (!ok) continue;
            c.pr.top1 = c.pr.ids.empty() ? -1 : c.pr.ids[0];
            tcache[id] = c;
        }
        fprintf(stderr, "[p2] teacher cache: %zu entries from %s\n", tcache.size(), p.c_str());
    };
    auto cache_save = [&](const std::string & p) {
        std::ofstream f(p);
        if (!f) { fprintf(stderr, "WARN: cannot write %s\n", p.c_str()); return; }
        for (const auto & kv : tcache) {
            const CE & c = kv.second;
            f << "T " << kv.first << " " << c.T << " " << c.P << " " << c.py << " " << c.gold
              << " " << c.pr.ids.size();
            for (size_t i = 0; i < c.pr.ids.size(); ++i) f << " " << c.pr.ids[i] << ":" << c.pr.probs[i];
            f << "\n";
        }
    };

    Runner Rq{ E, nullptr, chunk, embd_token != 0 };
    Rq.clear_data = (p2_clear != 0);   // Phase-1 finding: data=true is the right default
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

    // Deterministic KV priming. llama_kv_cache::clear(data=true) only zeroes the context's own
    // buffers; cells the indexer mask exposes but this pass never wrote keep whatever the process
    // inherited, which is why the same slot list gives different logits in different processes.
    // One full-length dummy pass over every cell makes that residue a known, fixed value.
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
            if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) {
                fprintf(stderr, "FATAL: KV prime failed at %d\n", off); return 1;
            }
            off += m;
        }
        llama_memory_clear(E.mem, true);
        fprintf(stderr, "[p2] KV primed over %d cells in %.1f s\n", E.n_ctx, (now_ms() - tp) / 1000.0);
    }

    cache_load(cache_path);

    auto ensure_teacher = [&](Item & it) -> bool {
        auto f = tcache.find(it.d.id);
        if (f != tcache.end() && f->second.T == (int) it.d.toks.size()) {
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
        tcache[it.d.id] = c;
        return true;
    };

    // ---- slot assembly (identical geometry to Phase 1, plus dense-mode skip lane + strict-pos fix)
    auto slots_for = [&](const Item & it, const QGSidecar & sc, const std::vector<float> & sal,
                         float alpha, int skip, int budget, bool warp, bool strict_pos, int B_override,
                         std::vector<float> & Z, std::vector<QSlot> & slots, int & B_out) -> int {
        // the suffix lane runs to the REAL end of the document; tokens appended for teacher padding
        // are not part of the sequence the model should see.
        const int P = it.P, T = it.T_real > 0 ? it.T_real : (int) it.d.toks.size();
        int B = B_override > 0 ? B_override
                : (budget == 1 ? std::max(8, qg_slots)
                 : budget == 2 ? 256
                 : std::max(8, qg_slots - skip));
        if (B > P) B = std::max(1, P);
        sc.pool(it.d.toks, P, B, sal, tbl, alpha, Z);
        for (int j = 0; j < B; ++j) sc.coda(&Z[(size_t) j * sc.D]);
        std::vector<std::pair<int, QSlot>> ent;
        ent.reserve(B + skip + (T - P));
        const bool ns = (skip > 0) && (skip < P);
        const int nsk = ns ? skip : 0;
        for (int j = 0; j < B; ++j) {
            QSlot s; s.z = &Z[(size_t) j * sc.D];
            if (warp) { int t0 = (int) ((long long) j * P / B), t1 = (int) ((long long) (j + 1) * P / B); s.pos = (t0 + t1) / 2; }
            else s.pos = j;
            ent.push_back({ s.pos, s });
        }
        if (nsk > 0) {
            std::vector<int> ord(P);
            for (int i = 0; i < P; ++i) ord[i] = i;
            std::partial_sort(ord.begin(), ord.begin() + nsk, ord.end(),
                              [&](int a, int b) { return sal[a] > sal[b]; });
            for (int u = 0; u < nsk; ++u) {
                const int i = ord[u];
                if (sal[i] < -1e8f) continue;
                QSlot s; s.tok = it.d.toks[i];
                s.pos = warp ? i : (B + u);
                ent.push_back({ s.pos, s });
            }
        }
        const int suf_base = B + nsk;
        for (int i = P; i < T; ++i) {
            QSlot s; s.tok = it.d.toks[i];
            s.pos = warp ? i : (suf_base + (i - P));
            ent.push_back({ s.pos, s });
        }
        std::stable_sort(ent.begin(), ent.end(),
                         [](const std::pair<int, QSlot> & a, const std::pair<int, QSlot> & b) { return a.first < b.first; });
        slots.clear();
        for (auto & e : ent) slots.push_back(e.second);
        if (strict_pos) {
            for (size_t i = 1; i < slots.size(); ++i)
                if (slots[i].pos <= slots[i - 1].pos) slots[i].pos = slots[i - 1].pos + 1;
        }
        B_out = B;
        return (int) slots.size();
    };

    // ---- batched mixed pass: B independent sequences, compressed codes + raw tokens per sequence
    auto mixed_batch = [&](const std::vector<std::vector<QSlot>> & per,
                           std::vector<std::vector<float>> & lgout) -> bool {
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
        for (size_t b = 0; b < per.size(); ++b)
            if (ridx[b] >= 0) llama_batch_ext_set_output_logits(E.batch, ridx[b], true);
        if (llama_process(E.ctx, LLAMA_PROCESS_TYPE_DECODE, E.batch) != 0) {
            fprintf(stderr, "FATAL: mixed batch decode failed (%zu seqs)\n", per.size());
            return false;
        }
        lgout.assign(per.size(), {});
        for (size_t b = 0; b < per.size(); ++b) {
            const float * lg = llama_get_logits_ith(E.ctx, ridx[b]);
            if (!lg) { fprintf(stderr, "FATAL: no logits seq %zu\n", b); return false; }
            lgout[b].assign(lg, lg + E.n_vocab);
        }
        return true;
    };

    struct Acc {
        double kl = 0, dpyes = 0, bce = 0, ms = 0, sum_pyes = 0;
        int n = 0, gold_hit = 0, gold_n = 0, t_hit = 0;
        long long slots = 0, slots_real = 0;
        double mean_kl() const { return n ? kl / n : 0; }
        double gold_pct() const { return gold_n ? 100.0 * gold_hit / gold_n : 0; }
        double agree_pct() const { return n ? 100.0 * t_hit / n : 0; }
        double mean_bce() const { return n ? bce / n : 0; }
    };

    auto eval_set = [&](const QGSidecar & sc, std::vector<Item> & items, float alpha, int skip, int budget,
                        bool warp, bool strict_pos, int batch, int B_override, Acc & A,
                        std::vector<std::pair<float, float>> * py_out,
                        const std::vector<std::vector<float>> * sal_pre = nullptr,
                        size_t * h0 = nullptr) -> bool {
        A = Acc();
        if (py_out) py_out->assign(items.size(), { 0.f, 0.f });
        std::vector<std::vector<float>> Zs(items.size());
        std::vector<std::vector<QSlot>> sl(items.size());
        std::vector<std::vector<float>> sal;
        std::vector<long long> sreal; sreal.reserve(items.size());
        if (sal_pre) sal = *sal_pre; else sal.assign(items.size(), {});
        for (size_t i = 0; i < items.size(); ++i) {
            if (!sal_pre) sc.salience(items[i].d.toks, items[i].P, items[i].q, tbl, sal[i]);
            int Btmp = 0;
            slots_for(items[i], sc, sal[i], alpha, skip, budget, warp, strict_pos, B_override, Zs[i], sl[i], Btmp);
            const int nsk = (skip > 0 && skip < items[i].P) ? skip : 0;
            sreal.push_back(Btmp + nsk + (items[i].T_real - items[i].P));
        }
        if (h0 && !sl.empty()) {
            size_t h = 1469598103934665603ULL;
            for (const QSlot & s : sl[0]) {
                h ^= (size_t) (uint32_t) s.pos; h *= 1099511628211ULL;
                if (s.z) { for (int d = 0; d < sc.D; d += 64) { uint32_t b; memcpy(&b, s.z + d, 4); h ^= b; h *= 1099511628211ULL; } }
                else { h ^= (uint32_t) s.tok; h *= 1099511628211ULL; }
            }
            *h0 = h;
        }
        const int step = std::max(1, batch);
        // Fixed-shape first pass (pass 0) is discarded when --passes 2: the fork's graph reuse makes
        // the first evaluation of a given ubatch shape differ from every later one, which is exactly
        // the Phase-1 "+/-0.07 KL drift". The second pass is bit-reproducible.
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
            if (ip + 1 < npass) continue;
            for (size_t k = 0; k < n; ++k) {
                Item & it = items[i0 + k];
                const float * l = lg[k].data();
                int am = -1;
                const double kl = pk_kl(l, it.pr, am, E.n_vocab);
                const double py = pyes_of(l);
                A.kl += kl; A.ms += ms / n; A.n++; A.slots += sl[i0 + k].size();
                if (i0 + k < sreal.size()) A.slots_real += sreal[i0 + k];
                A.dpyes += std::fabs(py - it.py_t); A.sum_pyes += py;
                if ((py >= 0.5) == (it.py_t >= 0.5)) A.t_hit++;
                if (!it.gold.empty()) {
                    A.gold_n++;
                    const bool g = (it.gold == "violation");
                    if ((py >= 0.5) == g) A.gold_hit++;
                    const double y = g ? 1.0 : 0.0;
                    const double p = std::min(1.0 - 1e-7, std::max(1e-7, py));
                    A.bce += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
                }
                if (py_out) (*py_out)[i0 + k] = { (float) py, (float) kl };
            }
        }
        return true;
    };

    // ---- variants
    struct Var { std::string name; float alpha = 16.f; int skip = 0, budget = 0, warp = 1; };
    auto load_variants = [&](const std::string & p) {
        std::vector<Var> vs;
        std::ifstream f(p);
        if (!f) { fprintf(stderr, "FATAL: cannot open variants %s\n", p.c_str()); return vs; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            Var v;
            if (!(ss >> v.name >> v.alpha >> v.skip >> v.budget >> v.warp)) continue;
            vs.push_back(v);
        }
        return vs;
    };

    auto binom2 = [](int b, int c) -> double {
        const int n = b + c;
        if (n == 0) return 1.0;
        const int k = std::min(b, c);
        auto lc = [](int nn, int kk) { double s = 0; for (int i = 0; i < kk; ++i) s += std::log((double) (nn - i)) - std::log((double) (i + 1)); return s; };
        double tail = 0;
        for (int i = 0; i <= k; ++i) tail += std::exp(lc(n, i) - n * std::log(2.0));
        return std::min(1.0, 2.0 * tail);
    };

    // ================================================================ qgsweep / drift
    if (mode == "qgsweep" || mode == "drift") {
        std::vector<std::map<std::string, std::string>> rows = read_jsonl(dval_jsonl);
        if (rows.empty()) { fprintf(stderr, "FATAL: no rows in %s\n", dval_jsonl.c_str()); return 1; }
        std::vector<Item> items = make_decision_items(rows);
        fprintf(stderr, "[p2] %s: %zu docs (rules %d tok, ctx %d)\n", mode.c_str(), items.size(),
                (int) E.tok(rules_text).size(), E.n_ctx);
        int nt = 0;
        const double tt0 = now_ms();
        for (auto & it : items) {
            if (!ensure_teacher(it)) return 1;
            if (it.ms_t > 0) nt++;
            make_q(it);
        }
        cache_save(cache_path);
        double tsum = 0; for (auto & it : items) tsum += it.ms_t;
        fprintf(stderr, "[p2] teacher: %d computed, %zu cached, %.1f s/student-doc avg\n", nt, items.size() - nt,
                (tsum / std::max(1, nt)) / 1000.0);

        std::vector<Var> vs = load_variants(variants_path);
        if (vs.empty()) { fprintf(stderr, "FATAL: no variants (--variants)\n"); return 1; }
        const bool strict_pos = strict_pos_flag;
        QGSidecar sc;
        sc.init(E.n_embd, side_rank, side_bot, vs[0].alpha, meta_rms, seed);
        if (!init_from.empty()) {
            if (!sc.load(init_from)) { fprintf(stderr, "WARN: cannot read sidecar %s, using init\n", init_from.c_str()); }
        }

        const int nrep = std::max(1, repeats);
        std::vector<std::vector<float>> sal_pre(items.size());
        {
            const double ts = now_ms();
            for (size_t i = 0; i < items.size(); ++i) sc.salience(items[i].d.toks, items[i].P, items[i].q, tbl, sal_pre[i]);
            fprintf(stderr, "[p2] salience precomputed for %zu docs in %.1f s (reused by all variants)\n",
                    items.size(), (now_ms() - ts) / 1000.0);
        }
        // aggregates
        struct VR { double kl = 0, kl2 = 0, gold = 0, agree = 0, ms = 0, dpy = 0, pyes = 0; int n = 0, reps = 0; long long slots = 0, slots_real = 0; };
        std::vector<VR> agg(vs.size());
        std::vector<std::vector<std::pair<float, float>>> perdoc(vs.size());
        std::vector<Acc> last_acc(vs.size());
        std::ofstream drep;
        if (mode == "drift") {
            drep.open(p2dir + "/drift_reps.csv");
            drep << "rep,variant,doc,pyes,kl,input_hash\n";
        }
        for (int r = 0; r < nrep; ++r) {
            for (size_t vi = 0; vi < vs.size(); ++vi) {
                const Var & v = vs[vi];
                Acc A;
                size_t h0 = 0;
                if (!eval_set(sc, items, v.alpha, v.skip, v.budget, v.warp != 0, strict_pos, batch_size, 0, A, &perdoc[vi], &sal_pre, &h0)) return 1;
                if (mode == "drift") {
                    for (size_t i = 0; i < items.size() && i < perdoc[vi].size(); ++i)
                        drep << r << "," << v.name << "," << items[i].d.id << "," << perdoc[vi][i].first
                             << "," << perdoc[vi][i].second << "," << h0 << "\n";
                    drep.flush();
                }
                VR & g = agg[vi];
                g.kl += A.mean_kl(); g.kl2 += A.mean_kl() * A.mean_kl();
                g.gold += A.gold_pct(); g.agree += A.agree_pct(); g.ms += A.ms / std::max(1, A.n);
                g.dpy += A.dpyes / std::max(1, A.n); g.pyes += A.sum_pyes / std::max(1, A.n);
                g.n += A.n; g.reps++; g.slots += A.slots; g.slots_real += A.slots_real;
                last_acc[vi] = A;
                fprintf(stderr, "[sweep] rep%d %-26s slots=%.0f(pad %lld) KL=%.4f gold=%5.1f%% agree=%5.1f%% %.0f ms/post\n",
                        r, v.name.c_str(), A.slots_real / (double) std::max(1, A.n), A.slots,
                        A.mean_kl(), A.gold_pct(), A.agree_pct(), A.ms / std::max(1, A.n));
                fflush(stderr);
            }
        }

        // per-doc csv (last repeat) with gold + teacher p(Yes)
        {
            std::ofstream pd(p2dir + "/" + (mode == "drift" ? "drift_perdoc.csv" : "sweep_perdoc.csv"));
            pd << "id,gold,tokens,suffix,teacher_pyes";
            for (auto & v : vs) pd << "," << v.name << "_pyes," << v.name << "_kl";
            pd << "\n";
            for (size_t i = 0; i < items.size(); ++i) {
                pd << items[i].d.id << "," << items[i].gold << "," << items[i].T_real << ","
                   << (items[i].T_real - items[i].P) << "," << items[i].py_t;
                for (size_t vi = 0; vi < vs.size(); ++vi) {
                    if (i < perdoc[vi].size()) pd << "," << perdoc[vi][i].first << "," << perdoc[vi][i].second;
                    else pd << ",,";
                }
                pd << "\n";
            }
        }

        // teacher reference
        int tg = 0, tn = 0;
        for (auto & it : items) if (!it.gold.empty()) { tn++; if ((it.py_t >= 0.5) == (it.gold == "violation")) tg++; }

        // paired McNemar vs baseline variant (index from --baseline name, else 0)
        int bi = 0;
        for (size_t vi = 0; vi < vs.size(); ++vi) if (vs[vi].name == baseline_name) bi = (int) vi;
        std::vector<std::array<int, 3>> mc(vs.size());
        for (size_t vi = 0; vi < vs.size(); ++vi) {
            int b = 0, c = 0, both = 0;
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].gold.empty() || i >= perdoc[vi].size() || i >= perdoc[bi].size()) continue;
                const bool g = (items[i].gold == "violation");
                const bool ca = ((perdoc[vi][i].first >= 0.5f) == g);
                const bool cb = ((perdoc[bi][i].first >= 0.5f) == g);
                if (ca && !cb) b++; else if (!ca && cb) c++; else if (ca) both++;
            }
            mc[vi] = { b, c, both };
        }

        {
            std::ofstream o(p2dir + "/" + (mode == "drift" ? "drift_results.json" : "sweep_results.json"));
            o << "{\n  \"mode\": \"" << mode << "\",\n";
            o << "  \"decision_model\": \"" << json_esc(mdesc) << "\",\n";
            o << "  \"gpu_index\": " << gpu << ",\n";
            o << "  \"eval_file\": \"" << json_esc(dval_jsonl) << "\",\n";
            o << "  \"docs\": " << items.size() << ",\n";
            o << "  \"budget_base\": " << qg_slots << ",\n";
            o << "  \"batch\": " << batch_size << ", \"repeats\": " << nrep << ", \"passes\": " << passes
              << ", \"strict_pos\": " << (strict_pos ? "true" : "false") << ",\n";
            o << "  \"ubatch\": " << n_ubatch << ", \"clear_data\": " << (Rq.clear_data ? "true" : "false") << ",\n";
            o << "  \"teacher_gold_pct\": " << (tn ? 100.0 * tg / tn : 0) << ", \"teacher_gold_n\": " << tn << ",\n";
            o << "  \"teacher_ms_per_post\": " << (tsum / std::max(1, nt)) << ",\n";
            o << "  \"variants\": [\n";
            for (size_t vi = 0; vi < vs.size(); ++vi) {
                const VR & g = agg[vi];
                const int rp = std::max(1, g.reps);
                const double kl_m = g.kl / rp;
                const long long A_real = g.slots_real;
                const double kl_sd = std::sqrt(std::max(0.0, g.kl2 / rp - kl_m * kl_m));
                o << "    {\"name\": \"" << vs[vi].name << "\", \"alpha\": " << vs[vi].alpha
                  << ", \"skip\": " << vs[vi].skip << ", \"budget\": " << vs[vi].budget
                  << ", \"warp\": " << vs[vi].warp
                  << ", \"slots_padded\": " << (g.slots / std::max(1, g.n))
                  << ", \"slots\": " << (A_real / std::max(1, g.n))
                  << ", \"kl\": " << kl_m << ", \"kl_sd_reps\": " << kl_sd
                  << ", \"gold_pct\": " << (g.gold / rp) << ", \"teacher_agree_pct\": " << (g.agree / rp)
                  << ", \"mean_abs_dpyes\": " << (g.dpy / rp) << ", \"mean_pyes\": " << (g.pyes / rp)
                  << ", \"ms_per_post\": " << (g.ms / rp)
                  << ", \"posts_per_hour\": " << (3600.0 * 1000.0 / std::max(1e-9, g.ms / rp))
                  << ", \"mcnemar_wins\": " << mc[vi][0] << ", \"mcnemar_losses\": " << mc[vi][1]
                  << ", \"mcnemar_p\": " << binom2(mc[vi][0], mc[vi][1]) << "}" << (vi + 1 < vs.size() ? "," : "") << "\n";
            }
            o << "  ],\n  \"baseline\": \"" << vs[bi].name << "\"\n}\n";
        }
        fprintf(stderr, "[p2] wrote %s/%s_results.json\n", p2dir.c_str(), mode.c_str());
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    // ================================================================ qgtrain
    if (mode == "qgtrain") {
        auto tr = make_decision_items(read_jsonl(p2dir + "/posts_calib_train40.jsonl"));
        auto va = make_decision_items(read_jsonl(p2dir + "/posts_calib_val20.jsonl"));
        auto ev = make_decision_items(read_jsonl(p2dir + "/posts_eval100.jsonl"));
        auto md = make_general_items(read_jsonl(p2dir + "/posts_multidomain50.jsonl"), 8);
        if (tr.empty() || va.empty() || ev.empty()) { fprintf(stderr, "FATAL: empty split\n"); return 1; }
        fprintf(stderr, "[qgt] calib_train=%zu calib_val=%zu eval100=%zu multidomain=%zu\n",
                tr.size(), va.size(), ev.size(), md.size());
        int nt = 0;
        auto warm = [&](std::vector<Item> & set) -> bool {
            for (auto & it : set) {
                if (!ensure_teacher(it)) return false;
                if (it.ms_t > 0) nt++;
                make_q(it);
            }
            return true;
        };
        if (!warm(tr) || !warm(va) || !warm(ev)) return 1;
        cache_save(cache_path);
        if (!warm(md)) return 1;
        fprintf(stderr, "[qgt] teachers ready (%d freshly computed)\n", nt);

        QGSidecar sc;
        sc.init(E.n_embd, side_rank, side_bot, side_alpha, meta_rms, seed);
        if (!init_from.empty() && sc.load(init_from))
            fprintf(stderr, "[qgt] resumed sidecar from %s (%d params)\n", init_from.c_str(), sc.n_params());
        const int D = E.n_embd, R = sc.R, BOT = sc.BOT;
        fprintf(stderr, "[qgt] sidecar params=%d (%.1f KB fp32)  R=%d BOT=%d alpha_base=%.1f  lambda_bce=%.2f\n",
                sc.n_params(), sc.n_params() * 4.0 / 1024.0, R, BOT, sc.alpha_base, lambda_bce);

        // blocks: perturbation magnitude per block, lr multiplier per block
        struct Blk { int off, len; float lrmul, cs; };
        std::vector<Blk> blocks = {
            { sc.o_wq, R * D, 1.0f, 0.05f },
            { sc.o_wk, R * D, 0.5f, 0.02f },
            { sc.o_g,  D,     0.25f, 0.02f },
            { sc.o_vd, BOT * D, 0.5f, 0.01f },
            { sc.o_bd, BOT,   0.25f, 0.01f },
            { sc.o_ud, D * BOT, 0.5f, 0.005f },
            { sc.o_a,  1,     0.25f, 0.10f },
        };

        const bool sp = strict_pos_flag;
        const int trn_batch = 1;
        Acc A0;
        passes = 2;
        if (!eval_set(sc, va, sc.alpha_base, side_skip, side_budget, side_warp != 0, sp, trn_batch, 0, A0, nullptr)) return 1;
        passes = 1;
        fprintf(stderr, "[qgt] iter0 calib_val: KL=%.4f gold=%.1f%% agree=%.1f%% bce=%.4f\n",
                A0.mean_kl(), A0.gold_pct(), A0.agree_pct(), A0.mean_bce());
        double best_score = -A0.mean_kl() + sel_w * (A0.gold_pct() / 100.0 - 0.5);
        std::vector<float> th_best = sc.th;
        Acc bestA = A0;
        int best_it = 0;
        std::vector<double> m1(sc.N, 0.0), v1(sc.N, 0.0);
        double a0_cur = a0;
        int adam_step = 0, no_improve = 0;
        std::vector<int> order(tr.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
        Rng rng(seed * 6364136223846793005ULL + 1442695040888963407ULL);
        std::ofstream prog(p2dir + "/qgtrain_progress.csv");
        prog << "iter,a_k,c_k,kl_plus,kl_minus,val_kl,val_gold,val_agree,val_bce,elapsed_s\n";
        const double t0 = now_ms();
        std::vector<float> thp, thm;
        std::vector<std::vector<float>> Zt(tr.size()), slt(tr.size());
        std::vector<std::vector<float>> salt(tr.size());
        int iters_done = 0;

        auto eval_docs_th = [&](const std::vector<float> & th, const std::vector<Item *> & docs,
                                double & kl, double & bce) -> bool {
            QGSidecar s2 = sc; s2.th = th;
            kl = 0; bce = 0;
            for (size_t k = 0; k < docs.size(); ++k) {
                Item & it = *docs[k];
                std::vector<float> sal, Z; std::vector<QSlot> sl;
                int B = 0;
                s2.salience(it.d.toks, it.P, it.q, tbl, sal);
                const float al = s2.alpha_base + s2.th[s2.o_a];
                const int nslots = slots_for(it, s2, sal, al, side_skip, side_budget, side_warp != 0, sp, 0, Z, sl, B);
                (void) nslots;
                std::vector<std::vector<QSlot>> one{ sl };
                std::vector<std::vector<float>> lg;
                if (!mixed_batch(one, lg)) return false;
                int am = -1;
                kl += pk_kl(lg[0].data(), it.pr, am, E.n_vocab);
                if (!it.gold.empty()) {
                    const double py = pyes_of(lg[0].data());
                    const double y = (it.gold == "violation") ? 1.0 : 0.0;
                    const double p = std::min(1.0 - 1e-7, std::max(1e-7, py));
                    bce += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
                }
            }
            kl /= std::max<size_t>(1, docs.size());
            bce /= std::max<size_t>(1, docs.size());
            return true;
        };

        for (int k = 0; k < iters; ++k) {
            const double el_h = (now_ms() - t0) / 3600000.0;
            if (el_h >= max_hours) { fprintf(stderr, "[qgt] time budget reached at iter %d\n", k); break; }
            const double fk = (double) k / std::max(1, iters - 1);
            const double ft = el_h / std::max(1e-9, max_hours);
            const double frac = std::min(1.0, std::max(fk, ft));
            const double cosf = 0.5 * (1.0 + std::cos(M_PI * frac));
            const double a_k = a0_cur * (0.05 + 0.95 * cosf);
            const double c_k = c0 * (0.1 + 0.9 * cosf);

            for (size_t i = order.size(); i > 1; --i) {
                size_t j = (size_t) (rng.uni() * i);
                if (j >= i) j = i - 1;
                std::swap(order[i - 1], order[j]);
            }
            std::vector<Item *> mbset;
            for (int i = 0; i < std::min<int>(mb, (int) tr.size()); ++i) mbset.push_back(&tr[order[i]]);

            thp = sc.th; thm = sc.th;
            for (auto & b : blocks) {
                const float cc = (float) (c_k * b.cs);
                for (int i = 0; i < b.len; ++i) {
                    const float s = rng.sign();
                    thp[b.off + i] += cc * s;
                    thm[b.off + i] -= cc * s;
                }
            }
            double kp = 0, bp = 0, km = 0, bm = 0;
            passes = 1;
            if (!eval_docs_th(thp, mbset, kp, bp)) break;
            if (!eval_docs_th(thm, mbset, km, bm)) break;
            const double Lp = kp + lambda_bce * bp, Lm = km + lambda_bce * bm;
            const double g_scalar = (Lp - Lm) / (2.0 * c_k);
            adam_step++;
            const double b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 1e-6;
            const double bc1 = 1.0 - std::pow(b1, adam_step), bc2 = 1.0 - std::pow(b2, adam_step);
            for (auto & b : blocks) {
                const double cb = std::max(1e-12, c_k * (double) b.cs);
                const double maxstep = 2.0 * cb * b.lrmul;
                for (int i = 0; i < b.len; ++i) {
                    const int gi = b.off + i;
                    const double g = g_scalar * ((thp[gi] - thm[gi]) > 0 ? 1.0 : -1.0) / (double) b.cs;
                    m1[gi] = b1 * m1[gi] + (1 - b1) * g;
                    v1[gi] = b2 * v1[gi] + (1 - b2) * g * g;
                    const double mh = m1[gi] / bc1, vh = v1[gi] / bc2;
                    double step = a_k * b.lrmul * mh / (std::sqrt(vh) + eps);
                    step = std::min(maxstep, std::max(-maxstep, step));
                    sc.th[gi] -= (float) (step + a_k * wd * sc.th[gi]);
                }
            }
            // keep the parameterisation in the regime where it means something
            for (int d = 0; d < D; ++d) sc.th[sc.o_g + d] = std::min(1.6f, std::max(0.4f, sc.th[sc.o_g + d]));
            for (int i = 0; i < R * D; ++i) {
                sc.th[sc.o_wq + i] = std::min(0.5f, std::max(-0.5f, sc.th[sc.o_wq + i]));
                sc.th[sc.o_wk + i] = std::min(2.0f, std::max(-2.0f, sc.th[sc.o_wk + i]));
            }
            for (int i = 0; i < BOT * D; ++i) sc.th[sc.o_ud + i] = std::min(1.0f, std::max(-1.0f, sc.th[sc.o_ud + i]));
            sc.th[sc.o_a] = std::min(12.f, std::max(-12.f, sc.th[sc.o_a]));
            iters_done = k + 1;
            prog << k << "," << a_k << "," << c_k << "," << Lp << "," << Lm << ",,,,," << (now_ms() - t0) / 1000.0 << "\n";
            prog.flush();
            if ((k % 5) == 0)
                fprintf(stderr, "[qgt] it=%d/%d a=%.4f c=%.3f L+=%.4f L-=%.4f best(KL=%.4f gold=%.1f%%) t=%.1f min\n",
                        k, iters, a_k, c_k, Lp, Lm, bestA.mean_kl(), bestA.gold_pct(), (now_ms() - t0) / 60000.0);

            const bool do_val = ((k + 1) % val_every == 0) || (k + 1 == iters);
            if (do_val) {
                Acc Av;
                passes = 2;
                if (!eval_set(sc, va, sc.alpha_base + sc.th[sc.o_a], side_skip, side_budget, side_warp != 0, sp, 1, 0, Av, nullptr)) break;
                passes = 1;
                prog << k << "," << a_k << "," << c_k << ",,,," << Av.mean_kl() << "," << Av.gold_pct() << ","
                     << Av.agree_pct() << "," << Av.mean_bce() << "\n";
                prog.flush();
                const double s = -Av.mean_kl() + sel_w * (Av.gold_pct() / 100.0 - 0.5);
                fprintf(stderr, "[qgt val] it=%d KL=%.4f gold=%.1f%% agree=%.1f%% bce=%.4f score=%.4f t=%.1f min\n",
                        k, Av.mean_kl(), Av.gold_pct(), Av.agree_pct(), Av.mean_bce(), s, (now_ms() - t0) / 60000.0);
                if (s > best_score) {
                    best_score = s; th_best = sc.th; bestA = Av; best_it = k; no_improve = 0;
                    sc.save(p2dir + "/best_sidecar.bin");
                    fprintf(stderr, "[qgt val] new best -> best_sidecar.bin\n");
                } else if (++no_improve >= 3) {
                    sc.th = th_best;
                    std::fill(m1.begin(), m1.end(), 0.0);
                    std::fill(v1.begin(), v1.end(), 0.0);
                    adam_step = 0; a0_cur = std::max(a0 * 0.05, a0_cur * 0.6); no_improve = 0;
                    fprintf(stderr, "[qgt val] rollback to best it=%d, adam reset, a0_cur=%.5f\n", best_it, a0_cur);
                }
                fflush(stderr);
            }
        }
        prog.close();
        sc.th = th_best;
        sc.save(p2dir + "/best_sidecar.bin");
        const double minutes = (now_ms() - t0) / 60000.0;

        // final, held-out evaluation: eval100 + multidomain (never used for selection)
        Acc E0, E1, M0, M1;
        passes = 2;
        QGSidecar zero;
        zero.init(E.n_embd, R, BOT, side_alpha, meta_rms, seed);      // exact zero-shot (Wq=0, g=1, U=0)
        std::vector<std::pair<float, float>> pz, pt;
        if (!eval_set(zero, ev, side_alpha, side_skip, side_budget, side_warp != 0, sp, 1, 0, E0, &pz)) return 1;
        if (!eval_set(sc, ev, sc.alpha_base + sc.th[sc.o_a], side_skip, side_budget, side_warp != 0, sp, 1, 0, E1, &pt)) return 1;
        // multi-domain: 4x compression of each text, same sidecar
        std::vector<int> Bs(md.size(), 0);
        for (size_t i = 0; i < md.size(); ++i) Bs[i] = std::max(8, md[i].P / 4);
        Acc M0a, M1a;
        {
            // zero-shot and trained on the same per-doc budget: run twice with an explicit override list
            auto eval_md = [&](const QGSidecar & s, Acc & A) -> bool {
                A = Acc();
                for (size_t i = 0; i < md.size(); ++i) {
                    std::vector<float> sal, Z; std::vector<QSlot> sl; int B = 0;
                    s.salience(md[i].d.toks, md[i].P, md[i].q, tbl, sal);
                    const float al = s.alpha_base + s.th[s.o_a];
                    slots_for(md[i], s, sal, al, 0, 0, true, sp, Bs[i], Z, sl, B);
                    std::vector<std::vector<QSlot>> one{ sl };
                    std::vector<std::vector<float>> lg;
                    const double t1 = now_ms();
                    if (!mixed_batch(one, lg)) return false;
                    const double ms = now_ms() - t1;
                    int am = -1;
                    const double kl = pk_kl(lg[0].data(), md[i].pr, am, E.n_vocab);
                    const double py = pyes_of(lg[0].data());
                    A.kl += kl; A.ms += ms; A.n++; A.slots += sl.size();
                    A.dpyes += std::fabs(py - md[i].py_t);
                    if ((py >= 0.5) == (md[i].py_t >= 0.5)) A.t_hit++;
                }
                return true;
            };
            if (!eval_md(zero, M0a)) return 1;
            if (!eval_md(sc, M1a)) return 1;
        }
        M0 = M0a; M1 = M1a;
        (void) M0; (void) M1;

        // paired McNemar eval100: trained vs zero-shot (gold)
        int b = 0, c = 0, bothok = 0;
        {
            for (size_t i = 0; i < ev.size() && i < pz.size() && i < pt.size(); ++i) {
                if (ev[i].gold.empty()) continue;
                const bool g = (ev[i].gold == "violation");
                const bool ca = ((pt[i].first >= 0.5f) == g), cb = ((pz[i].first >= 0.5f) == g);
                if (ca && !cb) b++; else if (!ca && cb) c++; else if (ca) bothok++;
            }
        }
        const double mp = binom2(b, c);

        {
            std::ofstream o(p2dir + "/qgtrain_results.json");
            o << "{\n  \"experiment\": \"phase2_trainable_query_guided_sidecar\",\n";
            o << "  \"decision_model\": \"" << json_esc(mdesc) << "\",\n";
            o << "  \"gpu_index\": " << gpu << ",\n";
            o << "  \"sidecar\": {\"params\": " << sc.n_params() << ", \"rank\": " << R << ", \"bot\": " << BOT
              << ", \"kb_fp32\": " << sc.n_params() * 4.0 / 1024.0 << ",\n";
            o << "     \"prelude\": \"per-dim gate g (init 1)\", \"scorer\": \"Wq,Wk low-rank bilinear + cosine\",\n";
            o << "     \"coda\": \"residual U tanh(Vz+b) (init U=0)\", \"alpha_base\": " << side_alpha
              << ", \"alpha_learned\": " << (side_alpha + sc.th[sc.o_a]) << "},\n";
            o << "  \"objective\": {\"kl\": \"teacher top-64 at readout\", \"bce_lambda\": " << lambda_bce
              << ", \"selector\": \"-val_kl + " << sel_w << "*gold_frac (NOT gen_kl)\"},\n";
            o << "  \"train\": {\"docs\": " << tr.size() << ", \"val_docs\": " << va.size()
              << ", \"iters_requested\": " << iters << ", \"iters_done\": " << iters_done
              << ", \"mb\": " << mb << ", \"minutes\": " << minutes
              << ", \"best_iter\": " << best_it << ", \"a0\": " << a0 << ", \"c0\": " << c0 << "},\n";
            o << "  \"calib_val_best\": {\"kl\": " << bestA.mean_kl() << ", \"gold_pct\": " << bestA.gold_pct()
              << ", \"teacher_agree_pct\": " << bestA.agree_pct() << ", \"bce\": " << bestA.mean_bce() << "},\n";
            o << "  \"eval100_zero_shot\": {\"kl\": " << E0.mean_kl() << ", \"gold_pct\": " << E0.gold_pct()
              << ", \"teacher_agree_pct\": " << E0.agree_pct() << ", \"mean_abs_dpyes\": " << (E0.dpyes / std::max(1, E0.n))
              << ", \"ms_per_post\": " << (E0.ms / std::max(1, E0.n)) << ", \"slots\": " << (E0.slots / std::max(1, E0.n)) << "},\n";
            o << "  \"eval100_sidecar\": {\"kl\": " << E1.mean_kl() << ", \"gold_pct\": " << E1.gold_pct()
              << ", \"teacher_agree_pct\": " << E1.agree_pct() << ", \"mean_abs_dpyes\": " << (E1.dpyes / std::max(1, E1.n))
              << ", \"ms_per_post\": " << (E1.ms / std::max(1, E1.n)) << ", \"slots\": " << (E1.slots / std::max(1, E1.n)) << "},\n";
            o << "  \"eval100_mcnemar_sidecar_vs_zero\": {\"wins\": " << b << ", \"losses\": " << c
              << ", \"both_correct\": " << bothok << ", \"p\": " << mp << "},\n";
            o << "  \"multidomain50_4x\": {\"zero_kl\": " << M0.mean_kl() << ", \"sidecar_kl\": " << M1.mean_kl()
              << ", \"zero_agree_pct\": " << M0.agree_pct() << ", \"sidecar_agree_pct\": " << M1.agree_pct()
              << ", \"docs\": " << md.size() << "},\n";
            o << "  \"checkpoint\": \"phase2/best_sidecar.bin\"\n}\n";
        }
        fprintf(stderr, "[qgt] DONE iters=%d eval100 zero-shot gold=%.1f%% KL=%.4f -> sidecar gold=%.1f%% KL=%.4f (mcnemar %d/%d p=%.3f)\n",
                iters_done, E0.gold_pct(), E0.mean_kl(), E1.gold_pct(), E1.mean_kl(), b, c, mp);
        llama_batch_ext_free(E.batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    }  // phase-2 block
