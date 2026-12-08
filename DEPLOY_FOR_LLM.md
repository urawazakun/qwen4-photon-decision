# DEPLOY_FOR_LLM — self-contained deployment spec for an autonomous agent

**Audience:** an LLM coding agent (Claude / Gemini / Codex / similar) with shell access, no prior
context beyond this file. **Goal:** get the **Phase 3 adaptive non-uniform 384-slot packer**
(`b32_mean_256_128`, Explicit or Dual-Pass) running end-to-end on the weights in `weights/`, on
Windows or Linux, and produce the same *kind* of measurement this repository reports.

**Read this first:** this is a **v0.2** research release. The default path is Phase 3: **84.8 ± 2.2 %
gold** on the author's 100 posts (4 independent processes) against a **94.0 %** uncompressed teacher,
so a **9.2-point gap remains**. Deploying it will not give you a production-grade classifier. It
gives you a fast, reproducible research baseline at **~374 ms/post**.

**Scope and standing:** this is an independent clean-room research implementation inspired by
arXiv:2512.20687. It is **not affiliated with, sponsored by, or endorsed by Fujitsu Limited or the
PHOTON authors**, and it **grants no third-party patent rights**. MIT covers only this repository's
own code and weights.

Everything below is verified against the shipped files. Where a step depends on an external
artifact you must obtain yourself, it is marked **[EXTERNAL]** and comes with an assertion you can
run to confirm you have the right thing.

---

## 0. Fast path (copy-paste checklist)

| # | Step | Verify with |
|---|---|---|
| 1 | Clone this repo | `git rev-parse --short HEAD` |
| 2 | Obtain the GGUF backbone **[EXTERNAL]** | 2 shards, `IQ3_XXS`, ~3.0625 bpw |
| 3 | Obtain the Qwen4 llama.cpp fork **[EXTERNAL]** | `grep -l qwen4exp llama.cpp/src/models/*` |
| 4 | Build the fork (CUDA) | `llama.lib` / `libllama.a` exists |
| 5 | Build the harness | binary links, `--mode selftest` if present |
| 6 | Verify weight hashes | sha256 matches §2 |
| 7 | Prepare `data/` (rules + posts) | `wc -c data/rules_full.txt` > 200 |
| 8 | `--mode precompute` | `work/emb_table.bin` exists |
| 9 | `--mode p3rep` with the mandatory flags (Explicit), or `--mode p3dual` (no boundary) | per-variant line printed |
| 10 | Validate the output JSON | `teacher_gold_pct`, `variants[]` present |

---

## 1. What you are deploying (facts, not marketing)

| Item | Value |
|---|---|
| Backbone | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, 3.0625 bpw, 40 layers (30 GDN + 10 full attention), `n_embd=2048`, `n_vocab=248320`, 2 GGUF shards |
| Packer (default) | **adaptive non-uniform 384**: 256 raw tokens (32-token blocks scored by *mean* cosine) + 128 mean-pooled overview vectors, plus the untouched raw suffix |
| Packer (alt) | **Dual-Pass**: no caller-supplied boundary; the trailing 128 tokens are auto-extracted as the focus query, everything before it is compressed |
| Positions | raw tokens keep their true positions; an overview slot sits at the integer centroid of the span it absorbed (RoPE warp) |
| Readout | final token of the suffix — the same position at which the teacher reads p(Yes) |
| Cost | 374 ms/post vs 4,897–6,448 ms/post uncompressed |
| Accuracy | 84.8 ± 2.2 % gold (4 processes) on the author's 100 posts; Dual-Pass 83.5 % with FN 7.5/50. Uncompressed teacher 94.0 % |
| Decision rule | p(Yes) >= 0.50 by default; **tau = 0.35** (fn-cost 2) when false negatives matter more than false positives |

**Terminology:** in this project the model is always called the **Decision Model** (決定モデル).
Do not rename it in generated artifacts.

---

## 2. Step 1 — clone and verify the repo

```bash
git clone https://github.com/urawazakun/qwen4-photon-decision.git
cd qwen4-photon-decision
```

Verify the two weight files before you use them:

```bash
sha256sum weights/best_sidecar_qg.bin      # or: shasum -a 256 on macOS
sha256sum weights/best_chunker_fix384.bin
```

| file | bytes | sha256 |
|---|---|---|
| `weights/best_sidecar_qg.bin` | 139,308 | `8879c020cd19fcea342ed0616454cfe9dfe9ee90b6a25f82869bee60973f0187` |
| `weights/best_chunker_fix384.bin` | 540,868 | `ca38acd717f176e125e91c07341080db9048e4c6230ebbb04f6ebe1dcb083910` |

**Assertion:** if either hash differs, stop. Do not "fix" the header — the loader will accept a
wrong-but-magic-matching file and silently produce garbage. Full binary layout is in
`weights/WEIGHTS_MANIFEST.json` (24-byte header for the sidecar, 44-byte header for the chunker,
little-endian float32 tensors).

---

## 3. Step 2 — fetch the GGUF backbone **[EXTERNAL]**

The backbone is **not** in this repo (18 GB of weights, third-party licence). Resolve the
Hugging Face repository named `Qwen4-35B-A3B-GSQ-RCO-GGUF` and pull the `IQ3_XXS` shards:

```bash
pip install -U "huggingface_hub[cli]"
mkdir -p models
hf download <OWNER>/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --include "*IQ3_XXS*" --local-dir models
```

**Assertion (all three must hold):**

```bash
ls models | grep -c IQ3_XXS                            # -> 2
ls models | grep -q 00001-of-00002                     # shard 1
ls models | grep -q 00002-of-00002                     # shard 2
```

Expected filenames (exact):

```
models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

`--model` must point at **shard 00001**; the loader follows the shard split itself.

If the repository id does not resolve: do **not** substitute a different quantisation or a
different model family. Both sidecars are bound to `n_embd=2048` and to this tokenizer's
vocabulary (`n_vocab=248320`). A `Q2_K_XL` or `BF16` build of the same model would fit the
embedding width but was not the quantisation these numbers were measured on, and the teacher
logits that define every KL number here come from the IQ3_XXS build.

---

## 4. Step 3 — obtain the llama.cpp fork **[EXTERNAL]**

The harness is **not** upstream-compatible. It uses five things that stock `llama.cpp` does not
have:

1. the `qwen4exp` architecture registration (GGUF key `qwen4exp.full_attention_interval`),
2. `llama_batch_ext_add_embd` / `llama_batch_ext_add_token` / `llama_batch_ext_set_pos`
   (an extended batch API),
3. `llama_set_embeddings_layer_inp(ctx, layer, bool)` + `llama_get_embeddings_layer_inp`
   (layer-0 input capture — this is how the sidecar gets its embeddings),
4. `llama_memory_clear(mem, bool)` with the data-reset semantics,
5. `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)` returning an int status.

A stock clone will fail at compile time on these symbols. That failure is the correct outcome —
it tells you the fork is missing. Obtain the GSQ-RCO llama.cpp fork that accompanies the GGUF
distribution and place it at `./llama.cpp`:

```bash
git clone <FORK_URL> llama.cpp
```

**Assertion:**

```bash
grep -rl "qwen4exp" llama.cpp/src/models/ | head
grep -rq "llama_batch_ext_add_embd" llama.cpp/include/llama.h && echo fork-ok
grep -rq "llama_set_embeddings_layer_inp" llama.cpp/include/llama.h && echo capture-ok
```

Both echoes must print. If they do not, you have the wrong tree — do not patch around it; the
semantics of the QSA indexer (which is what makes `--ubatch` a modelling parameter, §7) live in
that fork.

---

## 5. Step 4 — build

### 5.1 Build the fork

Windows (MSVC 2022 + CUDA 11.8, sm_70 — the configuration the measurements were taken on):

```bat
cmake -S llama.cpp -B build-llama -G "Visual Studio 17 2022" -A x64 ^
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 ^
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build-llama --config Release -j 8
```

Linux:

```bash
cmake -S llama.cpp -B build-llama -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build-llama -j"$(nproc)"
```

`CMAKE_CUDA_ARCHITECTURES=70` is for V100. On Ampere/Ada use `80`/`86`/`89`; on Hopper `90`.
Everything else is unchanged. A CPU-only build works functionally but the per-post times in this
repo (374 ms for the Phase-3 packer) assume a V100 and will not reproduce.

### 5.2 Build the harness

Windows (run inside a `vcvars64` shell; adjust the lib dirs if your generator puts `Release/`
somewhere else):

```bat
cl /nologo /O2 /EHsc /std:c++17 /MD /openmp /W3 ^
  /I llama.cpp\include /I llama.cpp\ggml\include /I src ^
  src\phase3_adaptive.cpp /Fo:work\p3.obj /Fe:work\phase3_adaptive.exe ^
  /link /LIBPATH:build-llama\src\Release ^
        /LIBPATH:build-llama\ggml\src\Release ^
        /LIBPATH:build-llama\ggml\src\ggml-cuda\Release ^
  llama.lib ggml.lib ggml-base.lib ggml-cpu.lib ggml-cuda.lib ^
  cudart.lib cublas.lib cublasLt.lib cuda.lib vcomp.lib advapi32.lib ole32.lib user32.lib
```

Linux:

```bash
g++ -O2 -std=c++17 -fopenmp -I llama.cpp/include -I llama.cpp/ggml/include -I src \
  src/phase3_adaptive.cpp -o work/phase3_adaptive \
  $(find build-llama -name 'libllama.a' -o -name 'libggml.a' -o -name 'libggml-base.a' \
      -o -name 'libggml-cpu.a' -o -name 'libggml-cuda.a' | tr '\n' ' ') \
  -lcudart -lcublas -lcublasLt -lpthread -ldl -lm
```

Notes that save time:

- `src/phase3_adaptive.cpp` `#include`s `phase2_sidecar.h` and `phase3_modes.inc` **by relative
  name** — they must stay next to it in `src/` (they do; do not move them). It is one translation
  unit: `src/phase3_adaptive.cpp` alone is the Phase-3 harness; it also carries the chunker
  probe/precompute/selftest modes and the Phase-1 `qgeval` path.
- `src/phase2_harness.cpp` is the Phase-2-only harness (it `#include`s `phase2_modes.inc`) and
  builds the same way. `src/exp4_query_guided.cpp` and `src/uc_rope_warp.cpp` are standalone
  Phase-1 harnesses (drop `-I src`, point at the one file).
- If `libggml-cuda.a` is the only missing symbol source, confirm CUDA was actually found:
  `grep GGML_CUDA build-llama/CMakeCache.txt` → `GGML_CUDA:BOOL=ON`.

---

## 6. Step 5 — prepare inputs (all of these are yours; none are in the repo)

The repository deliberately ships **no evaluation data**: no posts, no rule document, no teacher
logits, no embedding table. You supply them.

```
data/rules_full.txt       the rule document to judge against. >= 200 bytes, UTF-8.
data/posts_eval.jsonl     one JSON object per line: {"id":"...","text":"...","expect":"violation"|"clean"}
work/                     scratch: emb_table.bin, teacher_*.txt, outputs
out/                      your result JSONs
```

`expect` is compared **literally**: `"violation"` means the positive class; any other value is
treated as clean. `id` is used in the prompt and must be unique. `text` is the post body.

Create a minimal variant file (whitespace-separated; `#` comment lines are skipped). The columns are
`name bs score raw total [beta] [alpha] [strict]`:

```
# name              bs  score   raw  total  [beta] [alpha] [strict]
b32_mean_256_128    32  mean    256  384
b32_mean_192_192    32  mean    192  384
b64_hyb_256_128     64  hybrid  256  384    1.0
```

`total` is the **prefix** budget in slots (384 here); the raw suffix is added on top. `score` is
`mean`, `max`, `hybrid` or `custom`. Only `mean` is worth using: `max` lets one spuriously similar
token dominate a block and selects decoy spans (54–75 % gold in the sweep), while `hybrid` reaches
the best KL (~0.27) but only Phase-2-level gold (~78 %).

---

## 7. Step 6 — the mandatory protocol (this is the part that goes wrong)

Three flags are **not optional**. They encode findings from the research, and omitting any of
them gives you numbers that look plausible and are wrong.

### 7.1 `--ubatch >= max_slots` — use `--ubatch 1024`

`n_ubatch` is a **modelling parameter** of this architecture, not a throughput knob. The readout
selects `n_sel = kpool * min(n_pool, indexer_top_k / kpool)` plus a tail remainder, where `n_pool`
is the number of 16-token pools **in the current ubatch**. Change the ubatch and you change how
much of the compressed sequence the readout is allowed to see.

Measured on the same slot list and the same weights:

| ubatch | KL (warp) | KL (dense) | intra-process spread |
|---|---|---|---|
| 256 | 0.1887 | 0.2627 | 0.000 |
| 384 | 0.1756 | 0.4012 | 0.000 |
| 512 | 0.1768 | 0.3364 | **0.215** |
| 1024 | 0.2224 | 0.3510 | 0.000 |

The Phase-3 configurations emit ~494 slots on average (384 prefix slots + a ~130-token suffix), so
**`--ubatch 1024`** keeps every compressed sequence in a single ubatch. This is the same constraint
that forced 1024 in Phase 2, where the largest variant reached 915 slots. If your suffix is long
or you raise the prefix budget, recompute the maximum slot count and raise `--ubatch` above it.

### 7.2 `--p2-clear 1`

Resets the recurrent/KV cache with data semantics between passes (`llama_memory_clear(mem, true)`).
`0` leaves dirty state and shifts KL by ~0.1 (0.351 → 0.453 on ub1024 dense). It does **not** fix
the residual nondeterminism — nothing does (§7.5) — but it is the correct default.

### 7.3 `--rope-warp` (or `warp=1` in the variant row)

Places each pooled slot at the centroid of the span it absorbed instead of at its artificial
index. It was the single most consistent knob in the sweep (all top-9 variants have `warp=1`;
dense twins lose 3–12 gold points). It costs nothing: no extra parameters, no extra compute.

### 7.4 `--passes 2` and `--batch 1`

The first evaluation of a given shape in a process is the outlier; pass 2 onward is stable.
Batching is a **net loss**: at B=8 the per-post cost is 12 % worse *and* the answer changes
(KL 0.324 → 0.384, gold 92.5 → 77.5 on the same 40 posts). Keep `--batch 1`.

### 7.5 Replicate across processes and quote the spread

The mixed path (pooled codes + raw tokens) is **not bit-reproducible across processes**: two
processes with identical arguments, identical input hash and identical teacher disagree on 40/40
documents, mean |ΔKL| 0.123, max 0.83. The teacher path *is* bit-identical, so this is specific to
the mixed embedding+token batch. Practical consequences:

- run each configuration in **≥ 3 separate processes** and report mean `[min–max]`;
- the process-level noise floor is **±0.06 KL and ±5–8 gold points on 33 posts**;
- **never** claim a difference smaller than 0.1 KL or ~8 gold points from a single process.
  The Phase-3 winner is quoted from 4 processes (84 / 88 / 85 / 82).

### 7.6 The decision rule, and tau = 0.35 when FN hurts more

The readout is a single p(Yes). `p >= 0.50` is the default. Phase 4 calibrated the threshold on a
20-post split disjoint from the 100-post evaluation, choosing the smallest false-negative count
first and the larger tau second:

| tau | FN/50 | Recall % | FP/50 | Precision % | gold % |
|---|---|---|---|---|---|
| 0.50 | 12 | 76.0 | 2 | 95.0 | 86.0 |
| **0.35** | **2** | **96.0** | 14 | 77.4 | 84.0 |
| 0.25 | 1 | 98.0 | 28 | 63.6 | 71.0 |

If false negatives are the expensive error, use **tau = 0.35** (`fn-cost 2`): 96.0 % recall at
14/50 false positives, ~374 ms/post. Below 0.35 the curve buys the last violation with a very large
FP increase, and at 0.25 gold drops to 71 %. Re-calibrate tau on your own labels; do not port 0.35
blindly, because it is a property of this quantisation and this prompt, not a constant.

Do **not** try to reach the same operating point by writing the instruction into the text:

- into the **rule body** it works on the uncompressed teacher (FN 1, FP 3) but makes things worse
  through the packer — FN 12 → 19 at the same tau, because the instruction dilutes like every
  other clause;
- into the **DECISION suffix** it collapses every arm including the teacher to "always Yes"
  (FP 48–50/50, gold 50–51 %, indistinguishable from reject-all).

---

## 8. Step 7 — run it end to end

Set the paths once (all defaults are repo-relative; the CLI flags win):

```bash
export DECISION_LAB=.              # repo root
export DECISION_P3_DIR=work        # teacher caches and per-doc CSVs (defaults to --dir)
export MODEL=models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

### 8.1 Build the layer-0 embedding table (`--mode precompute`, once)

```bash
./work/phase3_adaptive --mode precompute --gpu-index 0 --ctx 8192 --ubatch 1024 \
  --model  "$MODEL" \
  --rules  data/rules_full.txt \
  --dir    work \
  --train  data/posts_eval.jsonl \
  --gval   data/posts_eval.jsonl \
  --dval   data/posts_eval.jsonl
```

What it does: decodes every document, captures layer-0 input embeddings, accumulates the corpus
embedding RMS, writes `work/emb_table.bin` plus `work/teacher_*_c4.txt`. This is the only step
that needs the teacher for every document upfront; it is slow (~5 s/post) and is why the sweep
afterwards is fast.

`--train`/`--gval`/`--dval` are all required by this mode. If you only have one evaluation file,
point all three at it (as above) — the table then covers exactly your corpus, which is what you
want for a self-contained reproduction. Be aware the shipped sidecar's `rms_ref` (0.0116447) was
measured on a different corpus; if your embedding RMS differs materially the pooled slots arrive
at the wrong scale. Check it:

```bash
./work/phase3_adaptive --mode precompute ... 2>&1 | grep "rms_ref"
```

A `rms_ref` within ~±20 % of 0.0116447 is fine; far outside that, report the shift instead of
silently re-normalising.

**Assertion:** `test -s work/emb_table.bin`.

### 8.2 Run the Phase 3 packer (default path)

Explicit (you know where the rules end and the post begins):

```bash
DECISION_LAB=. ./work/phase3_adaptive \
  --mode p3rep --gpu-index 0 \
  --ubatch 1024 --p2-clear 1 --rope-warp --passes 2 --batch 1 \
  --ctx 8192 \
  --model   "$MODEL" \
  --rules   data/rules_full.txt \
  --dir     work \
  --dval    data/posts_eval.jsonl \
  --variants data/variants_p3.txt \
  --json    out/phase3.json
```

Dual-Pass (no boundary handed in; the trailing 128 tokens are auto-extracted as the focus query):

```bash
DECISION_LAB=. ./work/phase3_adaptive \
  --mode p3dual --gpu-index 0 \
  --ubatch 1024 --p2-clear 1 --rope-warp --passes 2 --batch 1 \
  --p3-focus 128 \
  --model   "$MODEL" \
  --rules   data/rules_full.txt \
  --dir     work \
  --dval    data/posts_eval.jsonl \
  --p3-md   data/posts_multidomain.jsonl \
  --variants data/variants_p3.txt \
  --json    out/phase3_dual.json
```

`--p3-md` is optional: point it at a second, out-of-domain file to get the multidomain column.
`--mode p3sweep` runs every row of the variant file; `--mode p3rep` is the same evaluation with a
single-purpose stderr line, and is the mode to repeat 3–4 times.

Expected stderr shape (numbers from *your* data will differ):

```
[p3] teacher cache work/tcA.tsv: 100 entries
[p3] teacher: 0 computed, 100 cached, 0.0 s/doc
[p3] b32_mean_256_128    bs=32 mean   raw=256 over=128 slots=493.7(256/238) KL=0.4375 gold= 84.0% agree= 84.0% FN=13 FP=3 370 ms/post
```

`gold=` is only meaningful if your `expect` labels are filled in. `agree=` is agreement with the
uncompressed teacher on the same post and is the metric to trust when labels are absent.

### 8.3 What "end to end" means (acceptance)

All five must hold:

1. `out/phase3.json` parses as JSON and contains `teacher_gold_pct` and a non-empty `variants[]`.
2. The `b32_mean_256_128` row reports `slots` ≈ 494 (384 prefix + suffix) and `ms_per_post` in the
   hundreds (not thousands, not single digits).
3. Re-running the same command produces KL within ±0.06 and gold within ±8 points (if not, see §10).
4. `--ubatch 256` on the same data produces a **different** KL — that is the expected signature of
   §7.1, and confirms you are running the real fork, not a reimplementation.
5. No file outside `data/`, `work/`, `out/` was modified.

If you additionally want the Phase-1 numbers (24 posts, 10 variants), build and run
`src/exp4_query_guided.cpp` with `--mode qgeval`; its inputs are the same `rules`/`dval` and it
writes `exp4_query_guided.json` into `$DECISION_OUT`.

---

## 9. Using the weights without the harness

If you are reimplementing the compressor (Python/torch) rather than building C++, you need exactly
two things from `weights/`:

1. `best_sidecar_qg.bin` — 34,821 fp32 values after a 24-byte header. Tensor order and float
   offsets are in `WEIGHTS_MANIFEST.json`; at init the forward is
   `z_j = Σ_i softmax(α·s_i)·(g⊙x_i)`, RMS-restored, then `z ← z + U·tanh(Vz+b)`.
2. `best_chunker_fix384.bin` — 135,206 fp32 values after a 44-byte header; the document-agnostic
   fallback compressor (salience `w_sal`, per-chunk-position bias `pos_b`, 32-wide bottleneck MLP,
   learned global gain and bias).

Both expect layer-0 input embeddings (post-embedding, **before** layer 0) of width 2048, and both
were fitted to the corpus RMS 0.0116447. Reading the header is enough to reject a wrong file; the
magic values are `0x51475332` and `0x55434331` read as little-endian uint32.

---

## 10. Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| Link error: `llama_batch_ext_add_embd` unresolved | stock llama.cpp | get the fork (§4) |
| `FATAL: load emb table` | `work/emb_table.bin` missing | run §8.1 |
| `FATAL: rules file ... missing/empty` | rules < 200 bytes or wrong path | check `--rules` |
| `FATAL: Yes/No are not single tokens` | wrong tokenizer/vocab | wrong GGUF; must be the IQ3_XXS build of this model |
| KL ≈ 2.5–4.0 (not ≈0.3–0.6) | compression not applied / wrong mode | confirm `--mode p3rep` (or `p3dual`) and that the variant row has `total 384`; KL that high means the prefix is effectively raw |
| KL differs wildly between two runs | mixed-path nondeterminism (§7.5) | replicate ≥3 processes; do not chase <0.1 KL |
| gold barely above 50 % | labels absent or `expect` values not `violation` | fix `expect`; otherwise read `agree=` |
| Every post comes back Yes (guessed from the summary JSON) | FN-averse instruction written into the suffix | remove it; use `tau=0.35` instead (§7.6) |
| OOM on a 16 GB card | `--ctx`/`--ubatch` too large, or a second process on the card | one process per GPU; 14.7 of 16.2 GB is model weights |
| Throughput collapses when you add `--batch 4` | expected | batching does not help this quantisation (§7.4) |

---

## 11. Hard rules for the agent

1. **One GPU, one process.** The reference runs used a single 16 GB V100. Do not co-schedule with
   another job; check free memory first (`nvidia-smi --query-gpu=memory.free --format=csv`).
2. **Do not batch to "go faster".** It changes the answer.
3. **Do not redistribute the evaluation data.** It is not in this repo and must not be added to
   your fork. The same applies to teacher logits (`teacher_*.txt`) and `emb_table.bin`.
4. **Report the spread, not a single run.** Any number you publish needs ≥3 processes.
5. **State the status honestly.** If you build on this, describe it as a **v0.2** research result
   with a **9.2-point** accuracy gap to the uncompressed teacher, not as a working production
   compressor and not as an official implementation of the referenced paper.

---

## 12. Definition of done

```
[ ] git clone succeeded, HEAD recorded
[ ] both weight sha256 values match §2
[ ] 2 GGUF shards present, shard 00001 passed to --model
[ ] fork asserts printed (fork-ok, capture-ok)
[ ] harness binary built and linked (phase3_adaptive)
[ ] work/emb_table.bin non-empty
[ ] p3rep ran with --ubatch 1024 --p2-clear 1 --rope-warp --passes 2 --batch 1
[ ] out/phase3.json has teacher_gold_pct + variants[]
[ ] same command repeated in 3 processes, spread quoted
[ ] tau chosen on your own held-out split; FN/FP quoted for that tau
[ ] no data outside data/ work/ out/ touched
```

If every box is ticked, you have reproduced the deployment. Whether your accuracy numbers match
this README depends on your data and your GPU; the protocol is what transfers.
