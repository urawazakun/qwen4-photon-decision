# Idea 2 — GDN recurrent state: extraction and mid-layer injection feasibility

Scope: can llama.cpp (this fork) read the GDN recurrent state of early layers, and inject a
different state into a mid layer, without a rewrite? Evidence below is from the code in the
Qwen4 GSQ-RCO llama.cpp fork at the paths/line numbers cited.

## 1. What the Decision Model actually is

- 40-layer hybrid. `hparams.is_recr_impl[i] = (i < n_layer) && ((i+1) % full_attention_interval != 0)`
  with `full_attention_interval = 4` (`src/models/qwen4exp.cpp:157`, GGUF key
  `qwen4exp.full_attention_interval=4`).
  => **layers 3,7,11,...,39 are full attention (10), the other 30 are GDN linear attention.**
- GDN hyper-parameters from the GGUF: `ssm.state_size=128` (head dim), `ssm.group_count=16`
  (K heads), `ssm.time_step_rank=32` (V heads), `ssm.inner_size=4096`, `ssm.conv_kernel=4`.
- There is a PLE (per-layer n-gram embedding) path whose conv history lives in the same
  recurrent cache as its own row, so "the state" is not only the SSM matrix.

## 2. Where the state lives

`llama_memory_recurrent` keeps, **per layer**, one tensor per state kind
(`src/llama-memory-recurrent.cpp:100-155`):

| tensor | ggml name | meaning |
|---|---|---|
| `s_l[il]` | `cache_s_l%d` | GDN SSM matrix (the "state") |
| `r_l[il]` | `cache_r_l%d` | GDN conv history (d_conv-1 rows) |
| `p_l[il]` | `cache_ple_r_l%d` | PLE conv history (only PLE layers) |
| `spk/spv/spgb` | — | present only in `rs_replay` (rollback) mode |

Layout: one row per sequence cell, `n_rows = mem_size * (rs_replay ? 1 : 1 + n_rs_seq)`.
Size per row: `hparams.n_embd_s()` = `ssm_d_state * ssm_d_inner` = **128 * 4096 = 524,288**
elements (`src/llama-hparams.cpp:274`) = **2.0 MiB f32 per layer per sequence**.

Measured on the original measurement run (`exp1_warp_it0.log`): `CUDA0 RS buffer size = 504.75 MiB` at
`n_seq_max=8` => **~63 MiB of recurrent state per sequence**, of which the first 6 layers hold
~12.6 MiB (5 of those 6 are GDN: 0,1,2,4,5).

## 3. Read/write path inside one forward pass (the important part)

For GDN layer `il`:

1. `state = build_rs(inp, s_l[il], n_embd_s(), n_seqs)` — gathers/moves the sequence's row into
   place and returns a view (`src/models/qwen4exp.cpp:1167`, implementation
   `src/llama-graph.cpp` `llm_graph_context::build_rs`).
2. reshaped to `[head_v_dim, head_v_dim, num_v_heads, n_seqs]` = `[128,128,32,1]`.
3. `build_recurrent_attn(inp, s_l, q,k,v,gate,beta,state,il)` (`qwen4exp.cpp:1214`) →
   `build_delta_net(q,k,v,g,b,s)` returns `(output, new_state)` and
   `ggml_cpy(new_state → s_l row kv_head)` (`src/models/delta-net-base.cpp:313-317`).

Conclusion: the state is an **ordinary ggml tensor**, read at layer entry and written at layer
exit, per ubatch. The injection point is therefore unambiguous: the `state` argument of layer
`k`.

## 4. Extraction — feasible today, low risk

- **No per-layer accessor exists in the public header.** `include/llama.h` only offers
  `llama_state_seq_get_data_ext/set_data_ext` (+ `_size`, `_save_file`, `_load_file`) at
  lines 940-957, with `LLAMA_STATE_SEQ_FLAGS_*` for partial states.
- `llama_memory_recurrent::state_write_data` (`src/llama-memory-recurrent.cpp:981-1070`)
  serializes, **in layer order, for every recurrent layer**: `r_l` block, `p_l` block, `s_l`
  block, each preceded by its ggml type and row size. So a full `state_seq_get_data_ext` call
  returns a self-describing blob that can be sliced offline to any single layer — **doable with
  the shipped ABI, no rebuild**.
- Cleaner alternative: add `llama_state_seq_get_layer_ext(ctx, il, kind, buf)` in the style of
  the existing per-layer tap `llama_set_embeddings_layer_inp(ctx, lid, bool)` /
  `llama_get_embeddings_layer_inp` (`llama.h:1202-1209`, `llama-context.cpp:1440/1231`). That
  API proves the fork already supports per-layer instrumented reads. ~40 lines, no graph change:
  `s_l[il]` is a normal tensor in a backend buffer, fetch the `kv_head` row with
  `ggml_backend_tensor_get`.
- Caveat: `s_l` uses `type_s` (and `r_l` `type_r`), which need not be f32 — the writer already
  uses `ggml_row_size(s_l[il]->type, ...)`, so any reader must honour the tensor type.

## 5. Mid-layer injection — feasible, but it is a graph patch

- **It cannot be done between calls.** Layer `k`'s state is read *and* overwritten inside the
  same `llama_process` call, and there is no API to run "layers 0..k only". A cross-context
  transplant therefore cannot affect layer `k` of a receiver, because that receiver's own
  forward pass will overwrite the transplanted row before/while layer `k` uses it.
- The workable design mirrors the existing embedding-injection path (`llama_embd` +
  `llama_batch_ext_add_embd`): add a host-fed input tensor to `llm_graph_input_rs`, and in
  `build_layer_attn_linear` do
  `if (il == k && inject_enabled) state = inject_tensor->states;`
  The normal `cpy(new_state → s_l)` still runs, so the injected state becomes the running state —
  usually the semantics you want for "give layer k the teacher's memory".
- Cost estimate: ~120-200 lines across `llama-graph` (input struct + alloc), `qwen4exp.cpp`
  (branch), `llama-context` (setter + plumbing), `llama.h`. Plus a **separate** `llama.lib`
  build dir — do not overwrite `build-llama-sm70/` while another job is linked against it — and
  a parity harness (a null injection must be bit-identical to the current path).
- Constraints found in the code:
  - `GGML_ASSERT(cparams.n_rs_seq == 0)` in the non-replay GDN path
    (`delta-net-base.cpp:302`): injection must not enable rollback snapshots.
  - Graph shape must be fixed per context; adding an input changes split/reserve (fine, but
    re-reserve and re-check `n_outputs`).
  - The state is **per ubatch**: a 6.6k-token decision frame is ~18 ubatches at `n_ubatch=384`,
    so an injection tensor must be refreshed per ubatch; the 384-slot sidecar path is 1-2
    ubatches, which is much easier.
  - The fork already keeps recurrent-state *snapshots* for speculative rollback
    (`n_rs_seq`, `rs_replay`, deferred commit — `llama-memory-recurrent.h:75-95`), so some of the
    "state at a chosen point" plumbing exists and is worth reading before writing new code.

## 6. Verdict

- **Extraction: feasible now.** Either slice the public `state_seq_get_data_ext` blob (zero
  patch) or add a ~40-line per-layer getter. Recommended first step, because it is cheap and
  answers the important question: does early GDN state carry decision-relevant information that
  the 384-slot sidecar loses? A linear probe on `s_l` layers 0,1,2,4,5 vs. the sidecar codes on
  `unseen_decision_val` settles that.
- **Mid-layer injection: feasible in this fork, but a real patch**, not a config flag: graph
  input + model branch + context plumbing + a separate library build + numeric parity tests.
  Estimated 1-2 focused days. Justified only if the extraction probe shows the information is
  present and currently lost.
