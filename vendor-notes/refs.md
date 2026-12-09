# DMTP → Hibana: external references (research snapshot 2026-12-09)

Read-only research. No weights downloaded (only safetensors headers via HTTP Range, a 146 KB PNG chart,
and model cards/configs). Raw dumps are in `research/raw/`; sparse source checkout in `vendor/sglang-dmtp/`.

Contents
1. Piggy12/Qwen4-35B-A3B-dmtp (card, files, config, tensors) + RadixArk DFlash2 + diff
2. Sylvan820/sglang-dmtp (+ upstream sglang PR #50270): algorithm, h_mtp, MTP KV, taps, windows, verify, names
3. llama.cpp `draft-dmtp` driver (source found: patch series, not a fork branch)
4. saddestmartiian/Qwen4-35B-A3B-Abliterated-v2-dmtp
5. SpecForge PR #1067 and the D-MTP blog
6. Licenses
7. Hibana upstream status + implications for the Hibana port
8. Corrections to the planning background

---

## 1. Piggy12/Qwen4-35B-A3B-dmtp

- URL: https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp
- Latest commit: `dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe` — 2026-12-04T13:21:32Z
  ("Add public benchmark acceptance table and main-branch launcher"). Weights uploaded in
  `d52475eaf42417e0c2879e88209fef60924c198e` (2026-12-04T04:04:54Z). Full history: `research/raw/piggy12_commits.json`.
- License: `apache-2.0` (card metadata + "License" section). **No LICENSE file in the repo.**
- Card tags: `base_model: Qwen/Qwen4-35B-A3B`, `inference: false`, arXiv 2611.37561.

### Files (`/api/models/...?blobs=true`, `/tree/main`)

| file | size (bytes) | note |
|---|---:|---|
| `.gitattributes` | 1,575 | |
| `README.md` | 5,866 | `research/raw/piggy12_README.md` |
| `accepted-length.png` | 145,993 | LFS sha256 `56e24bb2…` |
| `architecture.png` | 85,089 | |
| `config.json` | 5,154 | `research/raw/piggy12_config.json` |
| `model.safetensors` | 717,727,840 | LFS sha256 `63b3df9128975077d50b8242fa595bb0608e8fea17b44f04013b424acfbe4c6a`; 358,857,216 BF16 params; header 13,400 bytes, no `__metadata__` |

### Card summary

- "Draft weights only": target, native MTP, tokenizer, **shared token embeddings and LM head** come from the target.
- Method on card: native MTP proposes T1; draft input `[A, T1, MASK…]`; `E(T1) <- E(T1) + W_up W_down RMSNorm(h_MTP)`,
  **rank-256 linear factorization, explicitly "without SiLU"**; A, MASK and target-context path unchanged.
- Training: "trained on continual pre-training (CPT) data, primarily agent, vision-language, long-context";
  can be further SFT'd (OPC/coding). **The card does not say it was initialized from RadixArk's DFlash2** — and the
  tensor shapes make that impossible (see diff below). `dflash_config.converter = "convert_dflash_mcore_to_hf_v2.py"`,
  `weight_layout: "legacy"`, `mcore_residual_prefix: "dflash.t1_residual."` → trained in Megatron-core and converted;
  the blog says DMTP is usually continued from an existing (their own) DFlash checkpoint with a zero-init residual.
- Architecture (card): 5 draft layers, hidden 2048, FFN 512, 16 q heads / 2 KV heads, head_dim 256, 4 sliding + 1 full
  attention layer, DFlash2 convs, rank-256 top-16 selector, "hyper-connections and MRoPE … must be preserved".
- Evaluation: "per-verify accepted length, **including the target correction/bonus token**"; main eval with
  **128K input limit / 64K output limit**. Temperature, verification protocol and hardware are **not stated**.
  - Task macro average **3.5528** (chart: Code 3.3362, Math 3.6357, MT-Bench 2.8351, General 2.7101, Reasoning 3.5343,
    Agent 4.1456, Long-horizon 3.7816, SWE 4.6537, Search 3.3430).
  - Long-context (chart): 0–32K 4.0740, 32–64K 4.0300, 64–128K 4.1656, 128–256K 4.2128.
  - Public: GSM8K 4.6154, HumanEval 3.8242, MATH500 4.3418, MBPP-sanitized 3.8757, AIME-2024 3.6266, Alpaca 2.6194.
- Serving: `scripts/dmtp/serve_qwen4_35b.sh` from sglang-dmtp `main`, TP4, max 32 running requests; card states
  "end-to-end GPU validation of the newly ported public runtime remains in progress".

### config.json (verbatim copy at `research/raw/piggy12_config.json`; key fields)

| field | value |
|---|---|
| `architectures` / `model_type` | `["DFlash2DraftModel"]` / `qwen3` |
| `hidden_size`, `intermediate_size`, `num_hidden_layers` | 2048, **512**, 5 |
| heads / kv heads / `head_dim` | 16 / 2 / **256** |
| `rms_norm_eps` | 1e-6 |
| `vocab_size` | 248320 |
| rope | `rope_theta 1e7`, `partial_rotary_factor 0.25` (rotary dim 64), MRoPE `mrope_section [11,11,10]`, `mrope_interleaved true`, neox style |
| `layer_types` | `[sliding ×4, full_attention]`; `sliding_window: 2049` (HF, inclusive) ; `dflash_config.swa_window_size: 2048`; `full_attention_layer_ids: [4]` |
| `is_causal` | **false** (bidirectional block) |
| `block_size` / `gamma` | 8 / 8 |
| `dflash_config.mask_token_id` | **248280**, `mask_mode: "consecutive"` |
| `target_layer_ids` | **[0, 10, 20, 30, 39]**, `num_target_layers 40`, `feature_type fuse_hidden` |
| `feature_source` / `target_hidden_source` | **`post_next_hc_mix`** |
| `fc_in_features` | 10240 (5 × 2048) |
| target flags | `target_uses_hyper_connection true`, `target_hc_count 4`, `target_uses_ple true`, `target_is_vl true` |
| `has_draft_embedding` | **false** (uses target embedding) |
| `qk_layernorm` / `use_attn_output_gate` | true / **true** (sigmoid gate) |
| `zero_centered_gamma` | `{block_norms: true, hidden_norm: true, pre_fc_norm: true, hc_norm: true}` → Gemma-style `(1+w)` for q/k norms, `hidden_norm`, HC norms |
| HC | `use_hc true`, `hc_count 4`, `hc_lowrank 256`, `hc_method gated_residual_simple`, `hc_per_branch_norm true`, `use_final_hc_mixer true`, **`has_final_layernorm false`** |
| `clip_mlp_output` | 1000.0 (clamp MLP sublayer output) |
| conv | `conv_type dflash2`, `conv_kernel_size 2`, `conv_group_size 16`, `conv_base_kernel_identity_folded true` |
| selector | `selector_rank 256`, `selector_top_k 16` |
| DMTP layout | `mtp true`, `mtp_prefix true`, `mtp_t1_residual true`, `mtp_t1_fusion false`, `mtp_drop_anchor false`, `known_prefix_tokens 2`, `mtp_t1_input_slot 1`, `scored_query_slots [1..6]`, `mtp_proposal_token_count 1`, `dflash_proposal_token_count 6`, `total_proposal_token_count 8` |
| residual | `mtp_t1_residual_type "frozen_t1_lowrank_rmsnorm"`, `mtp_t1_residual_rank 256`, `mtp_t1_residual_eps 1e-6`, **`mtp_t1_residual_norm_zero_centered_gamma false`** (standard `w·x̂` RMSNorm), `hf_residual_prefix "mtp_prefix_conditioner."` |
| `required_features` | `["mrope", "activation_clipping"]` |

### Tensor list (`research/raw/piggy12_header.json`) — 121 tensors, all BF16

Global (11 tensors):

| tensor | shape |
|---|---|
| `candidate_selector.hidden_projection.weight` | [256, 2048] |
| `candidate_selector.predecessor_codebook` | [248320, 256] |
| `candidate_selector.successor_codebook` | [248320, 256] |
| `fc.weight` | [2048, 10240] |
| `hidden_norm.weight` | [2048] (Gemma `1+w`) |
| `hc_mixer.hc_norm.weight` | [8192] |
| `hc_mixer.input_mix_weight_down.weight` | [256, 8192] |
| `hc_mixer.input_mix_weight_up.weight` | [8192, 256] |
| **`mtp_prefix_conditioner.norm.weight`** | **[2048]** |
| **`mtp_prefix_conditioner.down_proj.weight`** | **[256, 2048]** |
| **`mtp_prefix_conditioner.proj.weight`** | **[2048, 256]** |

Per layer `layers.{0..4}.` (22 tensors each, identical shapes for all 5 layers):

| tensor | shape |
|---|---|
| `attention_conv.base_kernel` / `mlp_conv.base_kernel` | [2, 2, 2048] |
| `attention_conv.kernel_projection.weight` / `mlp_conv.kernel_projection.weight` | [512, 2048] |
| `attn_hc.block_inject_weight.weight` / `mlp_hc.block_inject_weight.weight` | [4, 8192] |
| `attn_hc.hc_norm.weight` / `mlp_hc.hc_norm.weight` | [8192] |
| `attn_hc.input_mix_weight_down.weight` / `mlp_hc.…down` | [256, 8192] |
| `attn_hc.input_mix_weight_up.weight` / `mlp_hc.…up` | [8192, 256] |
| `self_attn.q_proj.weight` | [4096, 2048] |
| `self_attn.k_proj.weight` / `v_proj.weight` | [512, 2048] |
| `self_attn.o_proj.weight` | [2048, 4096] |
| `self_attn.output_gate_proj.weight` | [4096, 2048] |
| `self_attn.q_norm.weight` / `k_norm.weight` | [256] |
| `mlp.gate_proj.weight` / `up_proj.weight` | [512, 2048] |
| `mlp.down_proj.weight` | [2048, 512] |

Param budget: per layer 40,993,280 (×5 = 204,966,400); selector 127,664,128 (35% of the file); fc 20,971,520;
hc_mixer 4,202,496; conditioner 1,050,624; hidden_norm 2,048 → total 358,857,216.

Identification:
- **Residual adapter = Eq.10 form, linear (no SiLU), with a learned standard RMSNorm gamma**:
  `Δ = proj · down_proj · RMSNorm_w(h_mtp)`; names `mtp_prefix_conditioner.{norm,down_proj,proj}.weight`.
  Not the Eq.11 `W_cat[RMSNorm_e(e); RMSNorm_h(h)]` form (that is the Qwen3.8-Flash-Next-120B "t1_fusion" export,
  class `T1Conditioner` with `norm1/norm2/linear_fc`).
- No embedding, no lm_head, no learned mask embedding (`has_draft_embedding false`; masks are target-embedding rows
  `248281..248286`, see §2).
- Draft layers 5; block 8 (`[A, T1, MASK×6]`), verify width 8 (A + 7 proposals).
- DFlash2 "block-local mixing" = `layers.N.{attention,mlp}_conv.*` (grouped dynamic 2-tap conv over the block);
  "path selector" = `candidate_selector.*` (rank-256 lattice, top-16). Both present, same shapes as RadixArk.
- Target features read: layers [0, 10, 20, 30, 39] with `post_next_hc_mix` semantics (§2d).

### RadixArk/Qwen4-35B-A3B-Dflash2

- URL: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 . Pinned revision
  **`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` exists** (2026-12-03T23:08:15Z). Later commits only add metadata:
  `e2d573467f835d61d460885e34eb2b0fdd52f187` "Add Apache-2.0 license" (2026-12-07T14:21Z) and
  `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` (main, 2026-12-07T14:26Z, `base_model_relation: adapter`).
  `config.json` blob `b2daeb1f…` and `model.safetensors` sha256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`
  are identical at the pin and at main.
- Files: `.gitattributes` 1,519; `LICENSE` 11,539 (main only; Apache-2.0, "Copyright 2026 RadixArk"); `README.md` 3,950;
  `config.json` 2,072; `model.safetensors` 790,326,352 (395,158,784 BF16 params, 81 tensors, `__metadata__ {format: pt}`).
- Config (`research/raw/radixark_dflash2_config.json`): FFN 6144, head_dim 128, `is_causal: true`, 5 × `sliding_attention`
  with `sliding_window 2048`, `partial_rotary_factor 1.0`, plain RoPE θ=1e7, `use_gemma_norm false`,
  `target_layer_ids [19,23,27,31,35]`, `mask_token_id 248077` ("<|MASK|>", single id), `selector_rank 256`, `top_k 16`,
  `specforge_artifact.sglang_commit c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`.
- Card: target `RadixArk/Qwen4-35B-A3B-NVFP4` rev `7d83fac3`; AL (incl. bonus) pooled 4.354 @T=1.0 / 4.664 greedy
  (GSM8K 5.535/5.800, MATH-500 5.017/5.385, AIME26 3.982/4.329, HumanEval 4.519/4.933, MBPP 4.521/4.817,
  MT-Bench 2.785/3.008), TP1 GB300, block verification, 40,960 ctx, concurrency 64, SpecForge `9d585d67`;
  needs `radixark/sglang-day0-qwen4@e5465283` taps.

### Diff Piggy12-DMTP vs RadixArk-DFlash2 (`research/raw/diff_piggy12_vs_radixark.md`)

| tensor (`layers.N` = all 5 layers) | Piggy12 | RadixArk | status |
|---|---|---|---|
| `candidate_selector.hidden_projection.weight` | [256,2048] | [256,2048] | SAME |
| `candidate_selector.{predecessor,successor}_codebook` | [248320,256] | [248320,256] | SAME |
| `fc.weight` | [2048,10240] | [2048,10240] | SAME shape (different taps/semantics) |
| `hidden_norm.weight` | [2048] | [2048] | SAME shape (**Gemma 1+w in DMTP, plain w in RadixArk**) |
| `layers.N.{attention,mlp}_conv.base_kernel` | [2,2,2048] | [2,2,2048] | SAME |
| `layers.N.{attention,mlp}_conv.kernel_projection.weight` | [512,2048] | [512,2048] | SAME |
| `layers.N.self_attn.q_proj.weight` | [4096,2048] | [2048,2048] | SHAPE DIFF (head_dim 256 vs 128) |
| `layers.N.self_attn.{k,v}_proj.weight` | [512,2048] | [256,2048] | SHAPE DIFF |
| `layers.N.self_attn.o_proj.weight` | [2048,4096] | [2048,2048] | SHAPE DIFF |
| `layers.N.self_attn.{q,k}_norm.weight` | [256] | [128] | SHAPE DIFF (+ Gemma vs plain) |
| `layers.N.mlp.{gate,up}_proj.weight` | [512,2048] | [6144,2048] | SHAPE DIFF |
| `layers.N.mlp.down_proj.weight` | [2048,512] | [2048,6144] | SHAPE DIFF |
| `layers.N.self_attn.output_gate_proj.weight` | [4096,2048] | — | only DMTP |
| `layers.N.{attn,mlp}_hc.{block_inject_weight,hc_norm,input_mix_weight_down,input_mix_weight_up}` | [4,8192]/[8192]/[256,8192]/[8192,256] | — | only DMTP |
| `hc_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}` | [8192]/[256,8192]/[8192,256] | — | only DMTP |
| `mtp_prefix_conditioner.{norm,down_proj,proj}.weight` | [2048]/[256,2048]/[2048,256] | — | only DMTP |
| `layers.N.input_layernorm.weight`, `layers.N.post_attention_layernorm.weight`, `norm.weight` | — | [2048] | only RadixArk |

**Verdict:** only the selector (3), `fc`, `hidden_norm` and the 4 conv tensors/layer share name+shape; every
transformer-core tensor differs in shape or semantics, and DMTP adds 4-stream hyper-connections, an attention output
gate, a final HC mixer instead of a final norm, Gemma norms, partial MRoPE, non-causal block attention, mixed
SWA/full layers, MLP clipping, consecutive mask ids, a different tap set and the residual adapter. Hibana's current
`hibana/model/parallel_draft.py` (hard-codes `input_layernorm`/`post_attention_layernorm`/`norm.weight`, plain RMSNorm,
causal-style single-stream residual) **cannot load Piggy12 with a small extension**; it needs a new HC draft class that
reuses Hibana's selector, conv, `fc`/context-KV and target-embedding/LM-head plumbing plus Hibana's existing
`HyperConnection` (`hibana/model/flashnext/hyper.py`).

---

## 2. Sylvan820/sglang-dmtp (+ upstream sgl-project/sglang PR #50270)

- Repo: https://github.com/Sylvan820/sglang-dmtp (fork of sgl-project/sglang), license **Apache-2.0** (SGLang's
  LICENSE), **no NOTICE file** at the root. README: "Runtime code retains SGLang's Apache-2.0 license".
- `main` HEAD: **`b67bb9cbfb63d02d78be69e51f117c8c04390779`** — 2026-12-08T09:53:11Z
  ("docs(dmtp): document FP8 fixes and opt-in parity validation"). Qwen4 support landed in `22dd0b18…` (#1, 2026-12-04)
  and `56a6c269…` (#2 chunked prefill/radix/KV-only, 2026-12-07).
- Other branches: `feat/dmtp-upstream-20261113` @ `1e6df3d47d43193f02a9a5c63e390a3da913fbfb` (= PR #50270 head).
- Upstream PR: https://github.com/sgl-project/sglang/pull/50270 "[Feat] spec: support DMTP speculative decoding" —
  **open, not merged**, not draft; +5249/−64, 37 files; base upstream `75ca91a03cdc79f1928c36cc2c6afb49a68704c7`.
  Contains only the **common dense path** (FA3, `SGLANG_DMTP_T1_RESIDUAL=1`); "No … experimental QSA adapter" →
  **the Qwen4 HC/QSA path exists only on the fork's `main`**. GPU validation listed as pending.
- Local sparse checkout: `vendor/sglang-dmtp/` (paths below are relative to `vendor/sglang-dmtp/python/sglang/srt/`).

Two runtimes exist in the fork; Qwen4 uses the second:
- Dense FA3 path (Qwen3.6/3.8-27B): `speculative/dmtp_worker.py` (`DMTPWorkerV2`), `speculative/mtp_first_controller.py`
  (`MTPFirstController`), `speculative/native_sglang_mtp.py`, `speculative/native_mtp_bridge.py`,
  `models/dflash_mtp_prefix.py`, `speculative/mtp_prefix_contract.py`, `speculative/mtp_anchor_fa3.py`, `speculative/mtp_prefix_mask.py`.
- **HC/QSA path (Qwen4-35B-A3B, Qwen3.8-Flash-Next)**: `speculative/dmtp_qsa_worker.py` (`QSAMTPWorker`,
  `QSAController`), `speculative/dmtp_qsa_native.py` (`NativeQSAMTP`), `speculative/dmtp_qsa_contract.py`
  (`FrozenT1LowRankResidualConditioner`, `validate_draft_contract`, `committed_inputs`, `shifted_prompt`),
  `speculative/dmtp_graph_tails.py`, `speculative/dmtp_selector_graph.py`, `speculative/dmtp_qsa_pack.py`,
  `speculative/dmtp_qsa_state.py`, `speculative/dmtp_qsa_graph.py`, `speculative/dmtp_qsa_prefix_cache.py`,
  model code `models/dflash.py` (`DFlash2DraftModel`, `DFlashQwenHCDecoderLayer`, `DFlashQwenHCAttention`,
  `CandidateSelector`), `models/qwen4_exp.py` (target taps), `models/qwen4_exp_mtp.py` (`Qwen4ExpForCausalLMMTP`),
  `layers/hyperconnection.py` (`GatedResidual`). Launcher: `scripts/dmtp/serve_qwen4_35b.sh`.

### (a) Per-round algorithm (Qwen4, steady state, `SGLANG_DMTP_QSA_TWO_DRAFT_GRAPHS=1` as the launcher sets)

State entering round r for a request with L committed target tokens: anchor `A` = previous bonus at position L
(not yet in target KV); MTP private KV holds rows for positions `0..L-1`; MTP row `L-1` has already consumed A and its
pre-LM-head hidden `h_mtp` was turned into a prefetched `(T1, sparse q, conditioned block embeddings)`.

1. Build block ids `[A, M, M+1, …, M+6]` with `M = mask_token_id` (`dflash_worker_v2.py:2826-2856`, consecutive offsets
   `block_ids[:,1:] += arange(7)`); positions `L..L+7`.
2. `QSAController.t1()` (`dmtp_qsa_worker.py:316-478`): load prefetched T1 → `block_ids[:,1] = T1` (so the masks
   actually used are `M+1..M+6` = 248281..248286); `prepared_embeds` = `E(block_ids)` from the **target embedding**
   with slot 1 += `Δ(h_mtp)` (`dmtp_graph_tails.py:132-154`, `dmtp_head_conditioner_graph.py:26-36`).
   T1 itself = `native_proposal(..., t1=True)` (`dmtp_selector_graph.py:15-49`): top-16 of `lm_head(h_mtp)`, no selector
   edge and no DFlash unary transform; greedy → argmax (q = point mass), sampling → softmax(top-16/T).
3. DFlash2 draft forward (`dflash_worker_v2.py:2860-3035`, `models/dflash.py:1409-1478`) in TARGET_VERIFY mode:
   streams = `repeat(embeds, 4)`; 5 × `DFlashQwenHCDecoderLayer` (`models/dflash.py:1112-1185`):
   `mixed,res = attn_hc.mix(streams)` → conv.prepare → attention (q/k Gemma norm, partial MRoPE, o_proj(attn · σ(output_gate_proj(x))))
   → conv.finish → `attn_hc.combine`; same for MLP (SwiGLU 512, clamp ±1000) with `mlp_hc`; final `hc_mixer.mix` → [8, 2048].
   Context K/V = per-layer `k/v_proj(hidden_norm(fc(concat 5 taps)))` (+k_norm, RoPE) for positions < L only.
4. `QSAController.proposal()` (`dmtp_qsa_worker.py:484-522`): rows **1..6** → top-16 via the target `lm_head` →
   `CandidateSelector.build_lattice` with predecessor of row 1 = **T1** (`dmtp_graph_tails.py:137-139`) → path walk
   (argmax for greedy) → T2..T7. Draft = `[T1, T2..T7]`; for sampling, sparse q = `cat(t1_q, tail_q)`.
5. Target verifies `[A, T1..T7]` (8 rows) and returns logits, the 5 DFlash taps and the full HC bundle
   (`last_dmtp_hc`, [rows, 8192], `models/qwen4_exp.py:2292-2294`, `2421-2424`).
6. Accept (`dflash_worker_v2.py:2427-2530`): greedy → `target_predict = argmax` per row, `accept_len` = longest prefix
   with `cand[i+1] == argmax[i]`, `bonus = argmax[accept_len]`; sampled → `_selector_sampling_accept` with sparse q
   (block verification when `--speculative-use-block-verification`, which the Qwen4 launcher sets).
7. Commit (`dflash_worker_v2.py:3346-3420`, `dmtp_qsa_worker.py:573-685`): target/mamba state; draft KV gets the
   projected features of the `accept_len+1` committed positions; **MTP advances over `count = accept_len+1` rows at
   positions `L..L+accept_len`** with inputs `(hc_target[L+j], token = [T1..T_accept, bonus][j])`
   (`committed_inputs`, `dmtp_qsa_contract.py:205-218`; packed/padded by `dmtp_qsa_pack.py`), runs one native MTP
   DRAFT_EXTEND (graph), takes `h_mtp` of the last row and immediately runs the T1 tail → prefetch for round r+1.
   Commit runs on a side stream (`commit_async`, `dmtp_qsa_worker.py:524-571`); next anchor = bonus at `L+accept_len+1`.

Prefill (`dmtp_qsa_worker.py:223-297`): target prefill emits the HC bundle per prompt row; MTP prefill over the prompt
with **shifted tokens** (row i consumes token i+1; last row consumes the target-sampled first token; non-final chunks
use the next real prompt token), positions unshifted; last row's `h_mtp` seeds round 1. Non-final chunks use a
KV-only MTP forward (`dmtp_qsa_kv_only.py`).

### (b) h_mtp definition

- `NativeQSAMTP._capture_head_input` (`dmtp_qsa_native.py:99,175-176`) is a forward-pre-hook on the MTP model's
  `logits_processor`; it stores `inputs[1]` = the **hidden passed to the shared lm_head**; the last committed row is
  selected at `dmtp_qsa_native.py:618-619`.
- In `Qwen4ExpForCausalLMMTP.forward` (`models/qwen4_exp_mtp.py:198-240`) that tensor is the output of
  `Qwen4ExpModel(is_nextn=True)`, which ends with `_MixStreams(self.hyper_connection_mixer)` — "the gated mix down to
  one stream … **with no final norm after it**" (`models/qwen4_exp.py:1531-1542`, `2277-2282`). The mix applies the
  per-branch Gemma RMSNorm (`hc_norm`, `1+w`) to each of the 4 streams, sigmoid-gates them and averages
  (`layers/hyperconnection.py:31-84, 208-224`).
- So **h_mtp = `mtp.hyper_connection_mixer` output (2048-wide), i.e. the normalized pre-logit hidden of the MTP layer
  whose argmax is T1** — the Qwen4 analogue of "post-final-norm". It is not the HC bundle, not pre-norm.
  The llama.cpp port agrees (`t_dmtp_hidden = head_mix.cur`, T1 = argmax of `output(head_mix.cur)`).
  SpecForge PR #1067 calls it "shifted post-norm native MTP predictor states".
- MTP inputs (`qwen4_exp_mtp.py:107-117`): `fc_embedding(GemmaRMSNorm(E(tok)))` broadcast-added to
  `fc_hidden(view(GemmaRMSNorm_8192(hc_target), 4, 2048))` — i.e. the MTP reads the target's **4-stream HC bundle
  (8192) of the last target layer (pre-final-mixer)**, not the 2048 final hidden.

### (c) MTP KV cache management

- **Qwen4/QSA path: committed-only, request-private**. `dmtp_qsa_native.py:1` "Committed-only native QSA MTP. No
  speculative scratch or partial KV moves." With radix cache or `SGLANG_DMTP_QSA_PRIVATE_MAPPING=1` it allocates a
  private `ReqToTokenPool` with a contiguous per-request stride (`dmtp_qsa_native.py:178-240`) and its own
  full/compressed/indexer/ring tensors (QSA ratio-4 sparse attention + indexer inside the MTP layer); otherwise it
  allocates its own pool keyed by the target's `req_to_token`. MTP row p (keyed by **target position p**) =
  f(hc_target[p], E(x_{p+1})), so the row that consumed the bonus sits at its own position and no relocation is needed.
  GPU commit packs ragged rows and zero-pads to `bs × 8` with dummy location 0 (`dmtp_qsa_pack.py:168-215`).
  Prefix-cache hits rebuild the MTP private KV from a target HC sidecar (`dmtp_qsa_prefix_cache.py`, `TargetHCCache`,
  ~2 GiB/GPU at 131K tokens).
- **Dense path (Qwen3.6-27B; what the blog figure shows)**: token-aligned KV (MTP row stored in the target slot of the
  token it consumed), one **pending** slot per request (`pending_base + req`) for the row that consumed the not-yet-verified
  anchor, copied bitwise into the committed slot next round (`native_sglang_mtp.py:55-80, 300-357`,
  `native_mtp_bridge.py:25-40`), and **7 scratch** slots per request for padded rows of the fixed 8-row graph
  (`native_mtp_bridge.py:41-80`: `native = SCRATCH + req*7 + j - 1` for `j ≥ count`). This is the
  "history / pending / scratch 8-slot" design; it is not used for Qwen4.

### (d) Target features for DFlash

- `Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(ids, target_hidden_source)` (`models/qwen4_exp.py:2386-2393`).
- `post_next_hc_mix` capture (`models/qwen4_exp.py:2225-2258`, sink in `_attn_mix` at `1739-1752`, final at `2295-2300`):
  feature for tap L = **the `attn_hyper_connection.mix` output of layer L+1** (the normalized, gated 2048-wide input
  to layer L+1's attention); for the last tap 39 = **the final `hyper_connection_mixer` output** (= the hidden fed to
  lm_head). Order of concat = [0,10,20,30,39].
- PLE subtlety: in `_attn_mix` the PLE embedding is added to the streams **before** the mix; `_has_ple(i) = (i+1) in
  ple_layer_ids` with `ple_layer_ids=[2]` → layer 1 carries PLE, so **tap 0's feature includes the PLE contribution**.
- Without `post_next_hc_mix` (e.g. RadixArk config), SGLang captures the mean of the 4 output streams of layer L
  (`models/qwen4_exp.py:2255-2263`). Hibana's Qwen4 target already uses the "attn_input" convention for RadixArk
  (`hibana/model/qwen4/config.py:36-39`, `DRAFT_FEATURES = "attn_input"`), which matches `post_next_hc_mix` for taps < 39.

### (e) DFlash attention window

- **Qwen4 checkpoint: NOT 4096 anchor-relative.** Layers 0–3 sliding with HF `sliding_window 2049` → SGLang
  `window_left = 2049-1 = 2048` (`speculative/dflash_utils.py:423-441`), applied by FlashInfer per query
  (`layers/attention/flashinfer_backend.py:1618-1628`, non-causal paged prefill with `window_left`), i.e.
  **query-relative** inclusive window of 2049; **layer 4 full attention** over the whole committed context; block is
  bidirectional (`is_causal false`, ENCODER_ONLY). `QSAController.mask()` returns None ("The native DFlash2 backend
  consumes this checkpoint's SWA contract", `dmtp_qsa_worker.py:480-482`); `requires_anchor_window()` explicitly
  bypasses this checkpoint (`speculative/dflash2_anchor_window.py:13-14`; test `test/manual/dmtp/test_qwen4_native_export.py:84-90`
  "trained_mixed_window_dmtp_bypasses_ordinary_adapter"). llama.cpp port also checks `n_swa == 2049`, standard SWA,
  layers 0–3 SWA, layer 4 non-SWA ("inclusive SWA").
- The **4096 anchor-relative** window (all 8 queries see keys `[L-4096, L)` ∪ block) belongs to the dense path:
  `mtp_prefix_mask.py:8-34`, `mtp_first_controller.py:28-43, 287-309`, `mtp_anchor_fa3.py`; 2048 for its linear-residual variants
  (`mtp_prefix_contract.py:11-12`). Context KV boundary for both: strictly before the anchor.

### (f) Verification and bonus

- Qwen4 launcher: `--speculative-algorithm DFLASH --speculative-num-draft-tokens 8 --speculative-dflash-block-size 8
  --speculative-use-block-verification` (`scripts/dmtp/serve_qwen4_35b.sh`). Greedy = exact argmax prefix match
  (`compute_dflash_correct_drafts_and_bonus`); bonus = target argmax at row `accept_len` (max 7 drafts + 1 bonus = 8 tokens/round).
  Sampling = lossless rejection/block verification using the draft's sparse q (T1: top-16 softmax at the request
  temperature, point mass if greedy; tail: selector walk q).
- Dense worker forbids target-only: `SGLANG_MTP_PREFIX_TARGET_ONLY != 0` → "T1 residual requires native sampled-q
  verification" (`dmtp_worker.py:44-45`). The blog says the 35B (Qwen3.6) main experiments and serving tests used
  **target-only** verification; regenerated-OPB/3.8-Next used exact rejection sampling.
- Exactness tooling: optional strict parity (`SGLANG_DMTP_QSA_PARITY_CHECK=1`, `rtol=0, atol=0` graph vs eager,
  `dmtp_qsa_native.py:516-594`); MTP HC mixing forced to non-atomic ordered accumulation for reproducibility
  (`dmtp_qsa_native.py:161-173`); MTP forward runs under `enable_deterministic_inference` (`dmtp_qsa_native.py:126-140`).
  The doc notes "Small BF16/MoE routing differences can change long generations."

### (g) Class names and weight-loading mapping

- Qwen4 checkpoint → `DFlash2DraftModel` (`models/dflash.py:1888-1972`); when `is_dmtp_draft_config(config)`
  it builds `self.dmtp_contract = validate_draft_contract(config)` and
  `self.mtp_prefix_conditioner = build_t1_conditioner(config)` → **`FrozenT1LowRankResidualConditioner`**
  (`speculative/dmtp_qsa_contract.py:146-188`):
  ```python
  self.norm = nn.RMSNorm(hidden, eps)          # mtp_prefix_conditioner.norm.weight      [2048]
  self.down_proj = nn.Linear(hidden, 256)      # mtp_prefix_conditioner.down_proj.weight [256, 2048]
  self.proj = nn.Linear(256, hidden)           # mtp_prefix_conditioner.proj.weight      [2048, 256]
  delta = proj(down_proj(norm(hidden.detach())));  blocks[:, 1] += delta
  ```
  Loading: identity names. `DFlash2DraftModel.load_weights` strips `model.`, runs `checked_weights`
  (`speculative/dflash2_contract.py:25-59`: every HF key must match a parameter, no missing/duplicate; selector,
  conditioner and `_conv.` tensors shape/finite-checked), then the base loader fuses `q/k/v_proj → qkv_proj` and
  `gate/up_proj → gate_up_proj` (`models/dflash.py:1481-1597`). mcore prefix `dflash.t1_residual.` → HF `mtp_prefix_conditioner.`.
- Other conditioner variants (not Qwen4): `MTPPrefixConditioner` (`down`/`up`, optional SiLU — released 27B checkpoints),
  `MTPLinearResidual` (`proj` only), `T1Conditioner` (`norm1`,`norm2`,`linear_fc` concat form — 120B) in
  `speculative/mtp_prefix_contract.py:97-145` and `dmtp_qsa_contract.py:123-143`.
- Legacy arch aliases: `DFlashMTPPrefixDraftModel`, `DFlash2T1ResidualDraftModel`, `DFlash2T1LowRankResidualDraftModel`,
  `Qwen4DMTPT1DraftModel` (`models/dflash_mtp_prefix.py`, `models/qwen4_dmtp_draft.py`).

---

## 3. llama.cpp `draft-dmtp`

- HF card https://huggingface.co/xsxun/Qwen4-35B-A3B-DMTP-gguf — commit `932fdc403d748d2f11330ab30de999cce023bde8`
  (2026-12-06T18:24Z), license apache-2.0, files `Qwen4-35B-A3B-dmtp-F16.gguf` 729,026,688 B,
  `Qwen4-35B-A3B-dmtp-Q8_0.gguf` 392,765,568 B, `config.json` 5,154 (same as Piggy12). Card: requires a build with the
  `draft-dmtp` driver "not in upstream llama.cpp yet"; target GGUF must keep `blk.40.nextn.*`; **validated on GB10**
  with an IQ3_S target: greedy math mean accepted length **5.05** (per-position 0.949/0.846/0.718/0.538/0.410/0.308/0.282)
  vs 4.38 plain DFlash2 sidecar and 2.94 native-MTP-only; F16 = Q8_0. **No source link on the card.** Raw: `research/raw/xsxun_gguf_README.md`.
- Searched: GitHub user `xsxun` (9 public repos, none llama.cpp), repo search "dmtp llama.cpp" / "draft-dmtp",
  code search `"draft-dmtp"`, `DRAFT_DMTP`, `dmtp speculative.cpp`, `"spec-type" dmtp`.
- **Found an implementation, as a patch series (not a fork branch):** https://github.com/IdioticRemi/qwen-rdna3-exp
  (master @ `9a9edd532e938f49d5a153293319fa6f30476a7a`, 2026-12-07T22:45Z), patch
  `patches/0021-dflash-qwen4exp-D-MTP-draft-model-post_next_hc_mix-t.patch` (commit `6bb24737…`, 2026-12-06 23:22 +0100,
  author GitHub `zeFoks` — 0 public repos), plus `0023-dmtp-wire-lossless-session-hot-vocab-shortlist-16384.patch`.
  Base: `ggml-org/llama.cpp` `0570c97` (fork name "rdna3-qwen4-opt"; reproduce by applying patches). Converter script
  referenced: `scripts/convert_qwen4_dmtp_gguf.py`. Target hardware: RX 7900 XTX (Vulkan). **Repo has no LICENSE**
  (GitHub `license: null`) → treat as all-rights-reserved for code reuse; read for design only.
  The patch predates/postdates xsxun's upload by hours (xsxun 18:24Z vs patch 22:22Z on 12-06), so it is unclear whether
  xsxun's GB10 build is this code; the GGUF metadata names it uses (`dflash.dmtp.*`) match the patch.
- Design (patch 0021, 22 files, +741/−106):
  - `common/speculative.cpp`: `common_speculative_impl_draft_dmtp : common_speculative_impl_draft_dflash2`; type string
    `draft-dmtp`; auto-detected from GGUF key `dflash.dmtp.t1_residual_rank > 0`; requires a **fused MTP target**
    (`llama_mtp_fused`, MTP `blk.40` appended to the target graph — patch 0019), `block_size == 8`, non-causal, draft ubatch ≥ 16.
  - `process()`: after every target decode, reads taps via `llama_get_embeddings_layer_inp(ctx_tgt, L)` and the fused
    MTP output `llama_get_dmtp_hidden_ith(ctx_tgt, i, &anchor, &t1)` (h_mtp, the anchor it consumed, T1 = argmax);
    prefill rows are injected into the draft KV in ubatch chunks; up to 8 trailing rows are staged as "pending".
  - `draft()`: one draft decode = `[pending committed context rows (feature-only)] + [A, T1, mask+1..mask+6]`
    (`token = i==1 ? t1 : mask_token_id + i - 1`), with `t1_state = h_mtp` attached only to slot 1; graph computes
    `Δ = proj(down(RMSNorm_w(h_mtp)))` in-graph; after decode the block's K/V are removed
    (`llama_memory_seq_rm(…, pos0, -1)`: "Noise-block K/V must always be discarded"); result = `[T1] + selector walk`
    over rows 1..6; under sampling T1's q is a point mass.
  - `accept(n)`: keep `n+1` staged rows (accepted prefix + the bonus row's predecessor) to inject next round; `flush()`
    handles replays. DFlash2 `walk_selector` refactored to be shared.
  - `src/models/qwen4exp.cpp`: when `cparams.dmtp`, tap L = layer L+1's `attn_mix.cur`, last tap = `head_mix.cur`;
    MTP tail exports `t_dmtp_hidden = head_mix.cur`.
  - `src/models/dflash2.cpp`: HC draft graph (per-branch RMSNorm + low-rank SiLU gate + mean of gated streams),
    q/k norm + M-RoPE sections [11,11,10], clamp MLP output, `build_dflash2_selector` starting from T1, checks
    `n_swa == 2049`, layers 0–3 SWA, layer 4 full, `mask_token_id + 6 < n_vocab`, `n_rot == 64`, θ = 1e7.
  - README claims byte-exact greedy and up to 372.9–395.5 tok/s on code edits (7900 XTX).
- Other DMTP-aware engines found by code search (not reviewed in depth): `satellitedown/qwengine` PR #10
  (open, Apache-2.0 repo; `src/kernels/dflash/dmtp.cu` 1034 lines, `src/model/dmtp_weights.cpp`),
  `jesdga95/basalt` (MIT; `src/models/qwen4exp/serve/qfn_*`), `hxyulin/siphon-engine` (Apache-2.0;
  `crates/siphon-cuda/src/qwen4/dflash2.rs`), `Ariakage/aminfer` (Apache-2.0).

---

## 4. saddestmartiian/Qwen4-35B-A3B-Abliterated-v2-dmtp

- URL: https://huggingface.co/saddestmartiian/Qwen4-35B-A3B-Abliterated-v2-dmtp — latest commit
  `f43e4ad95b618b96ad521691174a220a6aa7699a` (2026-12-08T20:40:09Z); created 2026-12-08. License apache-2.0 (card;
  no LICENSE file). `base_model: [Qwen/Qwen4-35B-A3B, Piggy12/Qwen4-35B-A3B-dmtp]`, tag `qwengine`.
- Files: `.gitattributes` 1,519; `README.md` 3,229; `config.json` 5,154 (**byte-identical to Piggy12**, same blob
  `9291edb6…`); `model.safetensors` 717,727,840 (sha256 `967114ec0869…`, differs from Piggy12's `63b3df91…`);
  `Qwen4-35B-A3B-mtp-t1-ft1.safetensors` 106,640,208.
- `model.safetensors` header: **same 121 tensor names/shapes/dtypes as Piggy12** (diff empty) → same architecture and
  format, fine-tuned values (`research/raw/saddest_header.json`).
- `Qwen4-35B-A3B-mtp-t1-ft1.safetensors`: 29 BF16 tensors / 53,318,400 params = the target's **29 non-expert `mtp.*`
  tensors** (same names/shapes as Qwen's; missing only `mtp.layers.0.mlp.experts.{down_proj,gate_up_proj}`), a fine-tuned
  native-MTP overlay loaded via `QWENGINE_MTP_OVERRIDE` (qwengine PR #14) (`research/raw/saddest_mtp_t1_ft1_overlay_header.json`).
- Card: drafter fine-tuned from Piggy12 by **self-distillation on `Qwen4-35B-A3B-NVFP4-Abliterated-v2` target
  distributions (up to 100K context)**, for `satellitedown/qwengine` (`--spec dflash`). Results on **RTX 5090 (sm_120a)**:
  MTP overlay held-out alpha[0] 0.8260→0.8307; 258K k8v8 live serve: 2.96 tok/round (acc 0.555), 5.36 ms/round,
  prefill 28,266 tok/s; 1M k4v4 with `QWENGINE_DMTP_FP8=1`: decode 627/513/335 tok/s at 258K/520K/1M, 30.8 GiB.
  "acceptance rates on stock Qwen4-35B-A3B have not been benchmarked".
- Target identity: `Qwen4-35B-A3B-NVFP4-Abliterated-v2` = https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated
  at **v2 commit `8e30b0d5e81c` (2026-12-05, "oblique + nullspace-healed abliteration")**; main is now v3
  (`e0eb70d36f66`, 2026-12-08). Built on `Integral-Inference/Qwen4-35B-A3B-NVFP4` (ModelOpt NVFP4 experts, **FP8 MTP
  layer**, FP8 PLE); edits = rank-1 oblique updates to Gated-DeltaNet `linear_attn.out_proj` of a few layers.
- **Different from our base** `OpenUncensored/Qwen4-35B-A3B-Uncensored` (rev `0b86787a3396095bc19ab2746ac58040ee53cc01`,
  2026-12-04): BF16, directional ablation (W' = W − 1.5·B·Bᵀ·W) on all residual writers of layers 8–33 (attention
  out_proj/o_proj, shared and all 256 routed expert down_proj); MTP head, embeddings, lm_head, PLE byte-identical to Qwen's
  files at that date. Different quantization, different edited tensors, different MTP precision → acceptance of the
  saddest weights on our target is unknown; Piggy12 (trained on stock BF16 Qwen4) is the safer default, saddest is an A/B candidate.

---

## 5. SpecForge PR #1067 and the blog

- https://github.com/sgl-project/SpecForge/pull/1067 "Add plugin-based DMTP capture and training for Qwen3.6" —
  **open**, not merged; head `bba2fd4d683066db6ef2b1b247c6055b14a8807d`, updated 2026-12-02; +6047/−1184, 107 files.
  Uses SGLang `--enable-return-mtp-hidden-states` (sglang PRs #54419/#54420) to capture "shifted post-norm native MTP
  predictor states"; `DMTPDraftModel` supports `residual_lowrank` (zero-init `up`), `residual_fusion`, `replace`;
  Qwen3.6-27B preset only; SGLang export converter is out of scope. No Qwen4 training recipe published.
- Blog https://sylvan820.github.io/D-MTP/ (bilingual; also `v1.5.html`, `DMTP.en.md`): notes relevant to the port —
  - Dual anchor + zero-init residual chosen (Nov 9 update) because it continues training from existing DFlash weights better.
  - Timing rule: use the MTP hidden **that predicts T1** (MTP consumed A and h_{a-1}), never a hidden obtained after consuming T1.
  - "Existing released 27B checkpoints use SiLU between the two projections; the 120B checkpoint … concatenates";
    "Existing checkpoints must be loaded with their corresponding adapter configurations". → read `config.json`.
  - "The runtime keeps MTP and DFlash state separate, commits only accepted history, and rolls back rejected candidates."
  - Systems section (dense FA3 path): DFlash reads the last **4096 positions relative to the anchor** ("not replacing the
    anchor-relative window with a query-relative one"); MTP has its own KV with a **pending** slot because MTP has
    already consumed the anchor while the target has not; **8 advancement slots per request, extra rows to scratch**.
  - Verification protocol: 35B (Qwen3.6) main experiments / serving tests = target-only; other runs exact rejection sampling.
  - Qwen4-specific text on the blog: only the Dec-4 news item (model released, trained on CPT data); no Qwen4 pitfalls.
- sglang-dmtp `docs/dmtp/chunked_radix.md` (Qwen4, 4× L20X TP4 BF16): 34,331-token input, 1,024-token output:
  acceptance length incl. bonus 4.214 (full prefill), 3.890 (chunked cold), 4.124 (radix hit); decode 441–481 tok/s.
  KV-only MTP prefill matched full eager state byte-for-byte in 748 comparisons.

---

## 6. Licenses

| item | license | evidence |
|---|---|---|
| Hibana (`sharar-project/hibana` main) | Apache-2.0, "Copyright 2026 The Hibana Authors" | `LICENSE` at main; `THIRD_PARTY_NOTICES.md` lists per-origin snapshots (SGLang already listed several times; a new row is required for any sglang-dmtp-derived file) |
| Sylvan820/sglang-dmtp | Apache-2.0 (inherited SGLang LICENSE) | GitHub API `license: Apache-2.0`; **no NOTICE file**; README "Runtime code retains SGLang's Apache-2.0 license" |
| sgl-project/sglang PR #50270 | Apache-2.0 (upstream) | open PR |
| llama.cpp `draft-dmtp` (IdioticRemi/qwen-rdna3-exp patches) | **none declared** (repo `license: null`); patches modify MIT llama.cpp | do not copy code |
| xsxun GGUF | apache-2.0 (card) | |
| Piggy12/Qwen4-35B-A3B-dmtp | Apache-2.0 (card metadata only, no LICENSE file) | |
| saddestmartiian …-v2-dmtp | apache-2.0 (card) | |
| RadixArk/Qwen4-35B-A3B-Dflash2 | Apache-2.0; LICENSE file added 2026-12-07 (`e2d5734`), "Copyright 2026 RadixArk"; at pin `cb9d9b2` the card had no license field | |
| Qwen/Qwen4-35B-A3B | Apache-2.0, LICENSE "Copyright 2026 Alibaba Cloud" | |
| OpenUncensored/Qwen4-35B-A3B-Uncensored | Apache-2.0 (LICENSE file, same as Qwen) | |
| satellitedown/qwengine | Apache-2.0 | |

---

## 7. Hibana upstream status and port implications

- `sharar-project/hibana` main HEAD = **`896971499b339710b4eaee8a6ff623495b24d322`** (2026-12-06T12:35:08Z,
  "feat(qwen4): image input under HIBANA_VISION=1 (#36)") — **has not moved past 8969714**; `pushed_at` is the same.
- Open PRs: #39 perf(qwen4) single-Spark fast path (`88815b30…`, 2026-12-07; NVFP4 trunk, CUDA MoE, hyper-mix,
  3-bit experts, `HIBANA_DRAFT_VOCAB` shortlist for MTP and DFlash2), #37 video input, #31 MTP QSA-guided drafts,
  #30 CUDA hyperconnection mixing, #29, #28, #27, #25. Open issues: #38, #33 (YaRN 1M), #32 (TP4). **No PR or issue
  mentions DMTP/D-MTP** (GitHub issue search).
- Port notes derived from the above:
  1. New draft class needed (see §1 verdict). Reusable in Hibana: selector (`ParallelDraft.selector`, but the first
     predecessor must be **T1** and only rows 1..6 are scored), conv (`_prepare_conv/_finish_conv`, same tensors),
     `fc` + context-KV path (but `hidden_norm` is Gemma `1+w`), `HyperConnection` from `hibana/model/flashnext/hyper.py`
     for `attn_hc`/`mlp_hc`/`hc_mixer`, target embedding/LM head.
  2. Taps: Hibana's `attn_input` convention matches `post_next_hc_mix` for taps 0/10/20/30; **tap 39 must be the final
     `hyper_connection_mixer` output** (no layer 40); tap 0 must include layer 1's PLE contribution (check Hibana's tap
     point relative to `_add_ple_embedding`). `parallel_draft.py`'s "last tap one past the target's layers = final norm"
     rule does not fire (39 = n_layers − 1).
  3. MTP: h_mtp = MTP `hyper_connection_mixer` output (Hibana `MTP.head_input(d)` in `hibana/model/flashnext/mtp.py:118-120`);
     MTP input hidden = target HC bundle (8192) of the last layer. MTP must be advanced over exactly `accept_len+1`
     committed rows per round (positions L..L+k, tokens `[T1..Tk, bonus]`), only on committed data.
  4. Draft attention: non-causal block; layers 0–3 query-relative SWA with 2049-inclusive window (window_left 2048);
     layer 4 full context; context strictly before A; partial RoPE (64 of 256 dims, neox, θ=1e7; with text positions the
     interleaved MRoPE equals 1D RoPE); q/k norm Gemma; sigmoid output gate on the conv-prepared attention input; MLP clamp ±1000.
  5. Masks: `mask_token_id 248280` with consecutive ids; slots 2..7 = 248281..248286 (slot 1 replaced by T1).
     RadixArk uses a single id 248077. Neither id is an added token in the Qwen4 tokenizer (reserved rows).
  6. Residual numerics: `nn.RMSNorm` (standard gamma, eps 1e-6) on BF16 h_mtp, two BF16 GEMMs, add into BF16 E(T1).
  7. **Qwen4 MTP weights changed on 2026-12-07** (Qwen commits `e45bb9529f2e…` / `c93e56b88723…`, shards 31–33,
     card: "MTP module has been updated to improve generation speed; main weights unchanged"). Tensor names/shapes/offsets
     are identical across revisions (`research/raw/qwen4_mtp_tensor_headers.json`), so a header check cannot tell
     them apart. Piggy12 (12-04) was trained against the **pre-update MTP**; OpenUncensored (12-04) states its MTP head is
     byte-identical to Qwen's files at that time (inferred: pre-update). Shard-level sha256 cannot settle this: shards
     31–33 mix `mtp.*` with 1,207 non-MTP tensors (embeddings, lm_head, layer weights OpenUncensored edited), and OU's
     shards 31–33 differ from both Qwen revisions. Confirm which MTP our checkpoint carries by hashing the `mtp.*` byte
     ranges (offsets in `research/raw/qwen4_mtp_tensor_headers.json`) on the machine that already holds the weights,
     before attributing acceptance differences to the port. (DFlash worker embedding scale for the Qwen4 target is 1.0:
     `qwen4_exp.py` defines no `get_dflash_noise_embedding_scale`, `dflash_worker_v2.py:581-585`.) Hibana's local
     config pins the target `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3` (`hibana/model/qwen4/config.py:4-5`); its MTP vintage was not checked.

---

## 8. Corrections to the planning background

1. Block layout: the drafter input is **8 slots `[A, T1, MASK×6]`**, DFlash proposes **T2..T7 (6 tokens)**, verify width
   8 = A + 7 proposals. Not `[E(A), E(T1)+Δ, E(MASK)×(K−1)]` with K−1 = 7 masks. MASK slots use **distinct consecutive
   ids** (`mask_mode: consecutive`).
2. Residual: Eq.10-shaped but **linear (no SiLU)** with a **learned standard RMSNorm gamma** (`mtp_prefix_conditioner.norm`);
   zero-init `proj` (W_up), rank 256. Eq.11 form is the 120B checkpoint only.
3. Piggy12 is **not** derived from RadixArk DFlash2 (incompatible shapes; mcore-trained HC architecture; different
   taps [0,10,20,30,39] vs [19,23,27,31,35]; mask id 248280 vs 248077).
4. Window: Qwen4 DMTP uses **SWA 2048 (HF 2049 inclusive, query-relative) on layers 0–3 + full attention on layer 4**;
   the 4096 anchor-relative window is the dense Qwen3.6-27B path.
5. MTP KV: the history/pending/scratch-8 design is the **dense path**; the Qwen4 QSA path is committed-only with a
   private per-request mapping, keyed by target position (no pending relocation), padded GPU commits.
6. Verification in the Qwen4 launcher is **block verification with sparse sampled q** (greedy → argmax prefix + bonus),
   not target-only; the dense worker rejects target-only.
7. The fork's Qwen4 path is **not in upstream PR #50270** (common dense path only, PR still open).
8. The target's native MTP was updated by Qwen on 2026-12-07 after Piggy12 was trained.
