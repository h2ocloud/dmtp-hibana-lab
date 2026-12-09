| tensor (layers.N = per layer) | Piggy12-DMTP | RadixArk-DFlash2 | status |
|---|---|---|---|
| `candidate_selector.hidden_projection.weight` | BF16 [256, 2048] | BF16 [256, 2048] | SAME |
| `candidate_selector.predecessor_codebook` | BF16 [248320, 256] | BF16 [248320, 256] | SAME |
| `candidate_selector.successor_codebook` | BF16 [248320, 256] | BF16 [248320, 256] | SAME |
| `fc.weight` | BF16 [2048, 10240] | BF16 [2048, 10240] | SAME |
| `hc_mixer.hc_norm.weight` | BF16 [8192] | — | only Piggy12-DMTP |
| `hc_mixer.input_mix_weight_down.weight` | BF16 [256, 8192] | — | only Piggy12-DMTP |
| `hc_mixer.input_mix_weight_up.weight` | BF16 [8192, 256] | — | only Piggy12-DMTP |
| `hidden_norm.weight` | BF16 [2048] | BF16 [2048] | SAME |
| `layers.N.attention_conv.base_kernel` | BF16 [2, 2, 2048] | BF16 [2, 2, 2048] | SAME |
| `layers.N.attention_conv.kernel_projection.weight` | BF16 [512, 2048] | BF16 [512, 2048] | SAME |
| `layers.N.attn_hc.block_inject_weight.weight` | BF16 [4, 8192] | — | only Piggy12-DMTP |
| `layers.N.attn_hc.hc_norm.weight` | BF16 [8192] | — | only Piggy12-DMTP |
| `layers.N.attn_hc.input_mix_weight_down.weight` | BF16 [256, 8192] | — | only Piggy12-DMTP |
| `layers.N.attn_hc.input_mix_weight_up.weight` | BF16 [8192, 256] | — | only Piggy12-DMTP |
| `layers.N.input_layernorm.weight` | — | BF16 [2048] | only RadixArk-DFlash2 |
| `layers.N.mlp.down_proj.weight` | BF16 [2048, 512] | BF16 [2048, 6144] | SHAPE DIFF |
| `layers.N.mlp.gate_proj.weight` | BF16 [512, 2048] | BF16 [6144, 2048] | SHAPE DIFF |
| `layers.N.mlp.up_proj.weight` | BF16 [512, 2048] | BF16 [6144, 2048] | SHAPE DIFF |
| `layers.N.mlp_conv.base_kernel` | BF16 [2, 2, 2048] | BF16 [2, 2, 2048] | SAME |
| `layers.N.mlp_conv.kernel_projection.weight` | BF16 [512, 2048] | BF16 [512, 2048] | SAME |
| `layers.N.mlp_hc.block_inject_weight.weight` | BF16 [4, 8192] | — | only Piggy12-DMTP |
| `layers.N.mlp_hc.hc_norm.weight` | BF16 [8192] | — | only Piggy12-DMTP |
| `layers.N.mlp_hc.input_mix_weight_down.weight` | BF16 [256, 8192] | — | only Piggy12-DMTP |
| `layers.N.mlp_hc.input_mix_weight_up.weight` | BF16 [8192, 256] | — | only Piggy12-DMTP |
| `layers.N.post_attention_layernorm.weight` | — | BF16 [2048] | only RadixArk-DFlash2 |
| `layers.N.self_attn.k_norm.weight` | BF16 [256] | BF16 [128] | SHAPE DIFF |
| `layers.N.self_attn.k_proj.weight` | BF16 [512, 2048] | BF16 [256, 2048] | SHAPE DIFF |
| `layers.N.self_attn.o_proj.weight` | BF16 [2048, 4096] | BF16 [2048, 2048] | SHAPE DIFF |
| `layers.N.self_attn.output_gate_proj.weight` | BF16 [4096, 2048] | — | only Piggy12-DMTP |
| `layers.N.self_attn.q_norm.weight` | BF16 [256] | BF16 [128] | SHAPE DIFF |
| `layers.N.self_attn.q_proj.weight` | BF16 [4096, 2048] | BF16 [2048, 2048] | SHAPE DIFF |
| `layers.N.self_attn.v_proj.weight` | BF16 [512, 2048] | BF16 [256, 2048] | SHAPE DIFF |
| `mtp_prefix_conditioner.down_proj.weight` | BF16 [256, 2048] | — | only Piggy12-DMTP |
| `mtp_prefix_conditioner.norm.weight` | BF16 [2048] | — | only Piggy12-DMTP |
| `mtp_prefix_conditioner.proj.weight` | BF16 [2048, 256] | — | only Piggy12-DMTP |
| `norm.weight` | — | BF16 [2048] | only RadixArk-DFlash2 |
