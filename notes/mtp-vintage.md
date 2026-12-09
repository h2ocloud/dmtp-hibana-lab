# MTP head vintage of the Hibana Qwen4 checkpoint (P2 step 2.3, 2026-12-09, Asia/Taipei)

**Question.** Qwen replaced the `mtp.*` tensors of `Qwen/Qwen4-35B-A3B` on 2026-12-07 (`e45bb952`) and again on 12-08
(`c93e56b8`), keeping names, shapes and offsets. Piggy12's block drafter was trained against the *pre-update* head.
Which head does the checkpoint that Hibana serves carry?

**Method.** `tools/mtp_vintage.py`: HTTP Range requests for six small tensors of each official revision (30.1 MiB in total,
no large weight download), the same six cut out of the served checkpoint's `mtp.safetensors` (read-only), then relative L2
error `||x - y|| / ||y||` per tensor against each revision. Raw numbers: `raw/p2/mtp_vintage.json`.

| tensor | vs `849378c8` (pre, 12-04) | vs `e45bb952` (12-07) | vs `c93e56b8` (12-08) | identical bf16 values vs pre |
|---|---|---|---|---|
| `mtp.fc_hidden.weight` | 0.0120 | 0.2438 | 0.2438 | 21.3% |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | 0.0070 | 0.2683 | 0.2683 | 21.3% |
| `mtp.layers.0.self_attn.q_norm.weight` | 0.0000 | 0.0394 | 0.0394 | 100.0% |
| `mtp.pre_fc_norm_embedding.weight` | 0.0000 | 0.0099 | 0.0099 | 100.0% |
| `mtp.pre_fc_norm_hidden.weight` | 0.0000 | 0.0676 | 0.0676 | 100.0% |
| `mtp.hyper_connection_mixer.hc_norm.weight` | 0.0000 | 0.0066 | 0.0066 | 100.0% |

**Result.** The served head is the **pre-update (`849378c8`) head**:

- every norm tensor is bit-identical to it (relative error 0, all values equal) and 0.7-6.8% away from both newer revisions;
- the two large matrices differ from it by 0.7-1.2% (the checkpoint came through a Q8_0 round trip, so exact equality is
  not expected) and by 24-27% from both newer revisions;
- the two 12-07/12-08 revisions are identical to each other on all six tensors.

**Consequence.** Using the served checkpoint's own head (D1) pairs Piggy12's drafter with the head it was trained against;
the new 1207 head (D2, C2) is the mismatched pairing and is measured as such, not as a like-for-like substitute.
Limits: six of 31 tensors were compared (the large expert tensors were not), and "pre-update" rests on those six.
