# `SLWM-v5+` Architectural Roadmap & Falsifiable Post-`V4` Research Hypotheses

**Document Status:** Exploratory Research Design Note (Strictly Gated on `SLWM-v4` Stage 3–5 Results)  
**Epistemic Guardrail:** All local diagnostic measurements cited in §2–§3 carry `epistemic_status = "exploratory_diagnostic_not_gate_evidence"` (`reports/v4/v4_local_diagnostics_receipt.json`) and establish zero-training architectural baselines only; they do **not** constitute gate evidence or trained model claims.  
**Operational Boundary (`AGENTS.md §2.5`, `§5`):** None of the `SLWM-v5+` architectural changes below may be introduced into `SLWM-v4` training or evaluation runs prior to completion and independent peer-review sign-off of `V4` discovery (`45M` core, `V4-S3`), confirmation (`150M` core, `V4-S4`), and scale-up (`700M+` core, `V4-S5`) gates.

---

## 1. Scientific Continuity from `SLWM-v3` and `SLWM-v4` Structural Constraints

`SLWM-v3` (`42.4M` to `1.072B` core parameters, `reports/v3/slwm_v3_final_findings_report.md`) and the `SLWM-v4` architecture freeze (`models/v4/{spec,blocks,heads,model}.py`) establish both the empirical strengths of bounded-memory ($\mathcal{O}(1)$) recurrent latent cores and four structural bottlenecks deliberately held fixed during `SLWM-v4`:

1. **Frozen Perceptual Edge Memory Dominance (`449.42–449.45 MiB` vs. `1.84 MiB` Core State):**
   - At the `SLWM-v4` `45M` discovery anchor (`A0_3to1_single_bank`: `45,308,620` core parameters, `84,538,188` trainable parameters), the core recurrent and sliding-window state occupies **`1.8362 MiB`** (`1,925,392 B` at batch size `1`), whereas the frozen perceptual codecs (`126,892,531` Wan 2.1 Causal VAE parameters + `79,308,609` Kyutai Mimi 16-RVQ parameters = `206,201,140` frozen parameters) require **`449.4244 MiB`** (`471,255,688 B` in `bfloat16`: `463,073,280 B` Wan 2.1 cache + `8,182,408 B` Mimi `KV=249` cache; `449.449 MiB` in the Gate 2 codec audit including the `25,344 B` SEANet conv ring).
   - Thus, **`99.59%`** of strict system streaming memory (`451.2606 MiB`) resides in the frozen perceptual edge codecs rather than the `SLWM-v4` world processor, and both upstream corpora have undisclosed public-eval overlap (`AGENTS.md §4.1`).
2. **Working-Memory Capacity Saturation Beyond Two Minutes (`> 120 s`):**
   - In `SLWM-v3`, `42.4M` recurrent models beat equal-byte `Sliding-Window GQA` by `+11.5 pp` (`95% CI [+4.1, +19.0]`) on `167.0 s` (`2,088`-tick) Real-Speech Overwrite (`L12_Weq64_additive` dev split), where `SW-GQA` collapsed to `0.00%` flip accuracy once overwrites exited its `756`-tick receptive field.
   - However, absolute `L12` overwrite accuracy remained low (`13.54%` routed, `16.15%` single-bank), and zero-shot `274.0 s` (`L16_Weq128_additive`) overwrite flip accuracy was `0.0%` across every scale (`137.8M`–`1.072B`), demonstrating that fixed-rank $\mathcal{O}(1)$ working memory cannot substitute indefinitely for persistent long-horizon episodic indexing (`AGENTS.md §5`).
3. **Uniform Fixed-Rate `160 ms` Compute Allocation (`6.25 Hz` World Processor + Flow-Video NFE):**
   - `SLWM-v4` executes every `160 ms` heartbeat (`15` Wan 2.1 video patches × `6` Flow-Matching NFEs + `2` Mimi `16-RVQ` Depth-Transformer audio ticks + `4` `25 Hz` motor ticks) identically regardless of visual stationarity or predictive uncertainty.
   - In `SLWM-v3`, deterministic Huber video regression collapsed under-determined `audio2video`/`text2video` (`12.1–12.7 dB` fog), while `PolicyCommitGate` calibration lagged (`ECE = 0.385–0.416` blind). `SLWM-v4` introduces rectified-flow video matching and `stop_gradient` policy calibration, leaving adaptive compute allocation as an untested `SLWM-v5+` axis.
4. **Compounding Open-Loop Horizon Drift in Embodied Control (`ALOHA-Sim`):**
   - `SLWM-v3` (`1.072B`, `0.001` robotics ticks/param) suffered free-running `1.80 s` `action2video` collapse (`10.44 dB`), while `SLWM-v4` Gate 1 (`evals/v4_gate1_closed_loop_oracle.py`) demonstrated a `+0.7187` 3-stage physical score gain from closed-loop feedback over open-loop nominal execution under `0.15 rad` matched arm-joint drift (`0.9583` vs. `0.2396` on `AlohaTransferCube-v0`).

---

## 2. Newly Observed `SLWM-v4` Zero-Training Local Diagnostic Baselines

All measurements below were collected locally on `Darwin arm64` CPU (`float32`, zero external accelerator training) from `scripts/explore/v4_local_diagnostics.py` (`reports/v4/v4_local_diagnostics_receipt.json`) using `tiny_unit` (`895,419` core params, `0.062 MiB` core state) and `discovery_45m` (`45.15M–45.37M` core params, `1.8362–1.8596 MiB` core state):

### 2.1 Probe 1 — Long-Horizon Associative & Overwrite Recall (`T ∈ {64, 256, 750}`, `10.24 s – 120.00 s`)

| Config (`tiny_unit`, `n = 12` trials) | Core Params / State (`MiB`) | `T = 64` (`10.24 s`) Ret. Cos ↑ / Ov. Acc ↑ | `T = 256` (`40.96 s`) Ret. Cos ↑ / Ov. Acc ↑ | `T = 750` (`120.00 s`) Ret. Cos ↑ / Ov. Acc ↑ | Preserved `key_B` Acc (`T=750`) | Mean `r_nowrite` (`T=750`) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_3to1_single_bank` | `895,419` / `0.0620` | `0.7938` / `0.5833` | `0.7855` / `0.5833` | `0.7825` / `0.5833` | `0.3333` | `0.0000` |
| `C4_rank128` | `893,871` / `0.1089` | `0.8027` / `0.5000` | `0.7976` / `0.5000` | **`0.7912`** / **`0.6667`** | `0.3333` | `0.0000` |
| `C5_routed_2bank` (`τ = 4, 128 s`) | `887,610` / `0.0635` | `0.7998` / `0.5000` | `0.6604` / `0.5833` | `0.4924` / `0.5000` | `0.3333` | `0.1354` |
| `C6_routed_4bank` (`τ = 1, 8, 64, 512 s`) | `888,888` / `0.0635` | `0.6827` / `0.4167` | `0.6291` / `0.5000` | `0.5664` / `0.5000` | `0.3333` | `0.1190` |
| `B1_sw_gqa` (`W = 63`) | `887,920` / `0.0618` | **`0.9081`** / `0.6667` | **`0.0000`** / `0.5000` | **`0.0000`** / `0.5000` | `0.3333` | `0.0000` |

**Diagnostic Takeaways:**
1. Equal-byte `B1_sw_gqa` (`W = 63` on `tiny_unit`) exhibits strong inside-window cosine retention (`0.9081` at `T = 64`), then collapses identically to `0.0000` at `T = 256` (`40.96 s`) and `T = 750` (`120.00 s`) with `overwrite_l2_sep = 0.0000`.
2. Gated DeltaNet cores preserve signal across `120.0 s` (`0.7825` for `A0`, `0.7912` for `C4_rank128`), while multi-timescale banks with fast-decay modes (`τ = 1–8 s` in `C5`/`C6`) attenuate overall retention (`0.4924` / `0.5664`) at initialization. Preserved-key linear readout stays at `0.3333` (untrained distractor interference ceiling), underscoring why long-horizon multi-item recall beyond `2 min` motivates external episodic retrieval if trained `V4-S3`/`V4-S4` models still saturate.

### 2.2 Probe 2 — Flow-Video vs. Latent-Dynamics Consistency (`static`, `linear_motion`, `occlusion`)

- Across `A0_3to1_single_bank` (`flow`), `H1_huber_video_abl` (`huber`), and `B1_sw_gqa` (`flow`) on `tiny_unit` (`6` heartbeats/phase, `2`-heartbeat warmup):
  - **Latent trajectory divergence (`Z_pred` vs. `Z_gt`):** `A0` cosine divergence rises monotonically from `0.6761` (`static`) → `0.8613` (`linear_motion`) → `0.9815` (`occlusion`), with L2 drift `10.74 → 14.84 → 15.82`; `B1_sw_gqa` reaches `0.6244 → 0.9551 → 0.9839`.
  - **Processor vs. head decomposition:** In `A0`, `processor_to_head_l2_ratio` is `0.313` (`static`), `0.434` (`linear_motion`), and `0.468` (`occlusion`), whereas in `H1_huber_video_abl` (zero-initialized deterministic head), `tf_video_patch_l2` is smaller (`10.19–12.25` vs. `33.78–34.31` noise-initialized Flow) so processor drift accounts for `0.655–1.175×` of head error. Separating transition drift (`Z_processed`) from generative head noise isolates where `SLWM-v5+` adaptive-rate skipping can save FLOPs without harming motion/occlusion tracking.

### 2.3 Probe 3 — Multi-Timescale Bank Specialization & Routing Entropy (`C5`, `C6`, `B0_v3_ref`)

- At initialization (`seq_len = 64`, `dt_s = 0.16 s`), router entropy sits near the uniform maximum across all streams:
  - `C5_routed_2bank`: `routing_entropy_norm = 0.9927–0.9990`, `bank_eta_cv = 0.033–0.098`, cross-modality routing cosine correlation `0.9979–0.9999`.
  - `C6_routed_4bank`: `routing_entropy_norm = 0.9972–0.9981`, `bank_eta_cv = 0.033–0.066`, cross-modality correlation `0.9935–0.9985`.
  - `B0_v3_ref`: `routing_entropy_norm = 0.9993–0.9998`, `bank_eta_cv = 0.006–0.027`.
- Even before training, physical `τ_b` banding produces clear spectral differentiation on `audio_only`: in `C6_routed_4bank`, the fast bank (`τ = 1.0 s`) carries **`18.54%`** high-frequency FFT energy vs. **`5.02%–6.48%`** in the slow banks (`τ = 64, 512 s`). Whether trained `V4-S3` checkpoints break symmetry into modality-specialized routing (`routing_entropy_norm < 0.90`, `eta_cos < 0.95`) or collapse to uniform routing is directly testable with this probe.

### 2.4 Probe 4 — Action-Conditioned World-Model MPC Horizon (`AlohaTransferCube-v0`, `N = 4` Seeds)

| Horizon `H` (HB / sec / 25 Hz ticks) | Oracle Clean 3-Stage ↑ | Oracle `0.15 rad` Drift 3-Stage ↑ (S2 Lift) | Oracle Box Drift (`m`) | `tiny_unit` Latent L2 Drift (`cos`) | `tiny_unit` Proprio L2 Err | `tiny_unit` MPC 3-Stage ↑ (`Jnt Viol.`) |
|---|---:|---:|---:|---:|---:|---:|
| `H = 1` (`0.16 s` / `4` ticks) | `1.0000` | `0.4167` (`0.25`) | `0.0113` | `4.7806` (`0.9106`) | `2.1052` | `0.0000` (`0.0%`) |
| `H = 2` (`0.32 s` / `8` ticks) | `1.0000` | `0.3333` (`0.00`) | `0.0243` | `4.8070` (`0.9096`) | `2.1722` | `0.0000` (`0.0%`) |
| `H = 4` (`0.64 s` / `16` ticks) | `1.0000` | `0.3333` (`0.00`) | `0.0331` | `4.7476` (`0.9118`) | `2.2576` | `0.0000` (`0.0%`) |
| `H = 8` (`1.28 s` / `32` ticks) | `1.0000` | `0.5000` (`0.50`) | `0.2361` | `4.4638` (`0.9221`) | `2.0156` | `0.1667` (`0.0%`) |
| `H = 16` (`2.56 s` / `64` ticks) | `1.0000` | `0.2500` (`0.00`) | `0.0000`\* | `3.6425` (`0.9481`) | `1.6093` | `0.3333` (`0.0%`) |

*\*At `H = 16` (`2.56 s` open-loop under `0.15 rad` drift), the real arm missed the cube on all 4 episodes (`S2 = 0.0`), leaving the cube undisturbed at its spawn pose in both real and twin (`0.0000 m` final box delta).*

### 2.5 Local `discovery_45m` Forward & Dual-Track Accounting Check

- On local CPU (`float32`), all four `discovery_45m` cores (`A0`, `C5`, `C6`, `B1`) execute flat $\mathcal{O}(1)$ `step_v4_core` updates in `7.49–7.64 ms`/packet with zero NaNs and `1.8362–1.8596 MiB` core state—confirming the `449.42 MiB` frozen codec buffer accounts for `99.59%` of strict system state (`451.26 MiB`).

---

## 3. Falsifiable `SLWM-v5+` Architectural Hypotheses (Strictly Gated on `V4` Results)

Each hypothesis below specifies its architectural mechanism, quantitative falsification criterion, Dual-Track accounting requirement (`AGENTS.md §4.1`), and explicit `V4` entry gate.

### Hypothesis `H-V5-1`: Strictly Causal $\mathcal{O}(1)$ Perceptual/Semantic Codecs Replacing `449.45 MiB` Bidirectional Buffers
- **Motivation (`AGENTS.md §4.1`):** Even though `SLWM-v4` core state is `1.84 MiB` at `45M` (`3.52 MiB` at `150M`), strict system streaming memory is `451.26 MiB` due to Wan 2.1 (`441.62 MiB bf16` 3D cache) and Mimi (`7.80 MiB bf16`, `KV = 249`). Moreover, upstream pretraining overlaps with public benchmarks are undisclosed.
- **Proposed Mechanism:** Train/evaluate purely causal $\mathcal{O}(1)$ streaming visual-patch and audio-RVQ tokenizers from open-provenance corpora (`strictly` zero future-frame or chunk-bidirectional lookahead, frame-by-frame causal 2D+1D Conv/SSM blocks rather than 4-frame `1+4k` group buffering).
- **Falsifiable Prediction:** Under a full `2 × 2` `Backbone × Codec` factorial (`AGENTS.md §4.1`), causal $\mathcal{O}(1)$ codecs reduce strict system streaming state by **`>= 5×–10×`** (`451.26 MiB → <= 45–90 MiB` at `45M–150M`) and cut local codec decode latency by `>= 3×` while preserving `>= 95%` of `V4` Gate 4 `DeSync`, `20 ms Onset F1`, `FVD`, and `ALOHA` Stage-2 lift.
- **Falsification & Entry Gate:** Gated on `V4-S3`/`V4-S4` establishing baseline codec-decoded `FVD`/`FAD`/`DeSync`. Falsified if causal codec reconstruction degrades downstream `ALOHA` Stage 2 or `DeSync` by `> 5%` relative at matched strict system compute.

### Hypothesis `H-V5-2`: External Episodic Latent Retrieval Beyond the 2-Minute Working-Memory Horizon
- **Motivation (`AGENTS.md §5`, Probe 1, `V3` RSO):** Working-memory matrix capacity (`M ∈ R^{d_v × d_k}`) decays or suffers distractor interference past `120 s` (`750` heartbeats; Probe 1 `C5`/`C6` decay `0.80 → 0.49`, untrained preserved accuracy `0.333`, `V3` `274 s` RSO `L16` zero-shot flip `0.0%`).
- **Proposed Mechanism:** Attach a strictly read-only/append-only external episodic key-value latent store (`Z_ep` indexed by compressed `k_t` keys with temporal timestamps, queried via top-$K$ sparse attention inside the GQA sink layers) **without** updating core model weights during inference (`AGENTS.md §5`). Store writes are gated by `PolicyCommitGate` / state novelty (`r_nowrite < threshold`).
- **Falsifiable Prediction:** At matched `SLWM-v4` core parameters (`<= 1.05×` FLOPs/tick), external episodic retrieval raises `> 120 s` (`T ∈ {750, 1500, 3000}`) overwrite and `> 30 s` object-permanence Re-ID accuracy by **`>= +15 pp`** over working-memory-only `SLWM-v4` with zero regression (`<= 1.0%`) on `WikiText-103` NLL or `ALOHA` Stage 2/3.
- **Falsification & Entry Gate:** Authorized **only if** trained `V4-S3`/`V4-S4` checkpoints exhibit measurable working-memory saturation on `> 30 s` Re-ID or `> 120 s` overwrite probes. If `V4` `150M` core memory already saturates Re-ID ceilings, episodic retrieval is unnecessary for `2-min` tasks and deferred to `>= 10-min` benchmarks.

### Hypothesis `H-V5-3`: Uncertainty-Triggered Adaptive Heartbeat Compute (`UncertaintyHead` + Surprise Gating)
- **Motivation (`AGENTS.md §3`, Probes 2–3):** In `Probe 2`, static phases maintain stable `Z_processed` (`z_traj_l2 = 10.74` vs. `15.82` under occlusion), yet `SLWM-v4` executes identical full-depth `16`-layer updates and `6`-NFE Flow-Video synthesis every `160 ms`.
- **Proposed Mechanism:** Condition per-heartbeat processor depth and Flow-Video NFE (`nfe ∈ {0_skip, 2, 6}`) on causal `UncertaintyHead` + input-EMA novelty (`e_t`), retaining lightweight `25 Hz` motor proprioception updates while skipping heavy visual diffusion/core layers during low-surprise static intervals (`dt_s` accumulated accurately in `exp(-g · Δt / τ_b)`).
- **Falsifiable Prediction:** Adaptive heartbeat gating reduces mean per-second inference FLOPs by **`>= 35%`** on mixed `EPIC-KITCHENS-100` / `ALOHA` streams while maintaining `<= 1.0%` regression on `FVD`, `DeSync`, `ALOHA` Stage 2, and `PolicyCommitGate` `ECE < 0.05`.
- **Falsification & Entry Gate:** Gated on `V4-S3` `H3_self_forcing` and `V4-S4` `PolicyCommitGate` `ECE < 0.05` passing Gate 4; falsified if adaptive skipping degrades `20 ms Onset F1` or `ALOHA` contact reactivity (`Stage 1/2`).

### Hypothesis `H-V5-4`: Multi-Step Action-Chunked Flow Heads for Embodied Whole-Body Control
- **Motivation (Probe 4, `V4` Gate 1):** `Probe 4` demonstrates that open-loop execution beyond `H >= 4–8` heartbeats (`0.64–1.28 s`) under `0.15 rad` dynamics mismatch degrades 3-stage physical score (`0.4167 → 0.2500` at `H = 16`), and single-step deterministic motor regression (`apply_motor_head`) cannot represent multimodal bimanual/whole-body trajectory distributions across `ALOHA`, `DROID`, and `Unitree G1/H1`.
- **Proposed Mechanism:** Replace the single-tick deterministic motor Huber head with a conditional Rectified Flow Matching action-chunk head (`K_chunk = 16` `25 Hz` ticks = `0.64 s` = `4` heartbeats, matching the `H = 4` stability knee in Probe 4) conditioned causally on `Z_processed` and executed via receding-horizon replanning every `1–2` heartbeats (`0.16–0.32 s`).
- **Falsifiable Prediction:** Action-chunked flow heads outperform single-step deterministic `head_motor` on `AlohaInsertion-v0` Stage 2/3 (`>= +10 pp` under `0.15 rad` matched drift) and `Unitree G1/H1` trajectory smoothness without increasing `> 30 s` Re-ID or `PolicyCommitGate` calibration error.
- **Falsification & Entry Gate:** Gated on `V4-S3`/`V4-S4` `ALOHA-Sim` (`Stage 2 >= 50%`, `Kendall's τ >= 0.70`) and `DROID` (`AUROC >= 0.75`) baselines; falsified if single-step `head_motor` at `25 Hz` already matches or exceeds chunked flow under matched `V4` parameter budgets.

---

## 4. Promotion Discipline & Non-Regression Matrix

Any `SLWM-v5+` prototype advancing beyond local diagnostics must satisfy every `V4` Gate 4 non-regression floor simultaneously (`AGENTS.md §8`, `§12`, `§13.1`):
1. **Strict Dual-Track Reporting:** Core params/state and Strict System params/state (`MiB`, latency `ms`, FLOPs, upstream provenance) reported side-by-side.
2. **Simultaneous Non-Regression:** Zero regression `> 1.0%` relative (or `> 0.015` absolute on `[0, 1]` rates / `ECE`) across `WikiText-103` NLL, `ALOHA` Stage 2/3, `DeSync` / `20 ms Onset F1`, and `PolicyCommitGate` `ECE < 0.05` & clean accuracy `>= 85%`.
3. **Causal & Provenance Integrity:** Condition-shuffling and valid in-distribution action-intervention verification (`0.0%` joint-limit violations), frozen-weight sealed-test showcase galleries (`P05/P25/P50/P75/P95`), and hierarchical seed + cluster uncertainty intervals (`n_clusters >= 10` where claimed).
