"""SLWM-v4 Milestone M3: Zero-CU Local CPU/MPS Exploratory Diagnostics.

Runs 100% locally on CPU / Apple Silicon MPS (`zero` Colab compute units) across `tiny_unit`
(plus fast `discovery_45m` Dual-Track forward/streaming verification checks) and persists
`reports/v4/v4_local_diagnostics_receipt.json` explicitly marked:
    "epistemic_status": "exploratory_diagnostic_not_gate_evidence"

Implements four pre-registered diagnostic probes:
  1. Probe 1 — Long-Horizon Associative & Overwrite Recall vs Working-Memory Capacity:
     Sweeps `SLWMv4Spec` state width/bank configs (`A0_3to1_single_bank`, `C5_routed_2bank`,
     `C6_routed_4bank`, `C4_rank128`, `B1_sw_gqa`) across `T in {64, 256, 750}` (`160 ms` HB -> `120 s`).
  2. Probe 2 — Flow-Video vs Latent-Dynamics Consistency:
     Measures L2/cosine divergence between multi-step predicted latent world trajectories
     (`Z_processed` transitions) and ground-truth encoded video latents across `static`,
     `linear_motion`, and `occlusion` phases, separating processor transition drift from
     video-head error (`A0` Flow-Matching vs `H1_huber_video_abl` Huber vs `B1_sw_gqa`).
  3. Probe 3 — Multi-Timescale Bank Specialization & Routing Entropy:
     Measures per-bank state norm trajectories, temporal FFT frequency-band energy (fast vs
     slow decay spectrum), and Shannon routing weight entropy (`C5`, `C6`, `B0`) across
     `text_only`, `audio_only`, `visual_only`, and `joint_multimodal` streams.
  4. Probe 4 — Action-Conditioned World-Model MPC Horizon Diagnostic (`ALOHA-Sim`):
     Integrates `evals/v4_gate1_closed_loop_oracle.py` (`AlohaTransferCube-v0`) to sweep
     imagination horizon `H in {1, 2, 4, 8, 16}` heartbeats (`0.16s - 2.56s`) on `N = 4`
     unseen seeds comparing oracle-transition rollout vs `tiny_unit` latent transition drift
     vs closed-loop 3-stage anti-knockoff physical score.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from data.v4_heartbeat_contract import (
    ACTION_SLICES,
    MOD_AUDIO,
    MOD_MOTOR,
    MOD_TEXT,
    MOD_VIDEO,
    PROPRIO_SLICES,
    SLWMv4HeartbeatSpec,
    UNIFIED_ACTION_DIM,
    UNIFIED_PROPRIO_DIM,
)
from evals.v4_gate1_closed_loop_oracle import (
    GRIP_OPEN,
    L_DOFS,
    R_DOFS,
    TRANSFER_MEET_TARGET,
    _apply_arm_drift_clipped,
    _get_transfer_contact_flags,
    _make_aloha_physics_and_task,
    _pinch_midpoint,
    _reset_aloha,
    _step_aloha_25hz,
    _transfer_controller_step,
)
from models.v4.blocks import (
    _compute_bounded_tau,
    _eval_surprise_router_logits,
    apply_ffn,
    rms_norm,
    step_gdn_v4,
    step_sw_gqa_sink,
    step_v3_legacy_mem,
)
from models.v4.heads import (
    apply_motor_head,
    apply_video_huber_pred,
    sample_video_patch,
)
from models.v4.model import (
    FROZEN_CODEC_PARAMS_MIMI,
    FROZEN_CODEC_PARAMS_WAN21,
    FROZEN_CODEC_STATE_BYTES_BIDIR_BF16,
    apply_v4_core_seq,
    embed_v4_packet_step,
    init_v4_core_state,
    init_v4_model_params,
    step_v4_core,
    summarize_v4_accounting,
)
from models.v4.spec import (
    SLWMv4Spec,
    compute_v4_core_streaming_state_bytes,
    make_slwm_v4_spec,
)

EPISTEMIC_STATUS = "exploratory_diagnostic_not_gate_evidence"
DEFAULT_PROBE1_RUN_IDS = (
    "A0_3to1_single_bank",
    "C5_routed_2bank",
    "C6_routed_4bank",
    "C4_rank128",
    "B1_sw_gqa",
)
DEFAULT_PROBE1_HORIZONS = (64, 256, 750)
DEFAULT_PROBE2_RUN_IDS = ("A0_3to1_single_bank", "H1_huber_video_abl", "B1_sw_gqa")
DEFAULT_PROBE3_RUN_IDS = ("C5_routed_2bank", "C6_routed_4bank", "B0_v3_ref")
DEFAULT_PROBE4_HORIZONS = (1, 2, 4, 8, 16)


def _cos_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise cosine similarity along the last axis."""
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    return np.sum(a * b, axis=-1) / np.maximum(na[..., 0] * nb[..., 0], eps)


def _ridge_binary_acc(
    z_all: np.ndarray,
    y_all: np.ndarray,
    *,
    reg: float = 1.0,
) -> float:
    """Closed-form Ridge binary linear probe accuracy with deterministic 50/50 split (no model updates)."""
    n = int(z_all.shape[0])
    if n < 4:
        return 0.5
    n_tr = n // 2
    z_tr, z_te = z_all[:n_tr], z_all[n_tr:]
    y_tr, y_te = y_all[:n_tr], y_all[n_tr:]
    # Augment bias column
    x_tr = np.concatenate([z_tr, np.ones((n_tr, 1), dtype=np.float32)], axis=1)
    x_te = np.concatenate([z_te, np.ones((n - n_tr, 1), dtype=np.float32)], axis=1)
    d = x_tr.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[-1, -1] = 0.0
    w = np.linalg.solve(x_tr.T @ x_tr + reg * eye, x_tr.T @ y_tr.astype(np.float64))
    preds = (x_te @ w) >= 0.0
    targets = y_te >= 0.0
    return float(np.mean(preds == targets))


def _make_empty_packet_seq(t_len: int, batch_size: int, spec: SLWMv4Spec, *, dt_s: float = 0.16) -> dict[str, np.ndarray]:
    """Allocate a clean `[T, B, ...]` SLWM-v4 packet dictionary at fixed heartbeat spacing `dt_s`."""
    return {
        "modality_id": np.full((t_len, batch_size), MOD_VIDEO, dtype=np.int32),
        "dt_s": np.full((t_len, batch_size), dt_s, dtype=np.float32),
        "valid_mask": np.ones((t_len, batch_size), dtype=np.float32),
        "reliability": np.ones((t_len, batch_size), dtype=np.float32),
        "reset_mask": np.zeros((t_len, batch_size), dtype=np.bool_),
        "spatial_pos": np.zeros((t_len, batch_size), dtype=np.int32),
        "text_byte": np.zeros((t_len, batch_size), dtype=np.int32),
        "video_feat": np.zeros((t_len, batch_size, spec.video_patch_dim), dtype=np.float32),
        "audio_codes": np.zeros((t_len, batch_size, spec.audio_codebooks), dtype=np.int32),
        "action_feat": np.zeros((t_len, batch_size, spec.action_dim), dtype=np.float32),
        "proprio_feat": np.zeros((t_len, batch_size, spec.proprio_dim), dtype=np.float32),
        "action_mask": np.zeros((t_len, batch_size, spec.action_dim), dtype=np.float32),
        "proprio_mask": np.zeros((t_len, batch_size, spec.proprio_dim), dtype=np.float32),
    }


def _pack_aloha_motor_features(
    action_14: np.ndarray,
    qpos_14: np.ndarray,
    qvel_14: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map 14-DoF ALOHA bimanual ViperX into non-aliased 52-DoF action / 68-dim proprio schemas."""
    act_52 = np.zeros((UNIFIED_ACTION_DIM,), dtype=np.float32)
    act_mask = np.zeros((UNIFIED_ACTION_DIM,), dtype=np.float32)
    prop_68 = np.zeros((UNIFIED_PROPRIO_DIM,), dtype=np.float32)
    prop_mask = np.zeros((UNIFIED_PROPRIO_DIM,), dtype=np.float32)

    la = ACTION_SLICES["left_arm_7dof"]
    ra = ACTION_SLICES["right_arm_7dof"]
    lg = ACTION_SLICES["left_hand_or_gripper_7dof"]
    rg = ACTION_SLICES["right_hand_or_gripper_7dof"]

    act_52[la.start : la.start + 6] = action_14[0:6]
    act_52[lg.start] = action_14[6]
    act_52[ra.start : ra.start + 6] = action_14[7:13]
    act_52[rg.start] = action_14[13]

    act_mask[la.start : la.start + 6] = 1.0
    act_mask[lg.start] = 1.0
    act_mask[ra.start : ra.start + 6] = 1.0
    act_mask[rg.start] = 1.0

    # Store joint positions in joint_state_52dof mirror and normalized velocities in force/aux slice
    prop_68[la.start : la.start + 6] = qpos_14[0:6]
    prop_68[lg.start] = qpos_14[6]
    prop_68[ra.start : ra.start + 6] = qpos_14[7:13]
    prop_68[rg.start] = qpos_14[13]
    prop_mask[la.start : la.start + 6] = 1.0
    prop_mask[lg.start] = 1.0
    prop_mask[ra.start : ra.start + 6] = 1.0
    prop_mask[rg.start] = 1.0

    # Map left/right arm velocities into wrist force/torque 6D slots (disjoint diagnostic carrier)
    lw = PROPRIO_SLICES["left_wrist_force_torque_6d"]
    rw = PROPRIO_SLICES["right_wrist_force_torque_6d"]
    prop_68[lw] = qvel_14[0:6]
    prop_68[rw] = qvel_14[7:13]
    prop_mask[lw] = 1.0
    prop_mask[rw] = 1.0
    return act_52, act_mask, prop_68, prop_mask


def _unpack_aloha_action_14(act_52: np.ndarray) -> np.ndarray:
    la = ACTION_SLICES["left_arm_7dof"]
    ra = ACTION_SLICES["right_arm_7dof"]
    lg = ACTION_SLICES["left_hand_or_gripper_7dof"]
    rg = ACTION_SLICES["right_hand_or_gripper_7dof"]
    return np.concatenate(
        [
            act_52[la.start : la.start + 6],
            [act_52[lg.start]],
            act_52[ra.start : ra.start + 6],
            [act_52[rg.start]],
        ],
        axis=0,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Probe 1: Long-Horizon Associative & Overwrite Recall vs Working-Memory Capacity
# ---------------------------------------------------------------------------


def probe_long_horizon_overwrite_recall(
    *,
    profile: str = "tiny_unit",
    run_ids: tuple[str, ...] = DEFAULT_PROBE1_RUN_IDS,
    horizons: tuple[int, ...] = DEFAULT_PROBE1_HORIZONS,
    n_trials: int = 12,
    seed: int = 4201,
) -> dict[str, Any]:
    """Probe 1: Synthetic key-value associative overwrite recall across `T in {64, 256, 750}` (`10.2s - 120.0s`).

    Constructs paired trials with an early write `(key_A, val_1)`, an early preserved `(key_B, val_B)`,
    and a distractor-filled timeline up to `T` (`dt_s = 0.16 s`/step). Compares:
      - `no_overwrite`: `key_A -> val_1` kept intact,
      - `overwrite`: `key_A -> val_2` (`-val_1`) written at `t = T // 2`,
      - `null`: distractors only (no `key_A`/`key_B` write),
      - `fresh`: `key_A -> val_1` written immediately before final query (`t = T - 3`).
    Measures cosine retention across distractors, overwrite cosine separability, and closed-form
    Ridge linear-probe accuracy on `Z_processed` for both overwritten (`val_1` vs `val_2`) and
    preserved (`+val_B` vs `-val_B`) keys.
    """
    rng = np.random.default_rng(seed)
    pd = SLWMv4HeartbeatSpec().video_patch_dim
    half = pd // 2

    # Build orthonormal-like random key/value dictionaries per trial
    key_A = rng.normal(0.0, 1.0 / math.sqrt(half), size=(n_trials, half)).astype(np.float32)
    key_B = rng.normal(0.0, 1.0 / math.sqrt(half), size=(n_trials, half)).astype(np.float32)
    val_1 = rng.normal(0.0, 1.0 / math.sqrt(half), size=(n_trials, half)).astype(np.float32)
    val_B = rng.normal(0.0, 1.0 / math.sqrt(half), size=(n_trials, half)).astype(np.float32)
    # Binary signs for Ridge separability test across trials
    sign_ov = np.where((np.arange(n_trials) % 2) == 0, 1.0, -1.0).astype(np.float32)
    sign_pr = np.where(((np.arange(n_trials) // 2) % 2) == 0, 1.0, -1.0).astype(np.float32)

    kv_A_1 = np.concatenate([key_A, val_1 * sign_ov[:, None]], axis=1)
    kv_A_2 = np.concatenate([key_A, -val_1 * sign_ov[:, None]], axis=1)
    kv_B = np.concatenate([key_B, val_B * sign_pr[:, None]], axis=1)
    q_A = np.concatenate([key_A, np.zeros((n_trials, half), dtype=np.float32)], axis=1)
    q_B = np.concatenate([key_B, np.zeros((n_trials, half), dtype=np.float32)], axis=1)

    configs_out: dict[str, Any] = {}
    base_key = jax.random.PRNGKey(seed)

    for idx, rid in enumerate(run_ids):
        spec = make_slwm_v4_spec(profile=profile, run_id=rid)
        params = init_v4_model_params(jax.random.fold_in(base_key, idx), spec)
        acct = summarize_v4_accounting(spec, params, init_v4_core_state(spec, batch_size=1))

        @jax.jit
        def _run_seq(batch_jax: dict[str, jax.Array]) -> tuple[jax.Array, dict[str, jax.Array]]:
            st0 = init_v4_core_state(spec, batch_size=n_trials)
            z_seq, _, diag = apply_v4_core_seq(
                params,
                st0,
                batch_jax,
                spec,
                matmul_dtype=jnp.float32,
                wy_chunk_size=64,
                gqa_chunk_size=64,
                use_remat=False,
                assume_all_valid=True,
            )
            return z_seq, diag

        horizon_res: dict[int, Any] = {}
        for t_len in horizons:
            distractors = rng.normal(0.0, 0.25 / math.sqrt(pd), size=(t_len, n_trials, pd)).astype(np.float32)
            t_write_a = 2
            t_write_b = 4
            t_over = max(8, t_len // 2)
            t_q_a = t_len - 2
            t_q_b = t_len - 1

            def _build_cond(cond: str) -> dict[str, jax.Array]:
                pkt = _make_empty_packet_seq(t_len, n_trials, spec, dt_s=0.16)
                pkt["reset_mask"][0, :] = True
                vf = distractors.copy()
                sp = np.zeros((t_len, n_trials), dtype=np.int32)
                if cond in ("no_overwrite", "overwrite"):
                    vf[t_write_a] = kv_A_1
                    vf[t_write_b] = kv_B
                    sp[t_write_a] = 1
                    sp[t_write_b] = 2
                if cond == "overwrite":
                    vf[t_over] = kv_A_2
                    sp[t_over] = 3
                if cond == "fresh":
                    vf[t_q_a - 2] = kv_A_1
                    vf[t_q_a - 1] = kv_B
                    sp[t_q_a - 2] = 1
                    sp[t_q_a - 1] = 2
                vf[t_q_a] = q_A
                vf[t_q_b] = q_B
                sp[t_q_a] = 4
                sp[t_q_b] = 5
                pkt["video_feat"] = vf
                pkt["spatial_pos"] = sp
                return {k: jnp.asarray(v) for k, v in pkt.items()}

            z_null, _ = _run_seq(_build_cond("null"))
            z_noov, diag_noov = _run_seq(_build_cond("no_overwrite"))
            z_ov, diag_ov = _run_seq(_build_cond("overwrite"))
            z_fresh, _ = _run_seq(_build_cond("fresh"))

            zn = np.asarray(z_null)
            z1 = np.asarray(z_noov)
            z2 = np.asarray(z_ov)
            zf = np.asarray(z_fresh)

            # Retention of key_A->val_1 across T steps relative to fresh query response
            d_fresh_a = zf[t_q_a] - zn[t_q_a]
            d_noov_a = z1[t_q_a] - zn[t_q_a]
            d_ov_a = z2[t_q_a] - zn[t_q_a]

            retention_cos = float(np.mean(_cos_sim(d_noov_a, d_fresh_a)))
            retention_l2_ratio = float(
                np.mean(np.linalg.norm(d_noov_a, axis=-1)) / np.maximum(np.mean(np.linalg.norm(d_fresh_a, axis=-1)), 1e-8)
            )
            # Overwrite separability: how strongly overwrite shifts latent away from pre-overwrite state
            overwrite_cos_dist = float(np.mean(1.0 - _cos_sim(d_ov_a, d_noov_a)))
            overwrite_l2_sep = float(np.mean(np.linalg.norm(d_ov_a - d_noov_a, axis=-1)))

            # Linear probe separability: can Ridge distinguish val_1 (+1) vs val_2 (-1) after overwrite,
            # and preserved key_B (+1 vs -1) at t = T-1?
            z_probe_ov = np.concatenate([z1[t_q_a] - zn[t_q_a], z2[t_q_a] - zn[t_q_a]], axis=0)
            y_probe_ov = np.concatenate([sign_ov, -sign_ov], axis=0)
            # Interleave pairs so 50/50 split contains balanced unseen trials
            idx_even = np.arange(n_trials)
            z_ov_pair = np.stack([z1[t_q_a] - zn[t_q_a], z2[t_q_a] - zn[t_q_a]], axis=1).reshape(2 * n_trials, -1)
            y_ov_pair = np.stack([sign_ov, -sign_ov], axis=1).reshape(2 * n_trials)
            del z_probe_ov, y_probe_ov, idx_even
            linear_probe_overwrite_acc = _ridge_binary_acc(z_ov_pair, y_ov_pair, reg=1.0)
            linear_probe_preserved_acc = _ridge_binary_acc(z2[t_q_b] - zn[t_q_b], sign_pr, reg=1.0)

            horizon_res[int(t_len)] = {
                "horizon_hb": int(t_len),
                "duration_sec": round(t_len * 0.16, 2),
                "retention_cos": round(retention_cos, 6),
                "retention_l2_ratio": round(retention_l2_ratio, 6),
                "overwrite_cos_dist": round(overwrite_cos_dist, 6),
                "overwrite_l2_sep": round(overwrite_l2_sep, 6),
                "linear_probe_overwrite_acc": round(linear_probe_overwrite_acc, 4),
                "linear_probe_preserved_acc": round(linear_probe_preserved_acc, 4),
                "mem_frob_mean": round(float(np.mean(np.asarray(diag_ov["frob_mean"]))), 6),
                "mem_frob_max": round(float(np.max(np.asarray(diag_ov["frob_max"]))), 6),
                "r_nowrite_mean": round(float(np.mean(np.asarray(diag_ov["r_nowrite"]))), 6),
                "no_overwrite_frob_mean": round(float(np.mean(np.asarray(diag_noov["frob_mean"]))), 6),
            }

        configs_out[rid] = {
            "backbone_family": spec.backbone_family,
            "n_banks": spec.n_banks,
            "n_mem_heads": spec.n_mem_heads,
            "mem_key_dim": spec.mem_key_dim,
            "window_size": spec.window_size,
            "core_params": acct["core_params_actual"],
            "core_state_bytes_b1": acct["core_state_bytes_b1_actual"],
            "core_state_mib_b1": acct["core_state_mib_b1"],
            "horizons": horizon_res,
        }

    return {
        "probe": "probe1_long_horizon_overwrite_recall",
        "epistemic_status": EPISTEMIC_STATUS,
        "profile": profile,
        "horizons_hb": [int(h) for h in horizons],
        "n_trials": int(n_trials),
        "configs": configs_out,
    }


# ---------------------------------------------------------------------------
# Probe 2: Flow-Video vs Latent-Dynamics Consistency
# ---------------------------------------------------------------------------


def _generate_3phase_video_latents(
    *,
    n_hb_per_phase: int,
    n_patches: int = 15,
    patch_dim: int = 1024,
    seed: int = 4202,
) -> tuple[np.ndarray, list[str]]:
    """Generate synthetic 3-phase Wan 2.1 latent trajectory (`static`, `linear_motion`, `occlusion`)."""
    rng = np.random.default_rng(seed)
    bg = rng.normal(0.0, 0.35, size=(n_patches, patch_dim)).astype(np.float32)
    obj = rng.normal(0.0, 0.75, size=(patch_dim,)).astype(np.float32)
    occ = rng.normal(0.0, 0.15, size=(patch_dim,)).astype(np.float32)

    frames: list[np.ndarray] = []
    phases: list[str] = []

    # Phase 1: Static (stationary object at patch 6)
    for _ in range(n_hb_per_phase):
        f = bg.copy()
        f[6] = f[6] + obj
        frames.append(f)
        phases.append("static")

    # Phase 2: Linear motion across middle row patches 5 -> 9 (interpolated smoothly)
    for h in range(n_hb_per_phase):
        f = bg.copy()
        pos = 5.0 + 4.0 * (float(h) / max(1, n_hb_per_phase - 1))
        lo = int(math.floor(pos))
        hi = min(n_patches - 1, lo + 1)
        alpha = pos - lo
        f[lo] = f[lo] + (1.0 - alpha) * obj
        if hi != lo:
            f[hi] = f[hi] + alpha * obj
        frames.append(f)
        phases.append("linear_motion")

    # Phase 3: Occlusion (middle row 5..9 occluded for first 2/3 of phase, then revealed)
    occ_end = max(1, (2 * n_hb_per_phase) // 3)
    for h in range(n_hb_per_phase):
        f = bg.copy()
        if h < occ_end:
            for sp in range(5, 10):
                f[sp] = occ
        else:
            f[9] = f[9] + obj
        frames.append(f)
        phases.append("occlusion")

    return np.stack(frames, axis=0).astype(np.float32), phases


def probe_flow_video_latent_dynamics(
    *,
    profile: str = "tiny_unit",
    run_ids: tuple[str, ...] = DEFAULT_PROBE2_RUN_IDS,
    n_hb_per_phase: int = 6,
    seed: int = 4202,
) -> dict[str, Any]:
    """Probe 2: Flow-Video vs Latent-Dynamics Consistency across `static`, `linear_motion`, and `occlusion`."""
    gt_video, phase_labels = _generate_3phase_video_latents(
        n_hb_per_phase=n_hb_per_phase,
        n_patches=15,
        patch_dim=1024,
        seed=seed,
    )
    total_hb = gt_video.shape[0]
    base_key = jax.random.PRNGKey(seed)
    configs_out: dict[str, Any] = {}

    for idx, rid in enumerate(run_ids):
        spec = make_slwm_v4_spec(profile=profile, run_id=rid)
        params = init_v4_model_params(jax.random.fold_in(base_key, idx), spec)
        acct = summarize_v4_accounting(spec, params, init_v4_core_state(spec, batch_size=1))

        @jax.jit
        def _step_vid(st: dict[str, Any], vf: jax.Array, sp: jax.Array, dt: jax.Array, rst: jax.Array):
            pkt = {
                "modality_id": jnp.array([MOD_VIDEO], dtype=jnp.int32),
                "dt_s": dt,
                "valid_mask": jnp.array([1.0], dtype=jnp.float32),
                "reliability": jnp.array([1.0], dtype=jnp.float32),
                "reset_mask": rst,
                "spatial_pos": sp,
                "text_byte": jnp.array([0], dtype=jnp.int32),
                "video_feat": vf,
                "audio_codes": jnp.zeros((1, spec.audio_codebooks), dtype=jnp.int32),
                "action_feat": jnp.zeros((1, spec.action_dim), dtype=jnp.float32),
                "proprio_feat": jnp.zeros((1, spec.proprio_dim), dtype=jnp.float32),
                "action_mask": jnp.zeros((1, spec.action_dim), dtype=jnp.float32),
                "proprio_mask": jnp.zeros((1, spec.proprio_dim), dtype=jnp.float32),
            }
            return step_v4_core(params, st, pkt, spec, matmul_dtype=jnp.float32)

        @jax.jit
        def _pred_patch(z: jax.Array, sp: jax.Array, k: jax.Array) -> jax.Array:
            if spec.video_head_type == "huber":
                return apply_video_huber_pred(params["heads"]["head_video"], z, sp, spec, matmul_dtype=jnp.float32)
            vp, _ = sample_video_patch(
                params["heads"]["head_video"],
                z,
                sp,
                k,
                spec,
                nfe=spec.video_flow_nfe,
                matmul_dtype=jnp.float32,
            )
            return vp

        @jax.jit
        def _embed_vid(vf: jax.Array, sp: jax.Array) -> jax.Array:
            pkt = {
                "modality_id": jnp.array([MOD_VIDEO], dtype=jnp.int32),
                "dt_s": jnp.array([0.0], dtype=jnp.float32),
                "valid_mask": jnp.array([1.0], dtype=jnp.float32),
                "reliability": jnp.array([1.0], dtype=jnp.float32),
                "spatial_pos": sp,
                "video_feat": vf,
            }
            return embed_v4_packet_step(params["edge"], pkt, spec, matmul_dtype=jnp.float32)

        st_gt = init_v4_core_state(spec, batch_size=1)
        st_roll = init_v4_core_state(spec, batch_size=1)
        z_gt_hb = []
        z_roll_hb = []
        tf_patch_l2 = []
        tf_patch_cos_div = []
        roll_patch_l2 = []
        roll_patch_cos_div = []
        emb_patch_l2 = []

        rng_key = jax.random.PRNGKey(seed + 99)
        z_gt_cur = jnp.zeros((1, spec.d_model), dtype=jnp.float32)
        z_roll_cur = jnp.zeros((1, spec.d_model), dtype=jnp.float32)

        for h in range(total_hb):
            # Predict patches for heartbeat h from current states before observing heartbeat h
            tf_errs_l2, tf_errs_cd = [], []
            rl_errs_l2, rl_errs_cd = [], []
            emb_errs_l2 = []

            for p in range(spec.video_spatial_packets):
                sp_arr = jnp.array([p], dtype=jnp.int32)
                dt_arr = jnp.array([0.16 if (h > 0 and p == 0) else 0.0], dtype=jnp.float32)
                rst_arr = jnp.array([h == 0 and p == 0], dtype=jnp.bool_)
                gt_p = jnp.asarray(gt_video[h, p : p + 1])

                rng_key, k_tf, k_rl = jax.random.split(rng_key, 3)
                vp_tf = _pred_patch(z_gt_cur, sp_arr, k_tf)
                # Warmup first 2 heartbeats with GT, then roll out closed-loop predicted video latents
                if h < 2:
                    vp_rl = gt_p
                else:
                    vp_rl = _pred_patch(z_roll_cur, sp_arr, k_rl)

                gt_np = np.asarray(gt_p[0])
                tf_np = np.asarray(vp_tf[0])
                rl_np = np.asarray(vp_rl[0])
                tf_errs_l2.append(float(np.linalg.norm(tf_np - gt_np)))
                tf_errs_cd.append(float(1.0 - _cos_sim(tf_np, gt_np)))
                rl_errs_l2.append(float(np.linalg.norm(rl_np - gt_np)))
                rl_errs_cd.append(float(1.0 - _cos_sim(rl_np, gt_np)))

                e_gt = np.asarray(_embed_vid(gt_p, sp_arr)[0])
                e_rl = np.asarray(_embed_vid(vp_rl, sp_arr)[0])
                emb_errs_l2.append(float(np.linalg.norm(e_rl - e_gt)))

                z_gt_cur, st_gt, _ = _step_vid(st_gt, gt_p, sp_arr, dt_arr, rst_arr)
                z_roll_cur, st_roll, _ = _step_vid(st_roll, vp_rl, sp_arr, dt_arr, rst_arr)

            z_gt_hb.append(np.asarray(z_gt_cur[0]))
            z_roll_hb.append(np.asarray(z_roll_cur[0]))
            tf_patch_l2.append(float(np.mean(tf_errs_l2)))
            tf_patch_cos_div.append(float(np.mean(tf_errs_cd)))
            roll_patch_l2.append(float(np.mean(rl_errs_l2)))
            roll_patch_cos_div.append(float(np.mean(rl_errs_cd)))
            emb_patch_l2.append(float(np.mean(emb_errs_l2)))

        z_gt_arr = np.stack(z_gt_hb, axis=0)
        z_rl_arr = np.stack(z_roll_hb, axis=0)
        z_l2_all = np.linalg.norm(z_rl_arr - z_gt_arr, axis=-1)
        z_cd_all = 1.0 - _cos_sim(z_rl_arr, z_gt_arr)

        phase_metrics: dict[str, Any] = {}
        for phase_name in ("static", "linear_motion", "occlusion"):
            idxs = [i for i, ph in enumerate(phase_labels) if ph == phase_name]
            z_l2 = float(np.mean(z_l2_all[idxs]))
            z_cd = float(np.mean(z_cd_all[idxs]))
            tf_l2 = float(np.mean([tf_patch_l2[i] for i in idxs]))
            tf_cd = float(np.mean([tf_patch_cos_div[i] for i in idxs]))
            rl_l2 = float(np.mean([roll_patch_l2[i] for i in idxs]))
            rl_cd = float(np.mean([roll_patch_cos_div[i] for i in idxs]))
            emb_l2 = float(np.mean([emb_patch_l2[i] for i in idxs]))
            phase_metrics[phase_name] = {
                "n_heartbeats": len(idxs),
                "z_traj_l2_mean": round(z_l2, 6),
                "z_traj_cos_div_mean": round(z_cd, 6),
                "tf_video_patch_l2": round(tf_l2, 6),
                "tf_video_patch_cos_div": round(tf_cd, 6),
                "rollout_video_patch_l2": round(rl_l2, 6),
                "rollout_video_patch_cos_div": round(rl_cd, 6),
                "encoded_latent_l2": round(emb_l2, 6),
                "processor_to_head_l2_ratio": round(z_l2 / max(tf_l2, 1e-6), 6),
            }

        configs_out[rid] = {
            "backbone_family": spec.backbone_family,
            "video_head_type": spec.video_head_type,
            "core_params": acct["core_params_actual"],
            "phases": phase_metrics,
        }

    return {
        "probe": "probe2_flow_video_latent_dynamics",
        "epistemic_status": EPISTEMIC_STATUS,
        "profile": profile,
        "n_heartbeats_per_phase": int(n_hb_per_phase),
        "phase_names": ["static", "linear_motion", "occlusion"],
        "configs": configs_out,
    }


# ---------------------------------------------------------------------------
# Probe 3: Multi-Timescale Bank Specialization & Routing Entropy
# ---------------------------------------------------------------------------


def _step_core_with_bank_telemetry(
    params: dict[str, Any],
    state: dict[str, Any],
    packet_t: dict[str, jax.Array],
    spec: SLWMv4Spec,
) -> tuple[jax.Array, dict[str, Any], dict[str, np.ndarray]]:
    """Step SLWM-v4 core while extracting exact per-bank Frobenius norms & router weights."""
    x = embed_v4_packet_step(params["edge"], packet_t, spec, matmul_dtype=jnp.float32)
    mod_t = packet_t["modality_id"].astype(jnp.int32)
    dt_t = packet_t["dt_s"].astype(jnp.float32)
    vld_t = packet_t["valid_mask"].astype(jnp.float32)
    rel_t = packet_t["reliability"].astype(jnp.float32)
    rst_t = packet_t["reset_mask"].astype(jnp.bool_)
    dt_pos = jnp.maximum(dt_t, 0.0)

    scale = spec.depth_residual_scale
    new_layers = []
    core_p = params["core"]

    bank_frob_layers: list[np.ndarray] = []
    bank_eta_layers: list[np.ndarray] = []
    bank_nw_layers: list[np.ndarray] = []

    for i, lt in enumerate(spec.layer_types()):
        lp = core_p["layers"][i]
        ls = state["layers"][i]
        if lt in ("gdn", "v3_dual"):
            x_in_mem = x
            if lt == "gdn":
                m_out, m_st, m_d = step_gdn_v4(
                    lp["mem"], ls["mem"], x_in_mem, mod_t, dt_t, vld_t, rel_t, rst_t, spec, matmul_dtype=jnp.float32
                )
                x = x + scale * m_out
                x = x + scale * apply_ffn(lp["ffn"], x, mod_t, vld_t, spec, matmul_dtype=jnp.float32)
                new_layers.append({"mem": m_st})
            else:
                g_out, g_st = step_sw_gqa_sink(lp["gqa"], ls["gqa"], x, vld_t, rst_t, spec, matmul_dtype=jnp.float32)
                m_out, m_st, m_d = step_v3_legacy_mem(
                    lp["mem"], ls["mem"], x_in_mem, mod_t, dt_t, vld_t, rel_t, rst_t, spec, matmul_dtype=jnp.float32
                )
                x = x + scale * (g_out + m_out)
                x = x + scale * apply_ffn(lp["ffn"], x, mod_t, vld_t, spec, matmul_dtype=jnp.float32)
                new_layers.append({"gqa": g_st, "mem": m_st})

            # Exact per-bank matrix Frobenius norm: M [B, nb, nh, dv, dk] -> [B, nb]
            m_arr = np.asarray(m_st["M"])
            frob_b = np.sqrt(np.sum(m_arr * m_arr, axis=(2, 3, 4)) + 1e-12)
            bank_frob_layers.append(frob_b)

            # Exact per-bank router weights (using diag["novelty"] computed strictly before write)
            nb, nh = spec.n_banks, spec.n_mem_heads
            h_tot = nb * nh
            if spec.use_surprise_router:
                xn = rms_norm(x_in_mem, lp["mem"]["norm_w"])
                r_logits = _eval_surprise_router_logits(
                    lp["mem"], xn, mod_t, dt_pos, rel_t, m_d["novelty"], spec, jnp.float32
                )
                route_raw = float(spec.beta_max) * jax.nn.sigmoid(r_logits[:, :h_tot].reshape(x.shape[0], nb, nh))
                if spec.use_nowrite_option:
                    r_nw_b = jax.nn.sigmoid(r_logits[:, h_tot:])
                    keep_b = 1.0 - r_nw_b
                else:
                    r_nw_b = jnp.zeros((x.shape[0], nb), dtype=jnp.float32)
                    keep_b = jnp.ones((x.shape[0], nb), dtype=jnp.float32)
                eta_bh = np.asarray(route_raw * keep_b[:, :, None])
                bank_eta_layers.append(np.mean(eta_bh, axis=-1))
                bank_nw_layers.append(np.asarray(r_nw_b))
            else:
                eff_eta = np.asarray(m_d["eff_eta"])[:, None]
                bank_eta_layers.append(np.broadcast_to(eff_eta, (x.shape[0], nb)))
                bank_nw_layers.append(np.zeros((x.shape[0], nb), dtype=np.float32))
        elif lt == "gqa":
            g_out, g_st = step_sw_gqa_sink(lp["gqa"], ls["gqa"], x, vld_t, rst_t, spec, matmul_dtype=jnp.float32)
            x = x + scale * g_out
            x = x + scale * apply_ffn(lp["ffn"], x, mod_t, vld_t, spec, matmul_dtype=jnp.float32)
            new_layers.append({"gqa": g_st})

    z_t = rms_norm(x, core_p["final_norm_w"]) * vld_t[:, None]
    telemetry = {
        "bank_frob": np.mean(np.stack(bank_frob_layers, axis=0), axis=0),  # [B, nb]
        "bank_eta": np.mean(np.stack(bank_eta_layers, axis=0), axis=0),    # [B, nb]
        "bank_nowrite": np.mean(np.stack(bank_nw_layers, axis=0), axis=0), # [B, nb]
    }
    return z_t, {"layers": new_layers}, telemetry


def _build_modality_stream(stream_name: str, seq_len: int, spec: SLWMv4Spec, seed: int) -> dict[str, np.ndarray]:
    """Build controlled synthetic stream (`text_only`, `audio_only`, `visual_only`, `joint_multimodal`)."""
    rng = np.random.default_rng(seed)
    pkt = _make_empty_packet_seq(seq_len, 1, spec, dt_s=0.16)
    pkt["reset_mask"][0, 0] = True

    t_axis = np.arange(seq_len, dtype=np.float32)
    slow_env = 0.6 + 0.4 * np.sin(2.0 * math.pi * t_axis / max(16.0, float(seq_len)))
    fast_env = rng.normal(0.0, 1.0, size=(seq_len,))

    for t in range(seq_len):
        if stream_name == "text_only":
            mod = MOD_TEXT
        elif stream_name == "audio_only":
            mod = MOD_AUDIO
        elif stream_name == "visual_only":
            mod = MOD_VIDEO
        elif stream_name == "joint_multimodal":
            mod = (MOD_VIDEO, MOD_AUDIO, MOD_TEXT, MOD_MOTOR)[t % 4]
        else:
            raise ValueError(f"Unknown stream_name={stream_name!r}")

        pkt["modality_id"][t, 0] = mod
        if mod == MOD_TEXT:
            pkt["text_byte"][t, 0] = int(32 + ((t * 13 + int(abs(fast_env[t]) * 17)) % 95))
        elif mod == MOD_AUDIO:
            pkt["audio_codes"][t, 0] = rng.integers(0, spec.audio_vocab_size, size=(spec.audio_codebooks,), dtype=np.int32)
        elif mod == MOD_VIDEO:
            pkt["spatial_pos"][t, 0] = t % spec.video_spatial_packets
            pkt["video_feat"][t, 0] = (
                slow_env[t] * 0.5 * np.sin(np.linspace(0, 6.28, spec.video_patch_dim))
                + 0.3 * rng.normal(0.0, 1.0, size=(spec.video_patch_dim,))
            ).astype(np.float32)
        elif mod == MOD_MOTOR:
            pkt["action_mask"][t, 0, :14] = 1.0
            pkt["proprio_mask"][t, 0, :14] = 1.0
            pkt["action_feat"][t, 0, :14] = (0.3 * slow_env[t] + 0.1 * fast_env[t]).astype(np.float32)
            pkt["proprio_feat"][t, 0, :14] = (0.25 * slow_env[t]).astype(np.float32)
    return pkt


def _spectral_band_fractions(traj: np.ndarray) -> tuple[float, float]:
    """Compute slow (low-freq) vs fast (high-freq) temporal FFT energy fractions for 1D trajectory `[T]`."""
    x = traj.astype(np.float64) - np.mean(traj.astype(np.float64))
    spec_mag = np.abs(np.fft.rfft(x)) ** 2
    # Exclude DC component (bin 0)
    ac = spec_mag[1:]
    if ac.size < 2 or float(np.sum(ac)) <= 1e-12:
        return 0.5, 0.5
    split_lo = max(1, ac.size // 4)
    split_hi = max(split_lo, ac.size // 2)
    tot = float(np.sum(ac))
    slow_frac = float(np.sum(ac[:split_lo]) / tot)
    fast_frac = float(np.sum(ac[split_hi:]) / tot)
    return slow_frac, fast_frac


def probe_multitimescale_bank_specialization(
    *,
    profile: str = "tiny_unit",
    run_ids: tuple[str, ...] = DEFAULT_PROBE3_RUN_IDS,
    seq_len: int = 64,
    seed: int = 4203,
) -> dict[str, Any]:
    """Probe 3: Per-bank state norms, fast/slow spectrum energy & routing entropy across modalities."""
    streams = ("text_only", "audio_only", "visual_only", "joint_multimodal")
    stream_pkts = {s: _build_modality_stream(s, seq_len, make_slwm_v4_spec(profile=profile, run_id=run_ids[0]), seed + i) for i, s in enumerate(streams)}

    base_key = jax.random.PRNGKey(seed)
    configs_out: dict[str, Any] = {}

    for idx, rid in enumerate(run_ids):
        spec = make_slwm_v4_spec(profile=profile, run_id=rid)
        params = init_v4_model_params(jax.random.fold_in(base_key, idx), spec)
        nb = spec.n_banks

        # Effective learned timescales (seconds) across memory layers
        taus_layers = []
        for i, lt in enumerate(spec.layer_types()):
            if lt in ("gdn", "v3_dual"):
                tau_l = np.asarray(_compute_bounded_tau(params["core"]["layers"][i]["mem"]["log_tau"], spec.init_timescales_s))
                taus_layers.append(tau_l)
        mean_taus = [round(float(v), 4) for v in np.mean(np.stack(taus_layers, axis=0), axis=0)]

        stream_res: dict[str, Any] = {}
        eta_profiles: dict[str, np.ndarray] = {}
        frob_profiles: dict[str, np.ndarray] = {}

        for s_name in streams:
            pkt_np = stream_pkts[s_name]
            st = init_v4_core_state(spec, batch_size=1)
            frobs = np.zeros((seq_len, nb), dtype=np.float64)
            etas = np.zeros((seq_len, nb), dtype=np.float64)
            nws = np.zeros((seq_len, nb), dtype=np.float64)

            for t in range(seq_len):
                pkt_t = {k: jnp.asarray(v[t]) for k, v in pkt_np.items()}
                _, st, tel = _step_core_with_bank_telemetry(params, st, pkt_t, spec)
                frobs[t] = tel["bank_frob"][0]
                etas[t] = tel["bank_eta"][0]
                nws[t] = tel["bank_nowrite"][0]

            # Normalized Shannon routing entropy across banks
            eta_sum = np.sum(etas, axis=-1, keepdims=True)
            p_b = etas / np.maximum(eta_sum, 1e-9)
            ent_t = -np.sum(p_b * np.log(np.clip(p_b, 1e-9, 1.0)), axis=-1)
            max_ent = math.log(float(max(2, nb)))
            norm_ent = float(np.mean(ent_t) / max_ent) if nb > 1 else 0.0

            slow_energies = []
            fast_energies = []
            for b in range(nb):
                sf, ff = _spectral_band_fractions(frobs[:, b])
                slow_energies.append(round(sf, 6))
                fast_energies.append(round(ff, 6))

            mean_frob_b = np.mean(frobs, axis=0)
            mean_eta_b = np.mean(etas, axis=0)
            mean_nw_b = np.mean(nws, axis=0)
            eta_profiles[s_name] = mean_eta_b
            frob_profiles[s_name] = mean_frob_b

            # Bank specialization index: coefficient of variation across banks on write rate
            eta_cv = float(np.std(mean_eta_b) / np.maximum(np.mean(mean_eta_b), 1e-8)) if nb > 1 else 0.0

            stream_res[s_name] = {
                "bank_mean_frob": [round(float(x), 6) for x in mean_frob_b],
                "bank_final_frob": [round(float(x), 6) for x in frobs[-1]],
                "bank_mean_eta": [round(float(x), 6) for x in mean_eta_b],
                "bank_mean_nowrite": [round(float(x), 6) for x in mean_nw_b],
                "bank_slow_band_energy_frac": slow_energies,
                "bank_fast_band_energy_frac": fast_energies,
                "routing_entropy_nats": round(float(np.mean(ent_t)), 6),
                "routing_entropy_norm": round(norm_ent, 6),
                "bank_eta_cv": round(eta_cv, 6),
            }

        # Modality-pair bank correlation (cosine similarity between bank routing profiles)
        mod_pairs = (
            ("text_only", "audio_only"),
            ("text_only", "visual_only"),
            ("audio_only", "visual_only"),
            ("visual_only", "joint_multimodal"),
        )
        pair_corrs: dict[str, float] = {}
        for m1, m2 in mod_pairs:
            c_eta = float(_cos_sim(eta_profiles[m1], eta_profiles[m2]))
            c_frob = float(_cos_sim(frob_profiles[m1], frob_profiles[m2]))
            pair_corrs[f"{m1}_vs_{m2}_eta_cos"] = round(c_eta, 6)
            pair_corrs[f"{m1}_vs_{m2}_frob_cos"] = round(c_frob, 6)

        configs_out[rid] = {
            "backbone_family": spec.backbone_family,
            "n_banks": nb,
            "init_timescales_s": list(spec.init_timescales_s),
            "bounded_timescales_s": mean_taus,
            "streams": stream_res,
            "modality_pair_correlations": pair_corrs,
        }

    return {
        "probe": "probe3_multitimescale_bank_specialization",
        "epistemic_status": EPISTEMIC_STATUS,
        "profile": profile,
        "seq_len": int(seq_len),
        "stream_names": list(streams),
        "configs": configs_out,
    }


# ---------------------------------------------------------------------------
# Probe 4: Action-Conditioned World-Model MPC Horizon Diagnostic (ALOHA-Sim)
# ---------------------------------------------------------------------------


def _score_aloha_transfer_episode(
    *,
    hit_s1: bool,
    best_lift_c: int,
    best_align_c: int,
) -> float:
    s2_ok = best_lift_c >= 15
    s3_ok = best_align_c >= 15
    return float((int(hit_s1) + int(s2_ok) + int(s3_ok)) / 3.0)


def probe_aloha_mpc_horizon(
    *,
    profile: str = "tiny_unit",
    run_id: str = "A0_3to1_single_bank",
    horizons_hb: tuple[int, ...] = DEFAULT_PROBE4_HORIZONS,
    n_episodes: int = 4,
    horizon_25hz: int = 160,
    seed_base: int = 1000,
) -> dict[str, Any]:
    """Probe 4: Sweep MPC imagination horizon `H in {1, 2, 4, 8, 16}` heartbeats on `AlohaTransferCube-v0`.

    Compares:
      1. Oracle-transition replanning MPC (replanning every `H` heartbeats = `4*H` 25 Hz ticks in a cloned
         MuJoCo twin under `0.15 rad` matched arm-joint drift), tracking physical state drift & 3-stage score;
      2. `tiny_unit` SLWM-v4 latent-transition rollout over `H` heartbeats from synchronized `O(1)` core state
         using `apply_motor_head` closed-loop imagination, measuring `Z_processed` drift, proprio L2 error,
         and candidate-chunk ranking / closed-loop 3-stage physical score (`N=4` unseen seeds).
    """
    env_name = "AlohaTransferCube-v0"
    spec = make_slwm_v4_spec(profile=profile, run_id=run_id)
    params = init_v4_model_params(jax.random.PRNGKey(seed_base + 77), spec)

    @jax.jit
    def _step_motor_jit(st: dict[str, Any], act_52: jax.Array, act_m: jax.Array, prop_68: jax.Array, prop_m: jax.Array, dt: jax.Array, rst: jax.Array):
        pkt = {
            "modality_id": jnp.array([MOD_MOTOR], dtype=jnp.int32),
            "dt_s": dt,
            "valid_mask": jnp.array([1.0], dtype=jnp.float32),
            "reliability": jnp.array([1.0], dtype=jnp.float32),
            "reset_mask": rst,
            "spatial_pos": jnp.array([0], dtype=jnp.int32),
            "text_byte": jnp.array([0], dtype=jnp.int32),
            "video_feat": jnp.zeros((1, spec.video_patch_dim), dtype=jnp.float32),
            "audio_codes": jnp.zeros((1, spec.audio_codebooks), dtype=jnp.int32),
            "action_feat": act_52[None, :],
            "proprio_feat": prop_68[None, :],
            "action_mask": act_m[None, :],
            "proprio_mask": prop_m[None, :],
        }
        return step_v4_core(params, st, pkt, spec, matmul_dtype=jnp.float32)

    @jax.jit
    def _pred_motor_jit(z: jax.Array) -> dict[str, jax.Array]:
        return apply_motor_head(params["heads"]["head_motor"], z, matmul_dtype=jnp.float32)

    phys, task = _make_aloha_physics_and_task(env_name)
    phys_twin, task_twin = _make_aloha_physics_and_task(env_name)
    m, d = phys.model.ptr, phys.data.ptr
    mt, dt_ptr = phys_twin.model.ptr, phys_twin.data.ptr
    b_right = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vx300s_right/gripper_link")
    b_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vx300s_left/gripper_link")
    b_box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")

    # Pre-compute reference ground-truth closed-loop trajectories + latent states on N=4 seeds once
    gt_trajs: list[dict[str, Any]] = []
    for ep in range(n_episodes):
        seed = seed_base + ep
        _reset_aloha(phys, task, env_name, seed=seed)
        ql_cmd = d.qpos[0:6].copy().astype(np.float32)
        qr_cmd = d.qpos[8:14].copy().astype(np.float32)
        init_box = d.xpos[b_box].copy()

        st_gt = init_v4_core_state(spec, batch_size=1)
        z_seq = []
        qpos_seq = []
        qvel_seq = []
        act_seq = []
        prop_seq = []
        state_snapshots = []

        for t in range(horizon_25hz):
            qp = d.qpos[0:14].copy().astype(np.float32)
            qv = d.qvel[0:14].copy().astype(np.float32)
            true_box = d.xpos[b_box].copy()
            ql_cmd, qr_cmd, act = _transfer_controller_step(
                t, m, d, b_left=b_left, b_right=b_right, ql_cmd=ql_cmd, qr_cmd=qr_cmd,
                box_obs=true_box, init_box_obs=init_box,
            )
            a52, am, p68, pm = _pack_aloha_motor_features(act, qp, qv)
            state_snapshots.append(st_gt)
            z_t, st_gt, _ = _step_motor_jit(
                st_gt,
                jnp.asarray(a52),
                jnp.asarray(am),
                jnp.asarray(p68),
                jnp.asarray(pm),
                jnp.array([0.0 if t == 0 else 0.04], dtype=jnp.float32),
                jnp.array([t == 0], dtype=jnp.bool_),
            )
            z_seq.append(np.asarray(z_t[0]))
            qpos_seq.append(qp)
            qvel_seq.append(qv)
            act_seq.append(act)
            prop_seq.append(p68)
            _step_aloha_25hz(phys, task, act)

        gt_trajs.append(
            {
                "seed": seed,
                "z_seq": np.stack(z_seq, axis=0),
                "qpos_seq": np.stack(qpos_seq, axis=0),
                "qvel_seq": np.stack(qvel_seq, axis=0),
                "act_seq": np.stack(act_seq, axis=0),
                "prop_seq": np.stack(prop_seq, axis=0),
                "state_snapshots": state_snapshots,
            }
        )

    horizons_out: dict[int, Any] = {}
    for h_hb in horizons_hb:
        chunk_ticks = int(h_hb) * 4
        oracle_scores_clean: list[float] = []
        oracle_scores_drift: list[float] = []
        oracle_s2_drift: list[bool] = []
        oracle_s3_drift: list[bool] = []
        oracle_box_drifts_m: list[float] = []

        wm_mpc_scores: list[float] = []
        wm_s2_rates: list[bool] = []
        wm_latent_l2_drifts: list[float] = []
        wm_latent_cos_sims: list[float] = []
        wm_prop_l2_errs: list[float] = []
        wm_joint_limit_violations = 0
        wm_total_joint_checks = 0

        for ep_idx, traj in enumerate(gt_trajs):
            seed = traj["seed"]
            rng_ep = np.random.default_rng(seed + 500 + h_hb)
            arm_drift_12 = rng_ep.normal(0.0, 0.15, size=(12,)).astype(np.float64)

            # 1. Oracle-Transition Replanning MPC (replan H heartbeats open-loop every H heartbeats)
            for drift_mode, scores_dst in (("clean", oracle_scores_clean), ("drift_0p15rad", oracle_scores_drift)):
                _reset_aloha(phys, task, env_name, seed=seed)
                ql_cmd = d.qpos[0:6].copy().astype(np.float32)
                qr_cmd = d.qpos[8:14].copy().astype(np.float32)
                init_box = d.xpos[b_box].copy()
                hit_s1 = False
                lift_c = best_lift_c = 0
                align_c = best_align_c = 0
                planned_chunk: list[np.ndarray] = []

                for t in range(horizon_25hz):
                    if t % chunk_ticks == 0:
                        # Sync twin to true state and roll out H heartbeats under oracle dynamics
                        with phys_twin.reset_context():
                            dt_ptr.qpos[:] = d.qpos[:]
                            dt_ptr.qvel[:] = d.qvel[:]
                        ql_t, qr_t = ql_cmd.copy(), qr_cmd.copy()
                        planned_chunk = []
                        n_plan = min(chunk_ticks, horizon_25hz - t)
                        for k_off in range(n_plan):
                            t_plan = t + k_off
                            ql_t, qr_t, act_t = _transfer_controller_step(
                                t_plan, mt, dt_ptr, b_left=b_left, b_right=b_right,
                                ql_cmd=ql_t, qr_cmd=qr_t,
                                box_obs=dt_ptr.xpos[b_box].copy(), init_box_obs=init_box,
                            )
                            planned_chunk.append(act_t)
                            _step_aloha_25hz(phys_twin, task_twin, act_t)
                        ql_cmd, qr_cmd = ql_t, qr_t

                    act = planned_chunk[t % chunk_ticks]
                    if drift_mode == "drift_0p15rad":
                        act_exec = _apply_arm_drift_clipped(m, act, arm_drift_12)
                    else:
                        act_exec = act
                    r_step = _step_aloha_25hz(phys, task, act_exec)
                    cf = _get_transfer_contact_flags(phys)
                    cur_box = d.xpos[b_box]
                    if cf["touch_right"] and cur_box[2] >= 0.015:
                        hit_s1 = True
                    if r_step >= 2.0 and cur_box[2] >= 0.14:
                        lift_c += 1
                        best_lift_c = max(best_lift_c, lift_c)
                    else:
                        lift_c = 0
                    if (
                        r_step >= 2.0
                        and cur_box[2] >= 0.16
                        and float(np.linalg.norm(cur_box - TRANSFER_MEET_TARGET)) <= 0.055
                    ):
                        align_c += 1
                        best_align_c = max(best_align_c, align_c)
                    else:
                        align_c = 0

                if drift_mode == "drift_0p15rad":
                    oracle_box_drifts_m.append(float(np.linalg.norm(d.xpos[b_box] - dt_ptr.xpos[b_box])))
                    oracle_s2_drift.append(best_lift_c >= 15)
                    oracle_s3_drift.append(best_align_c >= 15)
                scores_dst.append(_score_aloha_transfer_episode(hit_s1=hit_s1, best_lift_c=best_lift_c, best_align_c=best_align_c))

            # 2. Latent Transition Rollout Drift (`tiny_unit`) across horizon H heartbeats (4*H ticks)
            check_t = min(40, max(4, horizon_25hz - chunk_ticks - 1))
            z_start = jnp.asarray(traj["z_seq"][check_t - 1][None, :])
            st_imag = traj["state_snapshots"][check_t]
            act_m_j = jnp.asarray(_pack_aloha_motor_features(traj["act_seq"][0], traj["qpos_seq"][0], traj["qvel_seq"][0])[1])
            prop_m_j = jnp.asarray(_pack_aloha_motor_features(traj["act_seq"][0], traj["qpos_seq"][0], traj["qvel_seq"][0])[3])

            z_cur = z_start
            for k_off in range(chunk_ticks):
                t_gt = check_t + k_off
                if t_gt >= horizon_25hz:
                    break
                m_pred = _pred_motor_jit(z_cur)
                a_pred = m_pred["action_pred"][0] * act_m_j
                p_pred = m_pred["proprio_pred"][0] * prop_m_j
                z_cur, st_imag, _ = _step_motor_jit(
                    st_imag,
                    a_pred,
                    act_m_j,
                    p_pred,
                    prop_m_j,
                    jnp.array([0.04], dtype=jnp.float32),
                    jnp.array([False], dtype=jnp.bool_),
                )
            t_end = min(horizon_25hz - 1, check_t + chunk_ticks - 1)
            z_imag_end = np.asarray(z_cur[0])
            z_obs_end = traj["z_seq"][t_end]
            p_imag_end = np.asarray(_pred_motor_jit(z_cur)["proprio_pred"][0])
            p_obs_end = traj["prop_seq"][t_end]
            pm_np = np.asarray(prop_m_j) > 0.5

            wm_latent_l2_drifts.append(float(np.linalg.norm(z_imag_end - z_obs_end)))
            wm_latent_cos_sims.append(float(_cos_sim(z_imag_end, z_obs_end)))
            wm_prop_l2_errs.append(float(np.linalg.norm((p_imag_end - p_obs_end)[pm_np])))

            # 3. Closed-loop `tiny_unit` MPC candidate selector (`N_cand=4` valid in-distribution arm perturbations)
            _reset_aloha(phys, task, env_name, seed=seed)
            st_mpc = init_v4_core_state(spec, batch_size=1)
            ql_cmd = d.qpos[0:6].copy().astype(np.float32)
            qr_cmd = d.qpos[8:14].copy().astype(np.float32)
            init_box = d.xpos[b_box].copy()
            hit_s1 = False
            lift_c = best_lift_c = 0
            align_c = best_align_c = 0
            selected_chunk: list[np.ndarray] = []

            for t in range(horizon_25hz):
                qp = d.qpos[0:14].copy().astype(np.float32)
                qv = d.qvel[0:14].copy().astype(np.float32)
                if t % chunk_ticks == 0:
                    # Generate 4 valid candidate action chunks (noisy IK perturbations clipped to jnt_range)
                    # and score them via `tiny_unit` latent rollout `success_logit`
                    n_plan = min(chunk_ticks, horizon_25hz - t)
                    best_score = -1e9
                    best_chunk: list[np.ndarray] = []
                    for c_i in range(4):
                        c_noise = rng_ep.normal(0.0, 0.08 * (c_i > 0), size=(12,)).astype(np.float64)
                        with phys_twin.reset_context():
                            dt_ptr.qpos[:] = d.qpos[:]
                            dt_ptr.qvel[:] = d.qvel[:]
                        ql_c, qr_c = ql_cmd.copy(), qr_cmd.copy()
                        cand_acts = []
                        st_c = st_mpc
                        z_c = jnp.zeros((1, spec.d_model), dtype=jnp.float32)
                        for k_off in range(n_plan):
                            ql_c, qr_c, act_nom = _transfer_controller_step(
                                t + k_off, mt, dt_ptr, b_left=b_left, b_right=b_right,
                                ql_cmd=ql_c, qr_cmd=qr_c,
                                box_obs=dt_ptr.xpos[b_box].copy(), init_box_obs=init_box,
                            )
                            act_c = _apply_arm_drift_clipped(m, act_nom, c_noise)
                            cand_acts.append(act_c)
                            a52_c, am_c, p68_c, pm_c = _pack_aloha_motor_features(
                                act_c, dt_ptr.qpos[0:14].astype(np.float32), dt_ptr.qvel[0:14].astype(np.float32)
                            )
                            z_c, st_c, _ = _step_motor_jit(
                                st_c,
                                jnp.asarray(a52_c),
                                jnp.asarray(am_c),
                                jnp.asarray(p68_c),
                                jnp.asarray(pm_c),
                                jnp.array([0.04], dtype=jnp.float32),
                                jnp.array([False], dtype=jnp.bool_),
                            )
                            _step_aloha_25hz(phys_twin, task_twin, act_c)
                        cand_succ = float(_pred_motor_jit(z_c)["success_logit"][0])
                        if cand_succ > best_score:
                            best_score = cand_succ
                            best_chunk = cand_acts
                    selected_chunk = best_chunk

                act_exec = selected_chunk[t % chunk_ticks]
                for i_dof, dof in enumerate(L_DOFS + R_DOFS):
                    val = act_exec[i_dof if i_dof < 6 else i_dof + 1]
                    lo, hi = m.jnt_range[m.dof_jntid[dof]]
                    if val < lo - 1e-4 or val > hi + 1e-4:
                        wm_joint_limit_violations += 1
                    wm_total_joint_checks += 1

                a52_o, am_o, p68_o, pm_o = _pack_aloha_motor_features(act_exec, qp, qv)
                _, st_mpc, _ = _step_motor_jit(
                    st_mpc,
                    jnp.asarray(a52_o),
                    jnp.asarray(am_o),
                    jnp.asarray(p68_o),
                    jnp.asarray(pm_o),
                    jnp.array([0.0 if t == 0 else 0.04], dtype=jnp.float32),
                    jnp.array([t == 0], dtype=jnp.bool_),
                )
                r_step = _step_aloha_25hz(phys, task, act_exec)
                cf = _get_transfer_contact_flags(phys)
                cur_box = d.xpos[b_box]
                if cf["touch_right"] and cur_box[2] >= 0.015:
                    hit_s1 = True
                if r_step >= 2.0 and cur_box[2] >= 0.14:
                    lift_c += 1
                    best_lift_c = max(best_lift_c, lift_c)
                else:
                    lift_c = 0
                if (
                    r_step >= 2.0
                    and cur_box[2] >= 0.16
                    and float(np.linalg.norm(cur_box - TRANSFER_MEET_TARGET)) <= 0.055
                ):
                    align_c += 1
                    best_align_c = max(best_align_c, align_c)
                else:
                    align_c = 0

            wm_s2_rates.append(best_lift_c >= 15)
            wm_mpc_scores.append(_score_aloha_transfer_episode(hit_s1=hit_s1, best_lift_c=best_lift_c, best_align_c=best_align_c))

        horizons_out[int(h_hb)] = {
            "horizon_hb": int(h_hb),
            "horizon_25hz_ticks": int(chunk_ticks),
            "horizon_sec": round(h_hb * 0.16, 2),
            "oracle_mpc_clean_3stage_score": round(float(np.mean(oracle_scores_clean)), 4),
            "oracle_mpc_0p15rad_drift_3stage_score": round(float(np.mean(oracle_scores_drift)), 4),
            "oracle_mpc_0p15rad_s2_lift_rate": round(float(np.mean(oracle_s2_drift)), 4),
            "oracle_mpc_0p15rad_s3_align_rate": round(float(np.mean(oracle_s3_drift)), 4),
            "oracle_final_box_drift_m": round(float(np.mean(oracle_box_drifts_m)), 4),
            "tiny_unit_latent_transition_l2_drift": round(float(np.mean(wm_latent_l2_drifts)), 6),
            "tiny_unit_latent_transition_cos_sim": round(float(np.mean(wm_latent_cos_sims)), 6),
            "tiny_unit_proprio_rollout_l2_err": round(float(np.mean(wm_prop_l2_errs)), 6),
            "tiny_unit_mpc_3stage_score": round(float(np.mean(wm_mpc_scores)), 4),
            "tiny_unit_mpc_s2_lift_rate": round(float(np.mean(wm_s2_rates)), 4),
            "joint_limit_violation_rate": round(wm_joint_limit_violations / max(1, wm_total_joint_checks), 6),
        }

    return {
        "probe": "probe4_aloha_mpc_horizon",
        "epistemic_status": EPISTEMIC_STATUS,
        "environment": env_name,
        "profile": profile,
        "run_id": run_id,
        "n_episodes": int(n_episodes),
        "mpc_horizons_hb": [int(h) for h in horizons_hb],
        "horizons": horizons_out,
    }


# ---------------------------------------------------------------------------
# Fast `discovery_45m` Local Forward & Dual-Track Streaming Verification
# ---------------------------------------------------------------------------


def probe_discovery_45m_local_check(
    *,
    run_ids: tuple[str, ...] = ("A0_3to1_single_bank", "C5_routed_2bank", "C6_routed_4bank", "B1_sw_gqa"),
    n_steps: int = 16,
    seed: int = 4204,
) -> dict[str, Any]:
    """Run local CPU `discovery_45m` Dual-Track accounting & flat-O(1) streaming latency check."""
    results: dict[str, Any] = {}
    base_key = jax.random.PRNGKey(seed)

    for idx, rid in enumerate(run_ids):
        spec = make_slwm_v4_spec(profile="discovery_45m", run_id=rid)
        params = init_v4_model_params(jax.random.fold_in(base_key, idx), spec)
        state = init_v4_core_state(spec, batch_size=1)
        acct = summarize_v4_accounting(spec, params, state)

        @jax.jit
        def _step_jit(st, pkt):
            return step_v4_core(params, st, pkt, spec, matmul_dtype=jnp.float32)

        pkt = {
            "modality_id": jnp.array([MOD_VIDEO], dtype=jnp.int32),
            "dt_s": jnp.array([0.16], dtype=jnp.float32),
            "valid_mask": jnp.array([1.0], dtype=jnp.float32),
            "reliability": jnp.array([1.0], dtype=jnp.float32),
            "reset_mask": jnp.array([False], dtype=jnp.bool_),
            "spatial_pos": jnp.array([0], dtype=jnp.int32),
            "text_byte": jnp.array([0], dtype=jnp.int32),
            "video_feat": jnp.ones((1, spec.video_patch_dim), dtype=jnp.float32) * 0.1,
            "audio_codes": jnp.zeros((1, spec.audio_codebooks), dtype=jnp.int32),
            "action_feat": jnp.zeros((1, spec.action_dim), dtype=jnp.float32),
            "proprio_feat": jnp.zeros((1, spec.proprio_dim), dtype=jnp.float32),
            "action_mask": jnp.zeros((1, spec.action_dim), dtype=jnp.float32),
            "proprio_mask": jnp.zeros((1, spec.proprio_dim), dtype=jnp.float32),
        }

        # Warmup compile
        z, st, _ = _step_jit(state, pkt)
        jax.block_until_ready(z)
        init_bytes = compute_v4_core_streaming_state_bytes(spec, batch_size=1)["total_core_state_bytes"]

        t0 = time.perf_counter()
        lat_ms = []
        for _ in range(n_steps):
            ts = time.perf_counter()
            z, st, _ = _step_jit(st, pkt)
            jax.block_until_ready(z)
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        final_acct = summarize_v4_accounting(spec, params, st)

        results[rid] = {
            "accounting": acct,
            "n_steps": int(n_steps),
            "steady_step_median_ms_cpu_fp32": round(float(np.median(lat_ms)), 3),
            "steady_step_total_ms": round(float(wall_ms), 2),
            "z_finite": bool(np.all(np.isfinite(np.asarray(z)))),
            "state_bytes_flat_o1": final_acct["core_state_bytes_b1_actual"] == init_bytes,
        }

    return {
        "probe": "discovery_45m_local_forward_and_accounting",
        "epistemic_status": EPISTEMIC_STATUS,
        "configs": results,
    }


def build_dual_track_metadata(profile: str = "tiny_unit") -> dict[str, Any]:
    """Build Dual-Track (`Core Comparison` + `Strict System Cost`) accounting summary (`AGENTS.md §4.1`)."""
    a0 = make_slwm_v4_spec(profile=profile, run_id="A0_3to1_single_bank")
    p_a0 = init_v4_model_params(jax.random.PRNGKey(0), a0)
    s_a0 = init_v4_core_state(a0, batch_size=1)
    acct_a0 = summarize_v4_accounting(a0, p_a0, s_a0)
    return {
        "accounting_modes": ["core_comparison", "strict_system_comparison"],
        "profile_primary": profile,
        "anchor_accounting": acct_a0,
        "frozen_codecs": {
            "wan21_causal_vae_params": FROZEN_CODEC_PARAMS_WAN21,
            "kyutai_mimi_16rvq_params": FROZEN_CODEC_PARAMS_MIMI,
            "total_frozen_codec_params": FROZEN_CODEC_PARAMS_WAN21 + FROZEN_CODEC_PARAMS_MIMI,
            "bidir_codec_state_bytes_bf16": FROZEN_CODEC_STATE_BYTES_BIDIR_BF16,
            "bidir_codec_state_mib_bf16": round(FROZEN_CODEC_STATE_BYTES_BIDIR_BF16 / (1024.0**2), 4),
            "upstream_provenance": {
                "wan21": "apache-2.0 (open video VAE corpus; public eval overlap unknown)",
                "kyutai_mimi": "cc-by-4.0 (Moshi 7M-hr speech/audio; public eval overlap unknown)",
            },
        },
        "colab_cu_spent": 0.0,
    }


def run_all_local_diagnostics(
    *,
    profile: str = "tiny_unit",
    include_discovery_45m: bool = True,
    probe1_n_trials: int = 12,
    probe4_n_episodes: int = 4,
) -> dict[str, Any]:
    """Execute all 4 M3 local diagnostic probes (+ optional `discovery_45m` check) at zero Colab CU."""
    t_start = time.perf_counter()
    p1 = probe_long_horizon_overwrite_recall(profile=profile, n_trials=probe1_n_trials)
    p2 = probe_flow_video_latent_dynamics(profile=profile)
    p3 = probe_multitimescale_bank_specialization(profile=profile)
    p4 = probe_aloha_mpc_horizon(profile=profile, n_episodes=probe4_n_episodes)
    d45 = probe_discovery_45m_local_check() if include_discovery_45m else None

    receipt: dict[str, Any] = {
        "schema_version": "slwm_v4_m3_local_diagnostics_v1",
        "epistemic_status": EPISTEMIC_STATUS,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host_platform": f"{platform.system()} {platform.machine()}",
        "jax_devices": [str(d) for d in jax.devices()],
        "dual_track_accounting": build_dual_track_metadata(profile=profile),
        "probe1_long_horizon_overwrite_recall": p1,
        "probe2_flow_video_latent_dynamics": p2,
        "probe3_multitimescale_bank_specialization": p3,
        "probe4_aloha_mpc_horizon": p4,
        "discovery_45m_local_check": d45,
        "wall_sec": round(time.perf_counter() - t_start, 2),
    }
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="SLWM-v4 Milestone M3 Zero-CU Local CPU/MPS Diagnostics.")
    ap.add_argument("--profile", type=str, default="tiny_unit", choices=["tiny_unit"])
    ap.add_argument("--skip-discovery-45m", action="store_true", help="Skip 45M local forward/accounting check.")
    ap.add_argument("--probe1-trials", type=int, default=12)
    ap.add_argument("--probe4-episodes", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("reports/v4/v4_local_diagnostics_receipt.json"))
    args = ap.parse_args()

    receipt = run_all_local_diagnostics(
        profile=args.profile,
        include_discovery_45m=not args.skip_discovery_45m,
        probe1_n_trials=args.probe1_trials,
        probe4_n_episodes=args.probe4_episodes,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Wrote {args.out} ({receipt['wall_sec']}s, epistemic_status={receipt['epistemic_status']})")


if __name__ == "__main__":
    main()
