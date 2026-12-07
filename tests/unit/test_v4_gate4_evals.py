"""SLWM-v4 Gate 4 Comprehensive CPU Unit Tests (Milestone M2).

Covers all 4 Gate 4 modules using `tiny_unit` (`895,419` core), CPU-safe lightweight extractors,
real MuJoCo ALOHA joint-limit checks, and synthetic `LoadedSparseShard` `.npz` fixtures:
  1. `v3`-to-`v4` `LoadedSparseShard` adapter (`act_idx`, `has_true_action`, `domain_id`).
  2. Frozen-weight `WikiText-103` NLL/PPL & `LAMBADA` accuracy.
  3. Audio codec-decoded `20/50 ms` Impact Onset F1 (vs desync null `p < 0.01`), `FAD`, `CLAP`,
     `ImageBind`, `SynchFormer DeSync`, `RVQ-0` repeat rate (`<= 55%`), Track E `+-6 hb` blind-desync
     separation, and Advisory `A3` within-corpus residual stratification (`<= 8.34 ms` vs `> 8.34 ms`).
  4. `120 s` (`750` HB) strict `O(1)` causal rollout (`<= 1%` VRAM/state growth), `[0-30s, 30-60s, 60-120s]`
     FVD/LPIPS/DINOv2 drift, `> 30 s` Object Permanence Re-ID, `ALOHA-Sim` + `Kendall's tau` +
     `DROID` AUROC + `A2` embodiment stratification.
  5. Exact `COMMIT_ACTIONS` `PolicyCommitGate` calibration & abstention-collapse rejection.
  6. Dual-Track comparator registry, `A2` small-cluster bootstrap (`n_clusters < 10`), `Z_v4`,
     `V4-S3` promotion, `C5`/`C6` retirement margin (`FALSIFIED_DO_NOT_PROMOTE`), and Gate 4 floors.
  7. Showcase manifest `sha256` & `39`-ID exclusion guard, `--gallery-split` (`666` dev vs `666` test),
     `0.0%` joint-limit violation action intervention, causal AV shuffle, and `gate4_eval_receipt.json`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from data.v3_unified_shards import SparseShardBuilder, encode_utf8_bytes
from data.v4_heartbeat_contract import (
    ACTION_SLICES,
    MOD_AUDIO,
    MOD_MOTOR,
    MOD_TEXT,
    MOD_VIDEO,
    PROPRIO_SLICES,
    UNIFIED_ACTION_DIM,
    UNIFIED_PROPRIO_DIM,
    build_interleaved_heartbeat_stream,
)
from evals.v4_gate4_sota_and_stats import (
    assemble_comparator_table,
    audit_corpus_cluster_counts,
    check_protected_non_regression,
    compute_pillar_relative_advantage_pct,
    compute_z_v4_composite,
    evaluate_gate4_floors,
    evaluate_promotion_and_non_regression,
    hierarchical_cluster_bootstrap_ci95,
    ingest_v3_comparator_results,
)
from evals.v4_gate4_text_and_av_eval import (
    _build_stream_batch_from_dict,
    adapt_v3_sparse_shard_to_v4_batches,
    compute_rvq0_adjacent_repeat_rate,
    evaluate_av_sync,
    evaluate_text_and_av,
    stratify_av_sync_within_corpus,
)
from evals.v4_gate4_video_and_robotics_eval import (
    evaluate_aloha_closed_loop,
    evaluate_droid_success_prediction,
    evaluate_policy_commit_gate,
    evaluate_video_and_robotics,
    run_2min_causal_rollout_eval,
)
from models.v4 import init_v4_model_params, make_slwm_v4_spec
from models.v4.heads import COMMIT_ACTIONS
from scripts.eval.v4_gate4_showcase_and_suite import (
    DEFAULT_EXCLUSION_MANIFEST,
    DEFAULT_SHOWCASE_MANIFEST,
    REQUIRED_SIDE_BY_SIDE_COLUMNS,
    filter_manifest_for_gallery_split,
    load_and_verify_showcase_manifest,
    make_synthetic_showcase_episode,
    reject_excluded_episode_ids,
    run_av_condition_shuffling_check,
    run_generative_head_non_inferiority_gate,
    run_master_gate4_suite,
    run_robotics_action_intervention_check,
)


def _tiny_model(run_id: str = "A0_3to1_single_bank", seed: int = 0) -> dict:
    spec = make_slwm_v4_spec("tiny_unit", run_id=run_id)
    params = init_v4_model_params(jax.random.PRNGKey(seed), spec)
    return {"params": params, "spec": spec, "run_id": run_id}


def _make_v3_text_shard(path: Path, texts: list[str], domain_name: str = "wikitext_103") -> Path:
    b = SparseShardBuilder("test_v3_text", "val")
    for txt in texts:
        tb = encode_utf8_bytes(txt, bos=-1, eos=-1)
        n = len(tb)
        b.add_episode(
            modality_id=np.full((n,), MOD_TEXT, dtype=np.uint8),
            dt_s=np.full((n,), 0.02, dtype=np.float16),
            domain_name=domain_name,
            text_byte=tb,
        )
    b.save(path)
    return path


def _make_v3_multimodal_shard(path: Path) -> Path:
    rng = np.random.default_rng(7)
    b = SparseShardBuilder("test_v3_mm", "val")
    for ep in range(2):
        # 4 motor + 2 audio + 15 video + 4 text = 25 ticks
        mods = np.array([MOD_MOTOR] * 4 + [MOD_AUDIO] * 2 + [MOD_VIDEO] * 15 + [MOD_TEXT] * 4, dtype=np.uint8)
        dts = np.array([0.04] * 4 + [0.0, 0.04] + [0.0] * 15 + [0.0] * 4, dtype=np.float16)
        dts[0] = 0.0
        sp = np.zeros((25,), dtype=np.uint8)
        sp[6:21] = np.arange(15, dtype=np.uint8)
        tb = np.full((25,), 256, dtype=np.uint16)
        tb[21:25] = np.frombuffer(b"test", dtype=np.uint8).astype(np.uint16)
        ha = np.zeros((25,), dtype=np.uint8)
        ha[0:4] = 1 if ep == 0 else 0  # Test both has_true_action=1 and 0!
        b.add_episode(
            modality_id=mods,
            dt_s=dts,
            domain_name="lerobot_aloha_sim",
            text_byte=tb,
            spatial_pos=sp,
            video_feat=rng.normal(0.0, 0.3, size=(15, 1024)).astype(np.float16),
            audio_codes=rng.integers(0, 2048, size=(2, 32), dtype=np.uint16),
            proprio_feat=rng.normal(0.0, 0.5, size=(4, 16)).astype(np.float16),
            action_feat=rng.normal(0.0, 0.5, size=(4, 14)).astype(np.float16),
            has_true_action=ha,
        )
    b.save(path)
    return path


def _make_av_sync_episodes(n_eps: int = 8, n_hb: int = 24) -> list[dict]:
    rng = np.random.default_rng(2026)
    eps = []
    for ei in range(n_eps):
        vid = np.zeros((n_hb, 15, 1024), dtype=np.float32)
        aud = np.zeros((2 * n_hb, 16), dtype=np.int32)
        # Smooth RVQ-0 background (consecutive diffs ~20 < 128 -> zero spurious repeats AND zero false transients)
        for t in range(2 * n_hb):
            aud[t, 0] = 200 + ((t * 23 + ei * 11) % 100)
            aud[t, 1:] = rng.integers(50, 200, size=(15,), dtype=np.int32)
        # Place sharp synchronized impacts at non-periodic heartbeats (avoids 6-HB shift aliasing)
        for h_imp in (4, 13, 20):
            if h_imp < n_hb:
                vid[h_imp] = rng.normal(3.0, 0.2, size=(15, 1024)).astype(np.float32)
                aud[2 * h_imp + 1, 0] = 1800
                aud[2 * h_imp + 1, 1:] = rng.integers(900, 1900, size=(15,), dtype=np.int32)

        # Near-aligned predicted codes (matches onset timing with slight acoustic variation)
        pred_aud = aud.copy()
        pred_aud[:, 1:] = (pred_aud[:, 1:] + 3) % 2048
        eps.append(
            {
                "episode_id": f"ep_{ei:03d}",
                "corpus": "holoassist_and_greatesthits_av" if ei < 4 else "vggsound_full_sync",
                "cluster_key": f"holo::S{ei}" if ei < 4 else f"yt::vid{ei}",
                "resampling_residual_ms": (3.2 if ei % 2 == 0 else 14.5) if ei < 4 else 0.0,
                "video_groups": vid,
                "audio_codes": aud,
                "pred_audio_codes": pred_aud,
            }
        )
    return eps


# ---------------------------------------------------------------------------
# 1. v3-to-v4 Adapter + Text/AV Eval + A3 Stratification
# ---------------------------------------------------------------------------


def test_v3_to_v4_sparse_shard_adapter_and_frozen_text_eval(tmp_path: Path) -> None:
    mm_shard = _make_v3_multimodal_shard(tmp_path / "mm_v3.npz")
    batches, meta = adapt_v3_sparse_shard_to_v4_batches(mm_shard, seq_len=32, batch_size=2)
    assert len(batches) == 1
    b = batches[0]
    assert b["video_feat"].shape == (32, 2, 1024)
    assert b["audio_codes"].shape == (32, 2, 16)
    assert b["action_feat"].shape == (32, 2, UNIFIED_ACTION_DIM)
    assert b["proprio_feat"].shape == (32, 2, UNIFIED_PROPRIO_DIM)
    assert b["action_mask"].shape == (32, 2, UNIFIED_ACTION_DIM)
    # Ep 0 has `has_true_action=1` -> 14 active ALOHA DoFs; Ep 1 has `has_true_action=0` -> 0 active action mask!
    assert float(np.sum(b["action_mask"][0, 0])) == 14.0
    assert float(np.sum(b["action_mask"][0, 1])) == 0.0
    assert float(np.sum(b["proprio_mask"][0, 1])) == 14.0
    assert meta["unique_domain_ids"] == [18]

    wt_shard = _make_v3_text_shard(tmp_path / "wt103.npz", ["The world model predicts physical signals across modalities. " * 3], "wikitext_103")
    lam_shard = _make_v3_text_shard(tmp_path / "lambada.npz", ["Alice opened the heavy wooden door", "The ball bounced on the floor"], "lambada")

    mdl = _tiny_model()
    params_before = jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), mdl["params"])

    res = evaluate_text_and_av(
        mdl,
        {
            "wikitext103": wt_shard,
            "lambada": lam_shard,
            "av_sync": _make_av_sync_episodes(n_eps=8, n_hb=24),
        },
        feature_backend="lightweight",
    )
    # Weights must remain strictly frozen
    for p_b, p_a in zip(jax.tree_util.tree_leaves(params_before), jax.tree_util.tree_leaves(mdl["params"])):
        assert np.array_equal(p_b, np.asarray(p_a))

    assert np.isfinite(res["wikitext103"]["nll"]) and np.isfinite(res["wikitext103"]["ppl"])
    assert 0.0 <= res["lambada"]["acc"] <= 1.0 and res["lambada"]["evaluated_passages"] == 2
    av = res["av_sync"]
    assert av["onset_f1_20ms"] > av["desync_null_onset_f1_20ms"]
    assert av["onset_f1_20ms_vs_desync_null_p"] < 0.01
    assert av["onset_f1_50ms_vs_desync_null_p"] < 0.01
    assert av["rvq0_adjacent_repeat_rate"] <= 0.55
    assert av["rvq0_repeat_floor_pass"] is True
    assert np.isfinite(av["fad"]) and np.isfinite(av["clap_score"]) and np.isfinite(av["imagebind_score"])
    # Explicit separation of SynchFormer DeSync vs Track E +-6 hb blind desync
    te = res["track_e_blind_desync"]
    assert te["distinct_from_synchformer_desync"] is True
    assert te["shift_heartbeats"] == 6 and te["shift_sec"] == 0.96
    assert te["zero_wraparound_seam"] is True and te["text_stripped"] is True

    # Real model inference path in evaluate_av_sync (no pre-populated pred_audio_codes)
    raw_av_eps = [
        {"episode_id": ep["episode_id"], "corpus": ep["corpus"], "cluster_key": ep["cluster_key"], "video_groups": ep["video_groups"], "audio_codes": ep["audio_codes"]}
        for ep in _make_av_sync_episodes(n_eps=2, n_hb=12)
    ]
    av_real_inf = evaluate_av_sync(mdl, raw_av_eps, feature_backend="lightweight")
    assert av_real_inf["n_episodes"] == 2
    assert np.isfinite(av_real_inf["fad"]) and np.isfinite(av_real_inf["synchformer_desync_sec"])


def test_a3_within_corpus_residual_stratification_never_pools_across_corpora() -> None:
    records = [
        {"corpus": "HoloAssist", "resampling_residual_ms": 2.1, "synchformer_desync_sec": 0.04, "onset_f1_20ms": 0.80, "onset_f1_50ms": 0.88},
        {"corpus": "HoloAssist", "resampling_residual_ms": 7.9, "synchformer_desync_sec": 0.06, "onset_f1_20ms": 0.76, "onset_f1_50ms": 0.85},
        {"corpus": "HoloAssist", "resampling_residual_ms": 15.2, "synchformer_desync_sec": 0.09, "onset_f1_20ms": 0.70, "onset_f1_50ms": 0.82},
        {"corpus": "EPIC-100", "resampling_residual_ms": 4.0, "synchformer_desync_sec": 0.05, "onset_f1_20ms": 0.74, "onset_f1_50ms": 0.84},
        {"corpus": "EPIC-100", "resampling_residual_ms": 6.5, "synchformer_desync_sec": 0.07, "onset_f1_20ms": 0.71, "onset_f1_50ms": 0.81},
        {"corpus": "VGGSound", "resampling_residual_ms": 0.0, "synchformer_desync_sec": 0.02, "onset_f1_20ms": 0.85, "onset_f1_50ms": 0.92},
    ]
    strat = stratify_av_sync_within_corpus(records)
    assert strat["pooling_across_corpora_forbidden"] is True
    by_c = strat["by_corpus"]
    assert set(by_c.keys()) == {"EPIC-100", "HoloAssist", "VGGSound"}
    assert by_c["HoloAssist"]["stratification_mode"] == "within_corpus_8p34ms_threshold"
    assert by_c["HoloAssist"]["bins"]["le_8.34ms"]["n_episodes"] == 2
    assert by_c["HoloAssist"]["bins"]["gt_8.34ms"]["n_episodes"] == 1
    assert by_c["EPIC-100"]["stratification_mode"] == "within_corpus_median_split"
    assert by_c["VGGSound"]["stratification_mode"] == "timestamp_locked_0ms"
    assert by_c["VGGSound"]["bins"]["0.000ms_timestamp_locked"]["n_episodes"] == 1


# ---------------------------------------------------------------------------
# 2. 2-Min (750-HB) O(1) Rollout, Robotics, A2 Stratification & PolicyCommitGate
# ---------------------------------------------------------------------------


def test_2min_750hb_o1_rollout_robotics_and_policy_commit_gate() -> None:
    mdl = _tiny_model()
    rng = np.random.default_rng(11)
    vid_750 = rng.normal(0.0, 0.3, size=(750, 15, 1024)).astype(np.float32)
    r2m = run_2min_causal_rollout_eval(
        mdl,
        [{"episode_id": "long_ep0", "video_groups": vid_750}],
        n_heartbeats=750,
        prompt_heartbeats=75,
        feature_backend="lightweight",
        b1_sw_gqa_reid_baseline=0.10,
    )
    assert r2m["n_heartbeats"] == 750
    assert r2m["duration_sec"] == 120.0
    assert r2m["state_bytes_flat_o1"] is True
    assert r2m["vram_growth_le_1pct_pass"] is True
    assert set(r2m["horizon_metrics"].keys()) == {"0_30s", "30_60s", "60_120s"}
    assert r2m["reid_beats_b1_sw_gqa"] is True

    # Real MuJoCo closed-loop evaluation (fast smoke with N=2) + N=32 precomputed contract check
    alo_real = evaluate_aloha_closed_loop(mdl, env_names=("AlohaTransferCube-v0",), n_episodes=2, horizon_25hz=20)
    assert "AlohaTransferCube-v0" in alo_real["environments"]
    alo_32 = evaluate_aloha_closed_loop(
        mdl,
        precomputed_rollouts={
            "AlohaTransferCube-v0": {"stage2_sustained_midair_lift_0p6s_rate": 0.75, "stage3_sustained_goal_align_0p6s_rate": 0.65},
            "AlohaInsertion-v0": {"stage2_sustained_midair_lift_0p6s_rate": 0.625, "stage3_sustained_goal_align_0p6s_rate": 0.50},
        },
        b1_sw_gqa_stage2=0.45,
    )
    assert alo_32["stage2_ge_50pct_pass"] is True and alo_32["stage2_beats_b1_sw_gqa"] is True

    # PolicyCommitGate: calibrated healthy vs abstention collapse
    assert COMMIT_ACTIONS == ("SPEAK_TEXT", "EMIT_AUDIO", "GENERATE_VIDEO", "ACT_MOTOR", "ABSTAIN_SILENCE")
    healthy_items = []
    for i, act_name in enumerate(COMMIT_ACTIONS[:4]):
        for j in range(4):
            probs = np.full((5,), 0.01, dtype=np.float32)
            probs[i] = 0.96
            healthy_items.append(
                {
                    "policy_probs": probs,
                    "target_action": act_name,
                    "is_ood_or_desync": False,
                    "forced_decode_correct": 1.0,
                }
            )
    for j in range(6):
        probs = np.full((5,), 0.01, dtype=np.float32)
        probs[4] = 0.96
        healthy_items.append({"policy_probs": probs, "target_action": "ABSTAIN_SILENCE", "is_ood_or_desync": True})

    pol_ok = evaluate_policy_commit_gate(mdl, healthy_items)
    assert pol_ok["ece_lt_0p05_pass"] is True
    assert pol_ok["clean_acc_ge_85pct_forced_pass"] is True
    assert pol_ok["clean_abstention_le_10pct_pass"] is True
    assert pol_ok["ood_abstention_ge_70pct_pass"] is True
    assert pol_ok["all_5_actions_exercised"] is True

    # Abstention collapse must fail clean abstention & clean accuracy gates!
    collapsed_items = []
    for item in healthy_items:
        c_item = dict(item)
        c_item["policy_probs"] = np.array([0.01, 0.01, 0.01, 0.01, 0.96], dtype=np.float32)
        collapsed_items.append(c_item)
    pol_bad = evaluate_policy_commit_gate(mdl, collapsed_items)
    assert pol_bad["clean_abstention_le_10pct_pass"] is False
    assert pol_bad["clean_acc_ge_85pct_forced_pass"] is False

    # Full evaluate_video_and_robotics integration (DROID AUROC + Kendall's tau + A2 embodiment)
    droid_eps = []
    for i in range(12):
        droid_eps.append(
            {
                "episode_success": 1 if i < 6 else 0,
                "cluster_key": f"droid::bldg_{i % 6}",
                "pred_success_logit": (2.0 if i < 6 else -2.0) + 0.05 * i,
            }
        )
    emb_recs = [
        {"embodiment": "ALOHA-Sim", "cluster_key": "a0", "action_huber": 0.05, "success_score": 0.8},
        {"embodiment": "DROID", "cluster_key": "d0", "action_huber": 0.12, "success_score": 0.7},
        {"embodiment": "Unitree G1/H1", "cluster_key": "g0", "action_huber": 0.09, "success_score": 0.75},
    ]
    vr_res = evaluate_video_and_robotics(
        mdl,
        {
            "rollout_2min": {"episodes": [{"episode_id": "ep_short", "video_groups": vid_750[:60]}], "n_heartbeats": 60, "prompt_heartbeats": 10},
            "aloha_sim": {"precomputed_rollouts": alo_32["environments"], "b1_sw_gqa_stage2": 0.45},
            "droid": droid_eps,
            "trajectory_ranking": {"predicted_scores": [0.1, 0.3, 0.6, 0.9], "simulator_returns": [0.05, 0.35, 0.55, 0.95]},
            "embodiment_records": emb_recs,
            "policy_commit_gate": healthy_items,
        },
        feature_backend="lightweight",
    )
    assert vr_res["droid"]["auroc_ge_0p75_pass"] is True
    assert vr_res["trajectory_ranking"]["tau_ge_0p70_pass"] is True
    assert set(vr_res["a2_embodiment_stratification"].keys()) == {"ALOHA-Sim", "DROID", "Unitree G1/H1"}
    assert vr_res["a2_embodiment_stratification"]["ALOHA-Sim"]["small_cluster_warning"] is True

    # Real batch inference paths (without precomputed shortcuts) for PolicyCommitGate & DROID
    rng_b = np.random.default_rng(77)
    st_sample = build_interleaved_heartbeat_stream(
        video_groups=rng_b.normal(0.0, 0.3, size=(2, 15, 1024)).astype(np.float16),
        audio_codes=rng_b.integers(0, 2048, size=(4, 16), dtype=np.int16),
        action_seq=rng_b.normal(0.0, 0.2, size=(8, UNIFIED_ACTION_DIM)).astype(np.float32),
        proprio_seq=rng_b.normal(0.0, 0.2, size=(8, UNIFIED_PROPRIO_DIM)).astype(np.float32),
    )
    batch_sample = _build_stream_batch_from_dict(st_sample, mdl["spec"])
    pol_real = evaluate_policy_commit_gate(
        mdl,
        [
            {"batch": batch_sample, "target_action": "EMIT_AUDIO", "is_ood_or_desync": False},
            {"batch": batch_sample, "target_action": "ABSTAIN_SILENCE", "is_ood_or_desync": True},
        ],
    )
    assert pol_real["n_total"] == 2 and np.isfinite(pol_real["ece"])

    droid_real = evaluate_droid_success_prediction(
        mdl,
        [
            {"batch": batch_sample, "episode_success": 1, "cluster_key": "droid::b0"},
            {"batch": batch_sample, "episode_success": 0, "cluster_key": "droid::b1"},
        ],
    )
    assert droid_real["n_episodes"] == 2 and np.isfinite(droid_real["auroc"])


# ---------------------------------------------------------------------------
# 3. Dual-Track SOTA, A2 Small-Cluster Bootstrap, Z_v4 & Retirement Margin
# ---------------------------------------------------------------------------


def test_sota_registry_a2_cluster_flags_zv4_and_retirement_gates() -> None:
    # A2 small-cluster flagging: EPIC-100 (2/3) and HoloAssist (8/3) MUST trigger warnings!
    epic_ci = hierarchical_cluster_bootstrap_ci95(
        {0: {"P11": [0.7, 0.72], "P19": [0.68, 0.71], "P34": [0.73, 0.75]}},
        corpus_name="EPIC-100",
    )
    assert epic_ci["n_clusters"] == 3 and epic_ci["small_cluster_warning"] is True
    assert epic_ci["standalone_significance_allowed"] is False

    cl_audit = audit_corpus_cluster_counts(
        {"EPIC-100": {"dev": 2, "test": 3}, "HoloAssist": {"dev": 8, "test": 3}, "VGGSound": {"dev": 1022, "test": 971}}
    )
    assert cl_audit["has_small_cluster_warnings"] is True
    assert len(cl_audit["flagged_small_clusters"]) == 4

    # Dual-Track SOTA comparator registry (dynamic profile accounting + v3 ingestion)
    table_150 = assemble_comparator_table({"A0_3to1_single_bank": {"metrics": {"wt103_nll": 2.5}}}, profile="confirmation_150m")
    assert table_150["A0_3to1_single_bank"]["core_params"] > 100_000_000
    assert table_150["A0_3to1_single_bank"]["edge_plus_heads_params"] != 39_229_568

    table = assemble_comparator_table({"A0_3to1_single_bank": {"metrics": {"wt103_nll": 2.5}}})
    for req in ("MMAudio (157M)", "SynchFormer", "CLAP", "ImageBind", "Trivial Copy/Retrieval Baseline", "A0_3to1_single_bank", "B1_sw_gqa", "B0_v3_ref"):
        assert req in table
        assert "strict_system_total_params" in table[req] and "provenance" in table[req]
    v3_ing = ingest_v3_comparator_results({"backbone": "slwm_v3_routed", "seed": 42, "trainable_core_params": 45_000_000, "core_streaming_state_bytes_b1": 2_000_000})
    assert v3_ing["source_schema"] == "slwm_v3_receipt"

    # Bounded synchformer_desync_sec relative advantage when baseline is 0.0 s (must not blow up by 1e6!)
    adv_zero = compute_pillar_relative_advantage_pct({"synchformer_desync_sec": 0.16}, {"synchformer_desync_sec": 0.0})
    assert abs(adv_zero["Z_sync"]) <= 200.0

    # Protected non-regression explicit FAIL + NaN rejection
    nr_bad = check_protected_non_regression({"wt103_nll": 2.60, "aloha_stage2": 0.50}, {"wt103_nll": 2.40, "aloha_stage2": 0.60})
    assert nr_bad["all_protected_floors_pass"] is False
    nr_nan = check_protected_non_regression({"wt103_nll": float("nan")}, {"wt103_nll": 2.40})
    assert nr_nan["all_protected_floors_pass"] is False

    # Z_v4 & C5 retirement margin failure (`FALSIFIED_DO_NOT_PROMOTE`) vs winning promotion (`PASS`)
    base_m = {
        "synchformer_desync_sec": 0.12,
        "onset_f1_20ms": 0.65,
        "onset_f1_20ms_vs_desync_null_p": 0.001,
        "onset_f1_50ms_vs_desync_null_p": 0.001,
        "fad": 4.0,
        "rvq0_adjacent_repeat_rate": 0.35,
        "beats_h1_huber": True,
        "fvd_60_120s": 120.0,
        "dinov2_drift_60_120s": 0.25,
        "reid_gt30s": 0.70,
        "vram_growth_pct_10s_to_120s": 0.0,
        "mean_ms_per_heartbeat": 44.0,
        "aloha_stage2": 0.60,
        "aloha_stage3": 0.50,
        "kendall_tau": 0.78,
        "droid_auroc": 0.80,
        "wt103_nll": 2.40,
        "lambada_acc": 0.55,
        "all_5_actions_exercised": True,
        "policy_ece": 0.03,
        "policy_clean_accuracy_ratio": 0.90,
        "policy_clean_abstention_rate": 0.04,
        "policy_ood_desync_abstention_rate": 0.82,
    }
    b1_m = {**base_m, "reid_gt30s": 0.55, "aloha_stage2": 0.48}
    b0_m = {**base_m, "wt103_nll": 2.45}

    # Weak C5 failing >= +2% on >= 2/4 pillars -> FALSIFIED_DO_NOT_PROMOTE!
    c5_weak = {**base_m, "onset_f1_20ms": 0.651}
    res_fail = evaluate_promotion_and_non_regression(
        candidate_id="C5_routed_2bank",
        parent_id="A0_3to1_single_bank",
        runs_metrics={"A0_3to1_single_bank": base_m, "B1_sw_gqa": b1_m, "B0_v3_ref": b0_m, "C5_routed_2bank": c5_weak},
    )
    assert res_fail["retirement_margin_audit"]["retire_routed_memory"] is True
    assert res_fail["promotion_verdict"] == "FALSIFIED_DO_NOT_PROMOTE"

    # Strong C5 winning decisively on >= 2/4 pillars with zero regression -> PASS!
    c5_strong = {
        **base_m,
        "synchformer_desync_sec": 0.08,
        "onset_f1_20ms": 0.78,
        "fad": 2.9,
        "fvd_60_120s": 90.0,
        "reid_gt30s": 0.85,
        "aloha_stage2": 0.72,
        "aloha_stage3": 0.64,
    }
    res_pass = evaluate_promotion_and_non_regression(
        candidate_id="C5_routed_2bank",
        parent_id="A0_3to1_single_bank",
        runs_metrics={"A0_3to1_single_bank": base_m, "B1_sw_gqa": b1_m, "B0_v3_ref": b0_m, "C5_routed_2bank": c5_strong},
    )
    assert res_pass["promotion_verdict"] == "PASS"

    # V4-S4 CI exclusion check: pillar_ci_lows <= 0 MUST falsify/retire C5 even if point estimate beats!
    res_s4_ci_fail = evaluate_promotion_and_non_regression(
        candidate_id="C5_routed_2bank",
        parent_id="A0_3to1_single_bank",
        runs_metrics={"A0_3to1_single_bank": base_m, "B1_sw_gqa": b1_m, "B0_v3_ref": b0_m, "C5_routed_2bank": c5_strong},
        is_v4_s4=True,
        pillar_ci_lows={
            "B1_sw_gqa": {"Z_sync": -0.5, "Z_2min": -0.2, "Z_rob": -0.1, "Z_lang": -0.3},
        },
    )
    assert res_s4_ci_fail["retirement_margin_audit"]["retire_routed_memory"] is True
    assert res_s4_ci_fail["promotion_verdict"] == "FALSIFIED_DO_NOT_PROMOTE"

    # Missing mandatory Gate 4 floor MUST fail closed!
    floors_missing = evaluate_gate4_floors({"aloha_stage2": 0.75}, b1_metrics=b1_m)
    assert floors_missing["all_gate4_floors_pass"] is False


# ---------------------------------------------------------------------------
# 4. Showcase Manifest, Exclusion Guard, Split Filtering & Master Suite
# ---------------------------------------------------------------------------


def test_showcase_manifest_guards_interventions_and_master_suite(tmp_path: Path) -> None:
    manifest = load_and_verify_showcase_manifest(DEFAULT_SHOWCASE_MANIFEST, exclusion_manifest_path=DEFAULT_EXCLUSION_MANIFEST)
    dev_f = filter_manifest_for_gallery_split(manifest, "dev")
    test_f = filter_manifest_for_gallery_split(manifest, "sealed_test")
    assert dev_f["n_selected_episode_ids"] == 666
    assert test_f["n_selected_episode_ids"] == 666
    assert set(dev_f["all_episode_ids"]).isdisjoint(set(test_f["all_episode_ids"]))
    assert dev_f["aloha_seeds"]["transfer_cube"][0] == 3000 and dev_f["aloha_seeds"]["transfer_cube"][-1] == 3031
    assert test_f["aloha_seeds"]["transfer_cube"][0] == 4000 and test_f["aloha_seeds"]["transfer_cube"][-1] == 4031
    assert dev_f["aloha_seeds"]["continuous_2min"] == [3500, 3501, 3502]
    assert test_f["aloha_seeds"]["continuous_2min"] == [4500, 4501, 4502]

    # Tampered SHA-256 MUST fail!
    bad_m = copy.deepcopy(manifest)
    bad_m["manifest_sha256"] = "0" * 64
    bad_p = tmp_path / "bad_manifest.json"
    bad_p.write_text(json.dumps(bad_m))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_showcase_manifest(bad_p)

    # Any of the 39 excluded IDs MUST be rejected!
    with pytest.raises(ValueError, match="excluded"):
        reject_excluded_episode_ids(["gh_2015-09-26-21-06-21-1", "ac_9073"], manifest["excluded_eval_episode_ids_checked"])

    # Causal AV shuffle + in-distribution robotics action intervention (0.0% joint-limit violation!)
    mdl = _tiny_model()
    av_shuf = run_av_condition_shuffling_check(mdl, _make_av_sync_episodes(n_eps=4, n_hb=20))
    assert av_shuf["causal_conditioning_verified"] is True
    assert av_shuf["zero_wraparound_seam"] is True and av_shuf["text_stripped"] is True

    rob_int = run_robotics_action_intervention_check(mdl, n_episodes=2, n_heartbeats=3)
    assert rob_int["zero_joint_limit_violation_pass"] is True
    assert rob_int["joint_limit_violation_rate"] == 0.0
    assert rob_int["causal_action_controllability_verified"] is True

    non_inf = run_generative_head_non_inferiority_gate(
        {"aloha_stage2": 0.70, "aloha_stage3": 0.60, "reid_gt30s": 0.80, "policy_ece": 0.03},
        {"aloha_stage2": 0.70, "aloha_stage3": 0.60, "reid_gt30s": 0.80, "policy_ece": 0.03},
    )
    assert non_inf["generative_head_non_inferiority_pass"] is True

    # End-to-end master suite execution emitting showcase_index.json, HTML, MD & gate4_eval_receipt.json
    wt_shard = _make_v3_text_shard(tmp_path / "wt_suite.npz", ["Physical world modeling aligns video and sound. " * 3])
    showcase_eps = {
        "track_a_greatesthits": [
            make_synthetic_showcase_episode(eid, 0.5 + 0.02 * i, ranking_metric="onset_f1_20ms")
            for i, eid in enumerate(dev_f["pools"]["track_a_greatesthits"][:10])
        ]
    }
    out_showcase = tmp_path / "inference_showcase"
    out_receipt = tmp_path / "reports/v4/gate4_eval_receipt.json"
    receipt = run_master_gate4_suite(
        mdl,
        gallery_split="dev",
        dataset_provider={"wikitext103": wt_shard, "av_sync": _make_av_sync_episodes(n_eps=4, n_hb=20)},
        showcase_episodes_by_track=showcase_eps,
        showcase_out_dir=out_showcase,
        receipt_out_path=out_receipt,
        feature_backend="lightweight",
    )
    assert out_receipt.is_file()
    idx_p = Path(receipt["showcase_gallery"]["showcase_index_path"])
    assert idx_p.is_file()
    assert Path(receipt["showcase_gallery"]["showcase_markdown_path"]).is_file()
    assert Path(receipt["showcase_gallery"]["showcase_html_path"]).is_file()
    idx_doc = json.loads(idx_p.read_text())
    assert idx_doc["fixed_decoding_seed"] == 4201 and idx_doc["samples_per_episode"] == 1
    assert idx_doc["best_of_n_regeneration_forbidden"] is True
    assert tuple(idx_doc["required_side_by_side_columns"]) == REQUIRED_SIDE_BY_SIDE_COLUMNS
    assert set(idx_doc["tracks"]["track_a_greatesthits"]["selected_quantiles"].keys()) == {
        "P05_failure",
        "P25",
        "P50_median",
        "P75",
        "P95_best",
    }
