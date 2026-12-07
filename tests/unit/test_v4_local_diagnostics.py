"""Unit tests for SLWM-v4 Milestone M3 Zero-CU Local Diagnostics (`scripts/explore/v4_local_diagnostics.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from scripts.explore.v4_local_diagnostics import (
    EPISTEMIC_STATUS,
    build_dual_track_metadata,
    probe_aloha_mpc_horizon,
    probe_flow_video_latent_dynamics,
    probe_long_horizon_overwrite_recall,
    probe_multitimescale_bank_specialization,
    run_all_local_diagnostics,
)


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_probe1_long_horizon_overwrite_recall_smoke() -> None:
    res = probe_long_horizon_overwrite_recall(
        profile="tiny_unit",
        run_ids=("A0_3to1_single_bank", "C5_routed_2bank", "C6_routed_4bank", "C4_rank128", "B1_sw_gqa"),
        horizons=(64, 256, 750),
        n_trials=6,
        seed=4201,
    )
    assert res["epistemic_status"] == EPISTEMIC_STATUS
    assert set(res["horizons_hb"]) == {64, 256, 750}
    for rid in ("A0_3to1_single_bank", "C5_routed_2bank", "C6_routed_4bank", "C4_rank128", "B1_sw_gqa"):
        cfg = res["configs"][rid]
        assert set(cfg["horizons"].keys()) == {64, 256, 750}
        for h in (64, 256, 750):
            h_entry = cfg["horizons"][h]
            assert -1.0001 <= h_entry["retention_cos"] <= 1.0001
            assert 0.0 <= h_entry["linear_probe_overwrite_acc"] <= 1.0
            assert 0.0 <= h_entry["linear_probe_preserved_acc"] <= 1.0
    _assert_all_finite(res)


def test_probe2_flow_video_latent_dynamics_smoke() -> None:
    res = probe_flow_video_latent_dynamics(
        profile="tiny_unit",
        run_ids=("A0_3to1_single_bank", "H1_huber_video_abl", "B1_sw_gqa"),
        n_hb_per_phase=3,
        seed=4202,
    )
    assert res["epistemic_status"] == EPISTEMIC_STATUS
    assert set(res["phase_names"]) == {"static", "linear_motion", "occlusion"}
    for rid in ("A0_3to1_single_bank", "H1_huber_video_abl", "B1_sw_gqa"):
        phases = res["configs"][rid]["phases"]
        assert set(phases.keys()) == {"static", "linear_motion", "occlusion"}
        for ph_name, ph_m in phases.items():
            assert ph_m["z_traj_l2_mean"] >= 0.0
            assert 0.0 <= ph_m["z_traj_cos_div_mean"] <= 2.0001
            assert ph_m["tf_video_patch_l2"] >= 0.0
            assert ph_m["rollout_video_patch_l2"] >= 0.0
    _assert_all_finite(res)


def test_probe3_multitimescale_bank_specialization_smoke() -> None:
    res = probe_multitimescale_bank_specialization(
        profile="tiny_unit",
        run_ids=("C5_routed_2bank", "C6_routed_4bank", "B0_v3_ref"),
        seq_len=32,
        seed=4203,
    )
    assert res["epistemic_status"] == EPISTEMIC_STATUS
    expected_streams = {"text_only", "audio_only", "visual_only", "joint_multimodal"}
    assert set(res["stream_names"]) == expected_streams
    for rid, expected_banks in (("C5_routed_2bank", 2), ("C6_routed_4bank", 4), ("B0_v3_ref", 4)):
        cfg = res["configs"][rid]
        assert cfg["n_banks"] == expected_banks
        assert set(cfg["streams"].keys()) == expected_streams
        for s_name in expected_streams:
            sm = cfg["streams"][s_name]
            assert len(sm["bank_mean_frob"]) == expected_banks
            assert len(sm["bank_slow_band_energy_frac"]) == expected_banks
            assert len(sm["bank_fast_band_energy_frac"]) == expected_banks
            assert 0.0 <= sm["routing_entropy_norm"] <= 1.0001
    _assert_all_finite(res)


def test_probe4_aloha_mpc_horizon_smoke() -> None:
    res = probe_aloha_mpc_horizon(
        profile="tiny_unit",
        run_id="A0_3to1_single_bank",
        horizons_hb=(1, 2, 4, 8, 16),
        n_episodes=1,
        horizon_25hz=80,
        seed_base=1000,
    )
    assert res["epistemic_status"] == EPISTEMIC_STATUS
    assert set(res["mpc_horizons_hb"]) == {1, 2, 4, 8, 16}
    assert set(res["horizons"].keys()) == {1, 2, 4, 8, 16}
    for h in (1, 2, 4, 8, 16):
        entry = res["horizons"][h]
        assert 0.0 <= entry["oracle_mpc_clean_3stage_score"] <= 1.0
        assert 0.0 <= entry["oracle_mpc_0p15rad_drift_3stage_score"] <= 1.0
        assert 0.0 <= entry["tiny_unit_mpc_3stage_score"] <= 1.0
        assert entry["joint_limit_violation_rate"] == 0.0
        assert entry["tiny_unit_latent_transition_l2_drift"] >= 0.0
    _assert_all_finite(res)


def test_dual_track_and_full_json_serialization(tmp_path: Path) -> None:
    dt = build_dual_track_metadata("tiny_unit")
    assert "core_comparison" in dt["accounting_modes"]
    assert "strict_system_comparison" in dt["accounting_modes"]
    assert dt["colab_cu_spent"] == 0.0

    receipt = run_all_local_diagnostics(
        profile="tiny_unit",
        include_discovery_45m=False,
        probe1_n_trials=4,
        probe4_n_episodes=1,
    )
    assert receipt["epistemic_status"] == "exploratory_diagnostic_not_gate_evidence"
    assert set(receipt["probe1_long_horizon_overwrite_recall"]["horizons_hb"]) == {64, 256, 750}
    assert set(receipt["probe4_aloha_mpc_horizon"]["mpc_horizons_hb"]) == {1, 2, 4, 8, 16}
    _assert_all_finite(receipt)

    out_path = tmp_path / "receipt.json"
    serialized = json.dumps(receipt, indent=2)
    out_path.write_text(serialized)
    loaded = json.loads(out_path.read_text())
    assert loaded["epistemic_status"] == "exploratory_diagnostic_not_gate_evidence"
    assert set(loaded["probe1_long_horizon_overwrite_recall"]["configs"]["A0_3to1_single_bank"]["horizons"].keys()) == {
        "64",
        "256",
        "750",
    }
    assert set(loaded["probe4_aloha_mpc_horizon"]["horizons"].keys()) == {"1", "2", "4", "8", "16"}
