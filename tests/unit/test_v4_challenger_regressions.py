"""Adversarial regression tests for SLWM-v4 Pre-M1, M1, and M2 edge/contract/leakage bugs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from unittest import mock

import jax
import numpy as np
import pytest

from evals.v4_gate4_sota_and_stats import (
    check_protected_non_regression,
    evaluate_promotion_and_non_regression,
)
from models.v4.model import init_v4_model_params
from models.v4.spec import make_slwm_v4_spec
from scripts.eval.v4_gate4_showcase_and_suite import (
    build_showcase_gallery_artifacts,
    filter_manifest_for_gallery_split,
    load_and_verify_showcase_manifest,
    make_synthetic_showcase_episode,
    run_master_gate4_suite,
)
from scripts.train import v3_colab_any2any_launcher as v3l
from scripts.train import v4_colab_s3_launcher as m1


def test_m1_hf_token_redacted_in_detached_polling_stdout_and_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: HF_TOKEN in remote stdout/stderr must never leak to stdout or _launcher_logs."""
    secret = "hf_REGRESSION_TEST_TOKEN_SECRET_12345"
    ckpt_root = tmp_path / "ckpts"
    ledger_p = tmp_path / "ledger.json"

    def _exec_short(session_name: str, py_code: str, *, cfg_path: Path, timeout: int = 90):
        if "V4_S3_PREP_OK" in py_code:
            return subprocess.CompletedProcess([], 0, stdout="V4_S3_PREP_OK 0.4.30 [CpuDevice(id=0)]\n", stderr="")
        if "DETACHED_LAUNCH_OK" in py_code:
            return subprocess.CompletedProcess([], 0, stdout="DETACHED_LAUNCH_OK 111\n", stderr="")
        if "POLL_JSON_BEGIN" in py_code:
            chunk = f"[TRAIN] Traceback Error: bearer={secret}\n"
            payload = {"off": len(chunk), "rc": 1, "alive": False, "chunk": chunk}
            return subprocess.CompletedProcess(
                [], 0, stdout="POLL_JSON_BEGIN" + json.dumps(payload) + "POLL_JSON_END\n", stderr=""
            )
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    with (
        mock.patch.dict(os.environ, {"HF_TOKEN": secret}),
        mock.patch.object(
            m1, "query_colab_usage", return_value={"balance_cu": 200.0, "usage_rate_cu_hr": 0.0, "active_assignments": 0}
        ),
        mock.patch.object(m1, "allocate_colab_session_safe", return_value="a100"),
        mock.patch.object(m1, "run_colab", return_value=subprocess.CompletedProcess([], 0, "", "")),
        mock.patch.object(m1, "_exec_short_py", side_effect=_exec_short),
        mock.patch.object(v3l, "_exec_short_py", side_effect=_exec_short),
        mock.patch.object(v3l, "run_colab", return_value=subprocess.CompletedProcess([], 0, "", "")),
        mock.patch.object(v3l.time, "sleep", return_value=None),
        mock.patch.object(
            m1,
            "_download_run_artifacts",
            return_value={"chosen_ckpt": None, "hashes": {"ckpt_sha256": None, "opt_sha256": None, "meta_sha256": None}},
        ),
        mock.patch.object(m1, "verified_stop_session", return_value=True),
    ):
        m1.main(
            [
                "--stage",
                "custom",
                "--run-ids",
                "A0_3to1_single_bank",
                "--checkpoint-root",
                str(ckpt_root),
                "--ledger-path",
                str(ledger_p),
                "--poll-interval-s",
                "0.01",
            ]
        )

    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    for log_p in (ckpt_root / "_launcher_logs").glob("*.log"):
        assert secret not in log_p.read_text(encoding="utf-8")
    assert secret not in ledger_p.read_text(encoding="utf-8")


def test_m1_corrupted_opt_npz_rejected_by_validate_ckpt_triplet(tmp_path: Path) -> None:
    """Regression: non-empty corrupted ckpt_latest_opt.npz must not pass validate_ckpt_triplet."""
    run_dir = tmp_path / "A0_3to1_single_bank"
    run_dir.mkdir()
    ch, tot_steps, _ = m1.compute_v4_train_config_hash(
        scale="tiny_unit",
        run_id="A0_3to1_single_bank",
        seed=42,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        target_packets=128,
        max_steps=0,
        peak_lr=1e-3,
    )
    np.savez(run_dir / "ckpt_latest.npz", w=np.zeros((2,), dtype=np.float32))
    (run_dir / "ckpt_latest_opt.npz").write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE")
    (run_dir / "ckpt_latest.json").write_text(
        json.dumps({"step": 1, "config_hash": ch, "rng_loop": [0, 1], "loader_state": {}})
    )

    assert m1.validate_ckpt_triplet(run_dir / "ckpt_latest.npz", expected_config_hash=ch) is None
    st = m1.inspect_local_run_state(
        run_dir,
        run_id="A0_3to1_single_bank",
        expected_config_hash=ch,
        effective_target_packets=128,
        total_steps_planned=tot_steps,
    )
    assert st["resume_ckpt"] is None


def test_m2_showcase_rejects_cross_split_dev_vs_sealed_test_ids(tmp_path: Path) -> None:
    """Regression: dev-only IDs must be rejected/filtered under sealed_test and vice-versa."""
    manifest = load_and_verify_showcase_manifest()
    dev_id = filter_manifest_for_gallery_split(manifest, "dev")["all_episode_ids"][0]
    test_id = filter_manifest_for_gallery_split(manifest, "sealed_test")["all_episode_ids"][0]

    with pytest.raises(ValueError, match="split|dev|sealed_test"):
        build_showcase_gallery_artifacts(
            out_dir=tmp_path / "sc_dev_in_test",
            gallery_split="sealed_test",
            manifest=manifest,
            episodes_by_track={"track_a": [make_synthetic_showcase_episode(dev_id, 0.9)]},
            run_id="A0_3to1_single_bank",
        )

    with pytest.raises(ValueError, match="split|dev|sealed_test"):
        build_showcase_gallery_artifacts(
            out_dir=tmp_path / "sc_test_in_dev",
            gallery_split="dev",
            manifest=manifest,
            episodes_by_track={"track_a": [make_synthetic_showcase_episode(test_id, 0.9)]},
            run_id="A0_3to1_single_bank",
        )


def test_m2_master_suite_rejects_excluded_id_in_dataset_provider(tmp_path: Path) -> None:
    """Regression: Gate-2 excluded episode IDs in dataset_provider must be rejected."""
    ex_doc = json.loads(Path("reports/v4/gate2_eval_exclusion_manifest.json").read_text())
    excluded_id = str(ex_doc["exclusions"][0]["episode_id"])
    spec = make_slwm_v4_spec("tiny_unit", run_id="A0_3to1_single_bank")
    model = {"params": init_v4_model_params(jax.random.PRNGKey(0), spec), "spec": spec, "run_id": "A0_3to1_single_bank"}
    rng = np.random.default_rng(11)

    with pytest.raises(ValueError, match="excluded"):
        run_master_gate4_suite(
            model,
            gallery_split="dev",
            dataset_provider={
                "av_sync": [
                    {
                        "episode_id": excluded_id,
                        "corpus": "vggsound_full_sync",
                        "video_groups": rng.normal(size=(10, 15, 1024)).astype(np.float32),
                        "audio_codes": rng.integers(0, 100, size=(20, 16), dtype=np.int32),
                    }
                ]
            },
            showcase_out_dir=tmp_path / "sc",
            receipt_out_path=tmp_path / "r.json",
            feature_backend="lightweight",
        )


def test_m2_protected_non_regression_rejects_nan_and_omitted_gate4_floors() -> None:
    """Regression: NaN protected metrics and omitted Gate 4 floor keys must not return PASS."""
    parent_m = {
        "synchformer_desync_sec": 0.16,
        "onset_f1_20ms": 0.65,
        "fad": 2.0,
        "fvd_60_120s": 120.0,
        "dinov2_drift_60_120s": 0.25,
        "reid_gt30s": 0.70,
        "aloha_stage2": 0.55,
        "aloha_stage3": 0.35,
        "kendall_tau": 0.75,
        "droid_auroc": 0.78,
        "wt103_nll": 3.50,
        "lambada_acc": 0.45,
        "policy_ece": 0.03,
        "policy_clean_accuracy_ratio": 0.90,
        "policy_clean_abstention_rate": 0.05,
        "policy_ood_desync_abstention_rate": 0.80,
    }
    nr_nan = check_protected_non_regression({"wt103_nll": float("nan"), "aloha_stage2": 0.65}, parent_m)
    assert nr_nan["all_protected_floors_pass"] is False

    cand_omit = {
        "synchformer_desync_sec": 0.10,
        "onset_f1_20ms": 0.75,
        "fad": 1.5,
        "fvd_60_120s": 95.0,
        "dinov2_drift_60_120s": 0.18,
        "reid_gt30s": 0.82,
        "aloha_stage2": 0.65,
        "aloha_stage3": 0.45,
        "kendall_tau": 0.85,
        "droid_auroc": 0.86,
        "wt103_nll": 3.40,
        "lambada_acc": 0.50,
        "policy_ece": 0.02,
        "policy_clean_accuracy_ratio": 0.93,
        # Intentionally omit policy_clean_abstention_rate & policy_ood_desync_abstention_rate
    }
    res_omit = evaluate_promotion_and_non_regression(
        candidate_id="C5_routed_2bank",
        parent_id="A0_3to1_single_bank",
        runs_metrics={
            "A0_3to1_single_bank": parent_m,
            "B1_sw_gqa": dict(parent_m, aloha_stage2=0.52, reid_gt30s=0.68),
            "B0_v3_ref": parent_m,
            "C5_routed_2bank": cand_omit,
        },
        candidate_state_bytes=2_000_000,
        a0_state_bytes=1_925_392,
        candidate_latency_ms=45.0,
        a0_latency_ms=42.0,
        enforce_gate4_floors=True,
    )
    assert res_omit["promotion_verdict"] != "PASS"
