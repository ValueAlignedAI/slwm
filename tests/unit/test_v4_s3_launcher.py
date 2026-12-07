"""Unit tests for SLWM-v4 V4-S3 Colab Multi-Run Sweep Launcher & Resume Manager (`scripts/train/v4_colab_s3_launcher.py`).

All Colab CLI calls, remote polling, and file transfers are fully mocked (zero real CU spent).
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.v4.spec import V4_S3_DISCOVERY_RUN_IDS, make_slwm_v4_spec
from scripts.train import v4_colab_s3_launcher as launcher


def _cp(rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["colab"], returncode=rc, stdout=stdout, stderr=stderr)


def _usage_text(balance: float, rate: float = 0.0, active: int = 0) -> str:
    return (
        f"Current balance: {balance:.2f} compute units\n"
        f"Usage rate: {rate:.2f}/hr\n"
        f"Active assignments: {active}\n"
    )


def _write_triplet(
    run_dir: Path,
    stem: str,
    *,
    config_hash: str,
    step: int = 100,
    include_opt: bool = True,
    include_meta: bool = True,
    include_resume_keys: bool = True,
) -> tuple[Path, Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    p_npz = run_dir / f"{stem}.npz"
    p_opt = run_dir / f"{stem}_opt.npz"
    p_meta = run_dir / f"{stem}.json"
    np.savez(p_npz, w=np.zeros((2,), dtype=np.float32))
    if include_opt:
        np.savez(p_opt, arr_0=np.zeros((2,), dtype=np.float32))
    if include_meta:
        meta: dict[str, Any] = {"step": step, "config_hash": config_hash}
        if include_resume_keys:
            meta["rng_loop"] = [1, 2]
            meta["loader_state"] = {"split": "train", "streams": {}}
        p_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return p_npz, p_opt, p_meta


def _write_summary(
    run_dir: Path,
    *,
    run_id: str,
    config_hash: str,
    steps_completed: int,
    total_steps_planned: int,
    total_packets_yielded: int,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    p = run_dir / "train_summary.json"
    p.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "config_hash": config_hash,
                "steps_completed": steps_completed,
                "total_steps_planned": total_steps_planned,
                "loader_stats": {"total_packets_yielded": total_packets_yielded},
                "final_dev_eval": {"dev_text_bpb": 1.23, "dev_video_loss": 0.45},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return p


class FakeColabHarness:
    """In-memory + tmp_path simulation of Colab CLI, remote filesystem, and v4_train.py."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        initial_balance: float = 496.15,
        per_run_cost_fn=None,
        on_train_fn=None,
        stop_succeeds: bool = True,
        active_after_stop: int = 0,
    ) -> None:
        self.remote_fs: dict[str, bytes] = {}
        self.balance = float(initial_balance)
        self.rate = 0.0
        self.active = 0
        self.allocated_sessions: list[str] = []
        self.stopped_sessions: list[str] = []
        self.detached_calls: list[dict[str, Any]] = []
        self.uploaded_paths: list[str] = []
        self.downloaded_paths: list[str] = []
        self.per_run_cost_fn = per_run_cost_fn or (lambda run_id: 20.0)
        self.on_train_fn = on_train_fn
        self.stop_succeeds = stop_succeeds
        self.active_after_stop = active_after_stop
        self.tmp_path = tmp_path

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run_colab(*args: str, cfg_path: Path, timeout: int = 180) -> subprocess.CompletedProcess[str]:
            cmd = args[0] if args else ""
            if cmd == "usage":
                return _cp(0, _usage_text(self.balance, self.rate, self.active))
            if cmd == "upload":
                # ("upload", "-s", session, local, remote)
                loc = Path(args[3])
                rem = str(args[4])
                self.remote_fs[rem] = loc.read_bytes()
                self.uploaded_paths.append(rem)
                return _cp(0, "UPLOAD_OK")
            if cmd == "download":
                # ("download", "-s", session, remote, local)
                rem = str(args[3])
                loc = Path(args[4])
                if rem not in self.remote_fs:
                    return _cp(1, "", f"missing {rem}")
                loc.parent.mkdir(parents=True, exist_ok=True)
                loc.write_bytes(self.remote_fs[rem])
                self.downloaded_paths.append(rem)
                return _cp(0, "DOWNLOAD_OK")
            if cmd == "stop":
                self.stopped_sessions.append(str(args[2]))
                if self.stop_succeeds:
                    self.active = self.active_after_stop
                    self.rate = 0.0
                    return _cp(0, "STOP_OK")
                return _cp(1, "", "stop failed")
            if cmd == "sessions":
                if self.active == 0:
                    return _cp(0, "[colab] No active sessions found on server.")
                return _cp(0, "[dangling_session] Hardware: V6E1 Variant: TPU")
            return _cp(0, "")

        def fake_alloc(
            session_name: str,
            accel: str,
            cfg_path: Path,
            *,
            max_attempts: int = 4,
            sleep_s: float = 15.0,
            fallback_accels: list[str] | None = None,
        ) -> str:
            self.allocated_sessions.append(session_name)
            self.active = 1
            self.rate = 5.09
            return accel

        def fake_exec_short_py(
            session_name: str, code: str, *, cfg_path: Path, timeout: int = 180
        ) -> subprocess.CompletedProcess[str]:
            if "V4_S3_PREP_OK" in code:
                return _cp(0, "V4_S3_PREP_OK 0.4.30 [CpuDevice(id=0)]")
            if "UP_SHA" in code:
                # Extract target remote path from `p = '...'`
                for ln in code.splitlines():
                    if ln.startswith("p = "):
                        rem_p = eval(ln.split("=", 1)[1].strip())
                        raw = self.remote_fs.get(rem_p, b"")
                        return _cp(0, f"UP_SHA {hashlib.sha256(raw).hexdigest()}")
            if "os.remove" in code and launcher.REMOTE_HF_TOKEN_PATH in code:
                self.remote_fs.pop(launcher.REMOTE_HF_TOKEN_PATH, None)
                return _cp(0, "")
            return _cp(0, "OK")

        def fake_download_chunked(
            session_name: str,
            remote_path: str,
            local_path: Path,
            *,
            cfg_path: Path,
            log_dir: Path,
            bal_start: float,
            max_spend_cu: float,
            t_alloc: float,
            chunk_bytes: int = 32 * 1024 * 1024,
        ) -> bool:
            if remote_path not in self.remote_fs:
                return False
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(self.remote_fs[remote_path])
            self.downloaded_paths.append(remote_path)
            return True

        def fake_detached(
            session_name: str,
            script_body: str,
            *,
            tag: str,
            cfg_path: Path,
            log_dir: Path,
            bal_start: float,
            max_spend_cu: float,
            t_alloc_start: float,
            poll_interval_s: float = 45.0,
            max_wall_s: float = 72000.0,
            remote_cwd: str = "/content/slwm_v3",
        ) -> tuple[int, str, bool]:
            # Extract argv from `sys.argv = [...]`
            argv: list[str] = []
            for ln in script_body.splitlines():
                if ln.startswith("sys.argv = "):
                    argv = json.loads(ln.split("=", 1)[1].strip())
                    break
            run_id = argv[argv.index("--run-id") + 1]
            scale = argv[argv.index("--profile") + 1]
            out_dir = argv[argv.index("--out-dir") + 1]
            target_pkts = int(argv[argv.index("--target-packets") + 1])
            max_steps = int(argv[argv.index("--max-steps") + 1]) if "--max-steps" in argv else 0
            seq_len = int(argv[argv.index("--seq-len") + 1])
            batch_size = int(argv[argv.index("--batch-size") + 1])
            grad_accum = int(argv[argv.index("--grad-accum") + 1])
            peak_lr = float(argv[argv.index("--peak-lr") + 1])
            seed = int(argv[argv.index("--seed") + 1])

            self.detached_calls.append(
                {
                    "session_name": session_name,
                    "tag": tag,
                    "remote_cwd": remote_cwd,
                    "argv": argv,
                    "script_body": script_body,
                    "run_id": run_id,
                }
            )

            if self.on_train_fn is not None:
                res = self.on_train_fn(self, run_id, out_dir, argv, script_body)
                if res is not None:
                    return res

            cfg_hash, tot_steps, pps = launcher.compute_v4_train_config_hash(
                scale=scale,
                run_id=run_id,
                seed=seed,
                seq_len=seq_len,
                batch_size=batch_size,
                grad_accum=grad_accum,
                target_packets=target_pkts,
                max_steps=max_steps,
                peak_lr=peak_lr,
            )
            cost = float(self.per_run_cost_fn(run_id))
            self.balance = max(0.0, self.balance - cost)

            summary = {
                "run_id": run_id,
                "profile": scale,
                "config_hash": cfg_hash,
                "step": tot_steps,
                "steps_completed": tot_steps,
                "total_steps_planned": tot_steps,
                "rng_loop": [1, 2],
                "loader_state": {"split": "train", "streams": {}},
                "loader_stats": {"total_packets_yielded": tot_steps * pps},
                "final_dev_eval": {"dev_text_bpb": 1.11, "dev_video_loss": 0.33},
            }
            self.remote_fs[f"{out_dir}/run_config.json"] = json.dumps({"config_hash": cfg_hash}).encode()
            self.remote_fs[f"{out_dir}/train_summary.json"] = json.dumps(summary).encode()
            self.remote_fs[f"{out_dir}/train_metrics.jsonl"] = b'{"step": 1, "loss": 2.0}\n'
            for ck in ("ckpt_final", "ckpt_latest"):
                b_w = io.BytesIO()
                np.savez(b_w, w=np.zeros((2,), dtype=np.float32))
                b_o = io.BytesIO()
                np.savez(b_o, arr_0=np.zeros((2,), dtype=np.float32))
                self.remote_fs[f"{out_dir}/{ck}.npz"] = b_w.getvalue()
                self.remote_fs[f"{out_dir}/{ck}_opt.npz"] = b_o.getvalue()
                self.remote_fs[f"{out_dir}/{ck}.json"] = json.dumps(summary).encode()
            return 0, "V4_S3_TRAIN_DONE", False

        def fake_stop(session_name: str, cfg_path: Path, *, runner=None, sleep_s: float = 3.0) -> bool:
            self.stopped_sessions.append(session_name)
            if self.stop_succeeds:
                self.active = self.active_after_stop
                self.rate = 0.0
                return True
            return False

        monkeypatch.setattr(launcher, "run_colab", fake_run_colab)
        monkeypatch.setattr(launcher, "allocate_colab_session_safe", fake_alloc)
        monkeypatch.setattr(launcher, "_exec_short_py", fake_exec_short_py)
        monkeypatch.setattr(launcher, "_download_file_chunked_verified", fake_download_chunked)
        monkeypatch.setattr(launcher, "_run_detached_remote_script_with_polling", fake_detached)
        monkeypatch.setattr(launcher, "verified_stop_session", fake_stop)
        monkeypatch.setattr(launcher.time, "sleep", lambda _: None)


# ---------------------------------------------------------------------------
# (a) Dynamic registry resolution & exact stage partitioning
# ---------------------------------------------------------------------------


def test_stage_partitions_exact_counts_and_order() -> None:
    s3_a = launcher.resolve_stage_run_ids("s3_a")
    s3_b = launcher.resolve_stage_run_ids("s3_b")
    s3_c = launcher.resolve_stage_run_ids("s3_c")
    all_runs = launcher.resolve_stage_run_ids("all")

    assert len(s3_a) == 8
    assert len(s3_b) == 4
    assert len(s3_c) == 5
    assert len(all_runs) == 17

    assert s3_a == [
        "A0_3to1_single_bank",
        "B0_v3_ref",
        "B1_sw_gqa",
        "C5_routed_2bank",
        "C6_routed_4bank",
        "C7_ms_moe_ffn",
        "A1_5to1_single_bank",
        "A2_1to1_single_bank",
    ]
    assert s3_a[0] == "A0_3to1_single_bank"
    assert s3_b == ["C1_no_conv1d", "C2_beta_0_1", "C3_no_ogate", "C4_rank128"]
    assert s3_c == [
        "H1_huber_video_abl",
        "H2_flat_rvq_abl",
        "H4_no_policy_gate",
        "O1_jepa_sync",
        "H3_self_forcing",
    ]
    assert set(all_runs) == set(V4_S3_DISCOVERY_RUN_IDS)
    assert all_runs == s3_a + s3_b + s3_c

    custom = launcher.resolve_stage_run_ids("custom", "C6_routed_4bank, A0_3to1_single_bank, C6_routed_4bank")
    assert custom == ["C6_routed_4bank", "A0_3to1_single_bank"]

    with pytest.raises(ValueError):
        launcher.resolve_stage_run_ids("custom", "")
    with pytest.raises(ValueError):
        launcher.resolve_stage_run_ids("custom", "NOT_A_REAL_RUN")
    with pytest.raises(ValueError):
        launcher.resolve_stage_run_ids("s3_a", "A0_3to1_single_bank")


# ---------------------------------------------------------------------------
# (b) Hard CU budget & active-assignment guards + post-A0 projection
# ---------------------------------------------------------------------------


def test_refuses_launch_when_active_assignments_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = FakeColabHarness(tmp_path, initial_balance=300.0)
    harness.active = 1
    harness.install(monkeypatch)

    ledger_p = tmp_path / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc != 0
    assert harness.allocated_sessions == []


def test_refuses_launch_when_balance_at_or_below_reserve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for bal in (50.0, 42.0):
        harness = FakeColabHarness(tmp_path, initial_balance=bal)
        harness.install(monkeypatch)
        ledger_p = tmp_path / f"ledger_{bal}.json"
        rc = launcher.main(
            [
                "--stage", "s3_a",
                "--reserve-cu", "50.0",
                "--checkpoint-root", str(tmp_path / "ckpts"),
                "--ledger-path", str(ledger_p),
            ]
        )
        assert rc != 0
        assert harness.allocated_sessions == []
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        assert ledger["status"] == "cu_budget_paused"


def test_refuses_launch_when_max_cu_budget_exceeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = FakeColabHarness(tmp_path, initial_balance=400.0)
    harness.install(monkeypatch)

    ledger_p = tmp_path / "s3_sweep_status.json"
    launcher.atomic_write_json(
        ledger_p,
        {
            "schema_version": launcher.LEDGER_SCHEMA_VERSION,
            "cu_balance_start": 450.0,
            "cu_spent_sweep": 100.0,
            "runs": {},
        },
    )
    rc = launcher.main(
        [
            "--stage", "s3_a",
            "--resume",
            "--max-cu-budget", "100.0",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc != 0
    assert harness.allocated_sessions == []
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert ledger["status"] == "cu_budget_paused"


def test_post_a0_projection_guard_pauses_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Start with 150.0 CU (100.0 above 50.0 reserve).
    # A0 spends 30.0 CU for 450M pos -> 7 remaining runs projected at 7 * 30 = 210.0 CU > 70.0 CU left above reserve!
    harness = FakeColabHarness(tmp_path, initial_balance=150.0, per_run_cost_fn=lambda rid: 30.0)
    harness.install(monkeypatch)

    ledger_p = tmp_path / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "s3_a",
            "--reserve-cu", "50.0",
            "--max-cu-budget", "380.0",
            "--max-steps", "100",
            "--seq-len", "64",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc == 0
    # Only A0 was launched; remaining 7 runs were paused before allocation!
    assert len(harness.allocated_sessions) == 1
    assert [c["run_id"] for c in harness.detached_calls] == ["A0_3to1_single_bank"]
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert ledger["status"] == "cu_budget_paused"
    assert ledger["runs"]["A0_3to1_single_bank"]["status"] == "completed"
    assert ledger["measured_cu_per_100m_pos"] is not None
    for rid in launcher.resolve_stage_run_ids("s3_a")[1:]:
        assert ledger["runs"][rid]["status"] == "cu_budget_paused"


# ---------------------------------------------------------------------------
# (c) Resume skipping, CLI forwarding, and 3-sibling checkpoint integrity
# ---------------------------------------------------------------------------


def test_config_hash_matches_v4_train_contract() -> None:
    import hashlib as _hl

    spec = make_slwm_v4_spec(profile="discovery_45m", run_id="C5_routed_2bank")
    pos_per_opt = 1024 * 16 * 2
    tot_steps = 450_000_000 // pos_per_opt
    warmup = max(1, int(round(tot_steps * 0.05)))
    expected = _hl.sha256(
        json.dumps(
            {
                "spec": asdict(spec),
                "train_args": {
                    "profile": "discovery_45m",
                    "run_id": "C5_routed_2bank",
                    "seed": 42,
                    "seq_len": 1024,
                    "batch_size": 16,
                    "grad_accum": 2,
                    "pos_per_opt_step": pos_per_opt,
                    "target_packets": 450_000_000,
                    "total_steps": tot_steps,
                    "warmup_steps": warmup,
                    "peak_lr": 1e-3,
                    "weight_decay": 0.05,
                    "grad_clip_norm": 1.0,
                    "matmul_dtype": "bf16",
                    "use_remat": True,
                },
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    got, got_steps, got_pps = launcher.compute_v4_train_config_hash(
        scale="discovery_45m",
        run_id="C5_routed_2bank",
        seed=42,
        seq_len=1024,
        batch_size=16,
        grad_accum=2,
        target_packets=450_000_000,
        max_steps=0,
        peak_lr=1e-3,
    )
    assert got == expected
    assert got_steps == tot_steps
    assert got_pps == pos_per_opt


def test_incomplete_3_sibling_triplet_rejected(tmp_path: Path) -> None:
    run_dir = tmp_path / "B1_sw_gqa"
    p_npz, _, _ = _write_triplet(run_dir, "ckpt_latest", config_hash="abc123", include_opt=False)
    assert launcher.validate_ckpt_triplet(p_npz, expected_config_hash="abc123") is None

    p_npz2, _, _ = _write_triplet(run_dir, "ckpt_bad", config_hash="abc123", include_meta=False)
    assert launcher.validate_ckpt_triplet(p_npz2, expected_config_hash="abc123") is None

    p_npz3, p_opt3, _ = _write_triplet(run_dir, "ckpt_good", config_hash="abc123")
    assert launcher.validate_ckpt_triplet(p_npz3, expected_config_hash="wrong") is None
    assert launcher.validate_ckpt_triplet(p_npz3, expected_config_hash="abc123") is not None

    # Non-empty corrupted .npz or _opt.npz must be rejected
    p_npz_corrupt, _, _ = _write_triplet(run_dir, "ckpt_corrupt_w", config_hash="abc123")
    p_npz_corrupt.write_bytes(b"NOT_A_VALID_NPZ")
    assert launcher.validate_ckpt_triplet(p_npz_corrupt, expected_config_hash="abc123") is None

    p_opt_corrupt_w, p_opt_corrupt, _ = _write_triplet(run_dir, "ckpt_corrupt_o", config_hash="abc123")
    p_opt_corrupt.write_bytes(b"NOT_A_VALID_OPT_NPZ")
    assert launcher.validate_ckpt_triplet(p_opt_corrupt_w, expected_config_hash="abc123") is None


def test_resume_skips_completed_and_forwards_exact_cli_and_3_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_root = tmp_path / "ckpts"
    ledger_p = tmp_path / "s3_sweep_status.json"

    # Common tiny_unit test shape: 10 steps * (64*4*1) = 2560 packets
    seq_len, bsz, accum, max_steps = 64, 4, 1, 10
    eff_pkts = max_steps * seq_len * bsz * accum

    # 1) A0_3to1_single_bank: truly completed -> MUST BE SKIPPED
    ch_a0, _, _ = launcher.compute_v4_train_config_hash(
        scale="tiny_unit", run_id="A0_3to1_single_bank", seed=42, seq_len=seq_len, batch_size=bsz, grad_accum=accum,
        target_packets=450_000_000, max_steps=max_steps, peak_lr=1e-3,
    )
    _write_triplet(ckpt_root / "A0_3to1_single_bank", "ckpt_final", config_hash=ch_a0, step=10)
    _write_summary(
        ckpt_root / "A0_3to1_single_bank",
        run_id="A0_3to1_single_bank",
        config_hash=ch_a0,
        steps_completed=10,
        total_steps_planned=10,
        total_packets_yielded=eff_pkts,
    )

    # 2) B0_v3_ref: config_hash mismatch -> MUST NOT BE SKIPPED
    _write_triplet(ckpt_root / "B0_v3_ref", "ckpt_final", config_hash="stale_hash_0000", step=10)
    _write_summary(
        ckpt_root / "B0_v3_ref",
        run_id="B0_v3_ref",
        config_hash="stale_hash_0000",
        steps_completed=10,
        total_steps_planned=10,
        total_packets_yielded=eff_pkts,
    )

    # 3) B1_sw_gqa: matching config_hash, short packets, valid ckpt_latest 3-sibling -> MUST RESUME FROM ckpt_latest
    ch_b1, _, _ = launcher.compute_v4_train_config_hash(
        scale="tiny_unit", run_id="B1_sw_gqa", seed=42, seq_len=seq_len, batch_size=bsz, grad_accum=accum,
        target_packets=450_000_000, max_steps=max_steps, peak_lr=1e-3,
    )
    _write_triplet(ckpt_root / "B1_sw_gqa", "ckpt_latest", config_hash=ch_b1, step=4)
    _write_summary(
        ckpt_root / "B1_sw_gqa",
        run_id="B1_sw_gqa",
        config_hash=ch_b1,
        steps_completed=4,
        total_steps_planned=10,
        total_packets_yielded=1024,
    )

    harness = FakeColabHarness(tmp_path, initial_balance=400.0, per_run_cost_fn=lambda rid: 5.0)
    harness.install(monkeypatch)

    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank,B0_v3_ref,B1_sw_gqa",
            "--scale", "tiny_unit",
            "--backend", "gpu_a100",
            "--hf-cache-dir", "/content/custom_hf_cache",
            "--ckpt-every", "5",
            "--stop-after-steps", "10",
            "--seq-len", str(seq_len),
            "--batch-size", str(bsz),
            "--grad-accum", str(accum),
            "--max-steps", str(max_steps),
            "--checkpoint-root", str(ckpt_root),
            "--ledger-path", str(ledger_p),
            "--resume",
        ]
    )
    assert rc == 0
    executed_ids = [c["run_id"] for c in harness.detached_calls]
    assert executed_ids == ["B0_v3_ref", "B1_sw_gqa"]

    # Check remote_cwd and CLI forwarding
    b0_call, b1_call = harness.detached_calls
    assert b0_call["remote_cwd"] == "/content/slwm_v4"
    assert b1_call["remote_cwd"] == "/content/slwm_v4"
    for call in (b0_call, b1_call):
        argv = call["argv"]
        assert argv[0] == "scripts/train/v4_train.py"
        assert argv[argv.index("--cache-dir") + 1] == "/content/custom_hf_cache"
        assert argv[argv.index("--ckpt-every") + 1] == "5"
        assert argv[argv.index("--stop-after-steps") + 1] == "10"

    assert "--resume-ckpt" not in b0_call["argv"]
    assert b1_call["argv"][b1_call["argv"].index("--resume-ckpt") + 1] == "/content/out/B1_sw_gqa/ckpt_latest.npz"

    # All 3 siblings uploaded for B1_sw_gqa resume!
    for suf in ("ckpt_latest.npz", "ckpt_latest_opt.npz", "ckpt_latest.json"):
        assert f"/content/out/B1_sw_gqa/{suf}" in harness.uploaded_paths

    # All 3 siblings + summaries + metrics downloaded locally for B0 and B1
    for rid in ("B0_v3_ref", "B1_sw_gqa"):
        rdir = ckpt_root / rid
        for fn in (
            "ckpt_final.npz",
            "ckpt_final_opt.npz",
            "ckpt_final.json",
            "run_config.json",
            "train_summary.json",
            "train_metrics.jsonl",
        ):
            assert (rdir / fn).is_file()


# ---------------------------------------------------------------------------
# (d) HF_TOKEN secrecy across env & token file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source_mode", ["env", "file"])
def test_hf_token_never_leaks_to_logs_stdout_scripts_or_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    source_mode: str,
) -> None:
    secret_tok = "hf_SUPER_SECRET_TOKEN_XYZ_987654"
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    if source_mode == "env":
        monkeypatch.setenv("HF_TOKEN", secret_tok)
    else:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        tok_p = fake_home / ".cache" / "huggingface" / "token"
        tok_p.parent.mkdir(parents=True)
        tok_p.write_text(secret_tok + "\n", encoding="utf-8")

    def noisy_error_train(harness_obj, run_id, out_dir, argv, script_body):
        # Verify script_body does NOT embed the raw secret, AND token file was uploaded to /content/.hf_token
        assert secret_tok not in script_body
        assert harness_obj.remote_fs.get(launcher.REMOTE_HF_TOKEN_PATH, b"").decode("utf-8") == secret_tok
        # Even if remote output echoes the secret, launcher must redact it!
        return 1, f"Remote error echoing {secret_tok}", False

    harness = FakeColabHarness(tmp_path, initial_balance=300.0, on_train_fn=noisy_error_train)
    harness.install(monkeypatch)

    ckpt_root = tmp_path / "ckpts"
    ledger_p = tmp_path / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank",
            "--scale", "tiny_unit",
            "--max-steps", "4",
            "--seq-len", "64",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--checkpoint-root", str(ckpt_root),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert secret_tok not in captured.out
    assert secret_tok not in captured.err
    assert secret_tok not in ledger_p.read_text(encoding="utf-8")
    for fp in tmp_path.rglob("*"):
        if fp.is_file() and fp.name != "token":
            assert secret_tok not in fp.read_text(encoding="utf-8", errors="ignore")
    # Also removed from remote VM in finally
    assert launcher.REMOTE_HF_TOKEN_PATH not in harness.remote_fs


# ---------------------------------------------------------------------------
# (e) Guaranteed try/finally verified_stop_session & Active assignments: 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure_mode", ["success", "remote_rc1", "timeout_exc"])
def test_verified_stop_called_on_success_and_failure_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    def fail_or_ok(harness_obj, run_id, out_dir, argv, script_body):
        if failure_mode == "remote_rc1":
            return 1, "CRASH", False
        if failure_mode == "timeout_exc":
            raise TimeoutError("Remote polling timed out")
        return None

    harness = FakeColabHarness(tmp_path, initial_balance=300.0, on_train_fn=fail_or_ok)
    harness.install(monkeypatch)

    ledger_p = tmp_path / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank",
            "--scale", "tiny_unit",
            "--max-steps", "4",
            "--seq-len", "64",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    if failure_mode == "success":
        assert rc == 0
    else:
        assert rc != 0
    assert len(harness.allocated_sessions) == 1
    assert harness.stopped_sessions == harness.allocated_sessions
    assert harness.active == 0


def test_dangling_assignment_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = FakeColabHarness(
        tmp_path, initial_balance=300.0, stop_succeeds=False, active_after_stop=1
    )
    harness.install(monkeypatch)

    ledger_p = tmp_path / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank",
            "--scale", "tiny_unit",
            "--max-steps", "4",
            "--seq-len", "64",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc != 0
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert ledger["status"] == "failed"
    assert "dangling" in (ledger["runs"]["A0_3to1_single_bank"]["error"] or "").lower()


# ---------------------------------------------------------------------------
# (f) Atomic ledger schema & --dry-run
# ---------------------------------------------------------------------------


def test_atomic_ledger_schema_and_no_tmp_leftovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = FakeColabHarness(tmp_path, initial_balance=496.15, per_run_cost_fn=lambda rid: 12.5)
    harness.install(monkeypatch)

    ledger_p = tmp_path / "reports" / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank,B1_sw_gqa",
            "--scale", "tiny_unit",
            "--backend", "tpu_v6e",
            "--max-steps", "5",
            "--seq-len", "64",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc == 0
    assert ledger_p.is_file()
    leftovers = [p for p in ledger_p.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []

    data = json.loads(ledger_p.read_text(encoding="utf-8"))
    for key in (
        "schema_version",
        "updated_at_utc",
        "stage",
        "backend",
        "cu_balance_start",
        "cu_balance_latest",
        "cu_spent_sweep",
        "measured_cu_per_100m_pos",
        "reserve_cu",
        "runs",
    ):
        assert key in data
    assert data["cu_balance_start"] == pytest.approx(496.15)
    assert data["cu_balance_latest"] == pytest.approx(471.15)
    assert data["cu_spent_sweep"] == pytest.approx(25.0)

    for rid in ("A0_3to1_single_bank", "B1_sw_gqa"):
        entry = data["runs"][rid]
        for rkey in (
            "status",
            "steps_completed",
            "total_packets_yielded",
            "config_hash",
            "ckpt_path",
            "ckpt_sha256",
            "opt_sha256",
            "meta_sha256",
            "cu_spent",
            "val_summary",
            "error",
        ):
            assert rkey in entry
        assert entry["status"] == "completed"
        assert entry["cu_spent"] == pytest.approx(12.5)
        assert len(entry["ckpt_sha256"]) == 64
        assert len(entry["opt_sha256"]) == 64
        assert len(entry["meta_sha256"]) == 64


def test_dry_run_writes_ledger_without_allocating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = FakeColabHarness(tmp_path, initial_balance=496.15)
    harness.install(monkeypatch)

    ledger_p = tmp_path / "s3_sweep_status.json"
    rc = launcher.main(
        [
            "--stage", "all",
            "--dry-run",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(ledger_p),
        ]
    )
    assert rc == 0
    assert harness.allocated_sessions == []
    data = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert data["status"] == "dry_run"
    assert len(data["runs"]) == 17


def test_code_tar_bundle_contains_required_v4_files_and_imports_isolated(tmp_path: Path) -> None:
    import io
    import os
    import tarfile

    tar_bytes = launcher._build_v4_code_tar(_REPO_ROOT)
    bundle_dir = tmp_path / "extracted_v4_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        names = set(tf.getnames())
        tf.extractall(bundle_dir, filter="data")

    for req in (
        "scripts/train/v4_train.py",
        "scripts/__init__.py",
        "scripts/train/__init__.py",
        "data/__init__.py",
        "models/__init__.py",
        "models/v4/__init__.py",
        "models/v4/spec.py",
        "models/v4/model.py",
        "data/v4_streaming_loader.py",
        "data/v4_heartbeat_contract.py",
        "reports/v4/gate2_v4_data_and_codec_receipt.json",
        "reports/v4/gate2_eval_exclusion_manifest.json",
    ):
        assert req in names

    for init_rel in ("data/__init__.py", "models/__init__.py", "scripts/__init__.py", "scripts/train/__init__.py"):
        assert (bundle_dir / init_rel).read_bytes() == b""
    assert (bundle_dir / "models/v4/__init__.py").stat().st_size > 0

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(bundle_dir)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                f"bdir = pathlib.Path({str(bundle_dir)!r}).resolve(); "
                "sys.path[:] = [p for p in sys.path if pathlib.Path(p or '.').resolve() != pathlib.Path(%r).resolve()]; "
                "import data, models; "
                "from data.v4_streaming_loader import V4SinglePassMixtureLoader; "
                "from models.v4 import make_slwm_v4_spec; "
                "from scripts.train import v4_train; "
                "assert pathlib.Path(data.__file__).resolve().is_relative_to(bdir); "
                "assert pathlib.Path(models.__file__).resolve().is_relative_to(bdir); "
                "assert pathlib.Path(v4_train.__file__).resolve().is_relative_to(bdir); "
                "print('BUNDLE_IMPORT_OK', make_slwm_v4_spec('tiny_unit').d_model)"
            )
            % str(_REPO_ROOT),
        ],
        cwd=str(bundle_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated bundle import failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "BUNDLE_IMPORT_OK 128" in proc.stdout


def test_resume_does_not_skip_on_short_packets_or_missing_final_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_root = tmp_path / "ckpts"
    seq_len, bsz, accum, max_steps = 64, 4, 1, 10
    eff_pkts = max_steps * seq_len * bsz * accum

    # Case 1: packets short even if ckpt_final triplet exists
    ch_a0, _, _ = launcher.compute_v4_train_config_hash(
        scale="tiny_unit", run_id="A0_3to1_single_bank", seed=42, seq_len=seq_len, batch_size=bsz, grad_accum=accum,
        target_packets=450_000_000, max_steps=max_steps, peak_lr=1e-3,
    )
    _write_triplet(ckpt_root / "A0_3to1_single_bank", "ckpt_final", config_hash=ch_a0, step=10)
    _write_summary(
        ckpt_root / "A0_3to1_single_bank",
        run_id="A0_3to1_single_bank",
        config_hash=ch_a0,
        steps_completed=10,
        total_steps_planned=10,
        total_packets_yielded=eff_pkts - 1,
    )

    # Case 2: packets sufficient, but ckpt_final_opt.npz missing
    ch_b0, _, _ = launcher.compute_v4_train_config_hash(
        scale="tiny_unit", run_id="B0_v3_ref", seed=42, seq_len=seq_len, batch_size=bsz, grad_accum=accum,
        target_packets=450_000_000, max_steps=max_steps, peak_lr=1e-3,
    )
    _write_triplet(ckpt_root / "B0_v3_ref", "ckpt_final", config_hash=ch_b0, step=10, include_opt=False)
    _write_summary(
        ckpt_root / "B0_v3_ref",
        run_id="B0_v3_ref",
        config_hash=ch_b0,
        steps_completed=10,
        total_steps_planned=10,
        total_packets_yielded=eff_pkts,
    )

    harness = FakeColabHarness(tmp_path, initial_balance=300.0, per_run_cost_fn=lambda rid: 5.0)
    harness.install(monkeypatch)
    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank,B0_v3_ref",
            "--scale", "tiny_unit",
            "--seq-len", str(seq_len),
            "--batch-size", str(bsz),
            "--grad-accum", str(accum),
            "--max-steps", str(max_steps),
            "--checkpoint-root", str(ckpt_root),
            "--ledger-path", str(tmp_path / "s3_sweep_status.json"),
            "--resume",
        ]
    )
    assert rc == 0
    assert [c["run_id"] for c in harness.detached_calls] == ["A0_3to1_single_bank", "B0_v3_ref"]


@pytest.mark.parametrize(
    ("backend", "expected_accel"),
    [
        ("gpu_a100", "a100"),
        ("gpu_l4", "l4"),
        ("tpu_v5e", "tpu_v5e1"),
        ("tpu_v6e", "tpu_v6e1"),
    ],
)
def test_all_cli_backends_map_correctly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, expected_accel: str
) -> None:
    seen_accels: list[str] = []
    harness = FakeColabHarness(tmp_path, initial_balance=300.0, per_run_cost_fn=lambda rid: 5.0)
    harness.install(monkeypatch)
    orig_alloc = launcher.allocate_colab_session_safe

    def spy_alloc(session_name, accel, cfg_path, **kwargs):
        seen_accels.append(accel)
        return orig_alloc(session_name, accel, cfg_path, **kwargs)

    monkeypatch.setattr(launcher, "allocate_colab_session_safe", spy_alloc)

    rc = launcher.main(
        [
            "--stage", "custom",
            "--run-ids", "A0_3to1_single_bank",
            "--scale", "tiny_unit",
            "--backend", backend,
            "--max-steps", "4",
            "--seq-len", "64",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--checkpoint-root", str(tmp_path / "ckpts"),
            "--ledger-path", str(tmp_path / f"ledger_{backend}.json"),
        ]
    )
    assert rc == 0
    assert seen_accels == [expected_accel]


def test_upload_resume_triplet_fails_on_sha_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "A0_3to1_single_bank"
    p_npz, _, _ = _write_triplet(run_dir, "ckpt_latest", config_hash="abc123", step=5)
    monkeypatch.setattr(launcher, "run_colab", lambda *a, **kw: _cp(0, "OK"))
    monkeypatch.setattr(
        launcher,
        "_exec_short_py",
        lambda session_name, code, **kw: _cp(0, "UP_SHA deadbeef0000" if "UP_SHA" in code else "MKDIR_OK"),
    )
    with pytest.raises(RuntimeError, match="SHA-256"):
        launcher._upload_resume_triplet(
            "sess1",
            p_npz,
            "/content/out/A0_3to1_single_bank",
            cfg_path=tmp_path / "colab.json",
            expected_config_hash="abc123",
        )

