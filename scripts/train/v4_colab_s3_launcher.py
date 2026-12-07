"""SLWM-v4 V4-S3 Colab Multi-Run Sweep Launcher & Checkpoint/Resume Manager.

Executes the pre-registered 17-config `V4-S3` discovery sweep (`45M` core, `450M` single-pass
positions) on Colab GPU (`A100` / `L4`) or TPU (`v5e` / `v6e`) with:
  1. Dynamic queue resolution against `models.v4.spec.V4_S3_DISCOVERY_RUN_IDS` (`s3_a`: 8,
     `s3_b`: 4, `s3_c`: 5, `all`: 17, or `custom`).
  2. Hard CU budget pre-flight guards (`active_assignments == 0`, `balance - reserve_cu > 0`,
     `cu_spent_sweep < max_cu_budget`) and post-`A0` empirical CU projection checks emitting
     structured `cu_budget_paused` status rather than overrunning credits.
  3. Idempotent 3-sibling checkpoint/resume (`<ckpt>.npz`, `<ckpt>_opt.npz`, `<ckpt>.json`),
     exact `v4_train.py` CLI forwarding (`--cache-dir`, `--ckpt-every`, `--stop-after-steps`,
     `--resume-ckpt`), and SHA-256 verified artifact downloads.
  4. Secret-safe `HF_TOKEN` forwarding into remote process environment only (never printed,
     logged, or written into repo files/ledgers).
  5. Guaranteed `try ... finally` `verified_stop_session` teardown + `Active assignments: 0`
     verification (exiting non-zero if any assignment remains dangling).
  6. Atomic `reports/v4/s3_sweep_status.json` sweep progress ledger.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import time
from typing import Any
import zipfile

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.v4.spec import V4_S3_DISCOVERY_RUN_IDS, make_slwm_v4_spec
from scripts.train.v3_colab_any2any_launcher import (
    _download_file_chunked_verified,
    _exec_short_py,
    _run_detached_remote_script_with_polling,
)
from scripts.train.v3_colab_pilot_launcher import (
    allocate_colab_session_safe,
    query_balance,
    run_colab,
    verified_stop_session,
)

_DEFAULT_VERIFIED_STOP = verified_stop_session

LEDGER_SCHEMA_VERSION = "v4_s3_sweep_status_v1"
REMOTE_REPO_DIR = "/content/slwm_v4"
REMOTE_OUT_ROOT = "/content/out"
REMOTE_HF_TOKEN_PATH = "/content/.hf_token"

BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)")
RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)")
ACTIVE_ASSIGNMENTS_RE = re.compile(r"Active assignments:\s*([0-9]+)")

BACKEND_CHOICES = ("gpu_a100", "gpu_l4", "tpu_v5e", "tpu_v6e")
BACKEND_TO_ACCEL: dict[str, str] = {
    "gpu_a100": "a100",
    "gpu_l4": "l4",
    "tpu_v5e": "tpu_v5e1",
    "tpu_v6e": "tpu_v6e1",
}
BACKEND_FALLBACKS: dict[str, list[str]] = {
    "gpu_a100": ["a100_std"],
    "gpu_l4": [],
    "tpu_v5e": [],
    "tpu_v6e": ["tpu_v5e1"],
}

STAGE_PREFIX_ORDER: dict[str, tuple[str, ...]] = {
    "s3_a": ("A0_3to1_single_bank", "B0", "B1", "C5", "C6", "C7", "A1", "A2"),
    "s3_b": ("C1", "C2", "C3", "C4"),
    "s3_c": ("H1", "H2", "H4", "O1", "H3"),
}

V4_TRAIN_BUNDLE_FILES: tuple[str, ...] = (
    "data/v4_heartbeat_contract.py",
    "data/v4_streaming_loader.py",
    "models/v4/__init__.py",
    "models/v4/spec.py",
    "models/v4/blocks.py",
    "models/v4/heads.py",
    "models/v4/model.py",
    "scripts/train/v4_train.py",
    "reports/v4/gate2_v4_data_and_codec_receipt.json",
    "reports/v4/gate2_eval_exclusion_manifest.json",
)
V4_BUNDLE_SYNTHETIC_INITS: tuple[str, ...] = (
    "data/__init__.py",
    "models/__init__.py",
    "scripts/__init__.py",
    "scripts/train/__init__.py",
)


class BudgetGuardError(RuntimeError):
    """Raised on hard CU budget or active-assignment pre-flight violations."""


class DanglingAssignmentError(RuntimeError):
    """Raised when Colab teardown fails to clear Active assignments to 0."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _match_prefix(prefix: str, registry: tuple[str, ...] = V4_S3_DISCOVERY_RUN_IDS) -> str:
    if prefix in registry:
        return prefix
    matches = [rid for rid in registry if rid.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(
            f"Prefix {prefix!r} did not uniquely match V4_S3_DISCOVERY_RUN_IDS: matches={matches}"
        )
    return matches[0]


def resolve_stage_run_ids(stage: str, run_ids_csv: str = "") -> list[str]:
    """Resolve ordered `V4-S3` run queue dynamically from `V4_S3_DISCOVERY_RUN_IDS`."""
    registry = tuple(V4_S3_DISCOVERY_RUN_IDS)
    if stage == "custom":
        raw = [x.strip() for x in run_ids_csv.split(",") if x.strip()]
        if not raw:
            raise ValueError("--stage custom requires non-empty --run-ids")
        invalid = [r for r in raw if r not in registry]
        if invalid:
            raise ValueError(f"Unknown run_id(s) {invalid}; expected subset of {registry}")
        return list(dict.fromkeys(raw))

    if run_ids_csv.strip():
        raise ValueError(f"--run-ids is only valid with --stage custom (got --stage {stage!r})")

    if stage in STAGE_PREFIX_ORDER:
        return [_match_prefix(p, registry) for p in STAGE_PREFIX_ORDER[stage]]

    if stage == "all":
        ordered: list[str] = []
        for st in ("s3_a", "s3_b", "s3_c"):
            ordered.extend(_match_prefix(p, registry) for p in STAGE_PREFIX_ORDER[st])
        if len(ordered) != len(registry) or set(ordered) != set(registry):
            raise RuntimeError(
                f"Stage partition mismatch against V4_S3_DISCOVERY_RUN_IDS: "
                f"ordered={len(ordered)} vs registry={len(registry)}"
            )
        return ordered

    raise ValueError(f"Unsupported --stage {stage!r}")


def resolve_hf_token() -> str | None:
    """Read HF token from `HF_TOKEN` env var or `~/.cache/huggingface/token` without logging."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.is_file():
        file_tok = tok_file.read_text(encoding="utf-8").strip()
        if file_tok:
            return file_tok
    return None


def redact_secret(text: str, secret: str | None) -> str:
    """Strip secret token from any diagnostic string before printing or persisting."""
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED_HF_TOKEN]")


class _RedactingStream:
    """Lightweight stream proxy that redacts secrets from every write."""

    def __init__(self, stream: Any, secret: str) -> None:
        self._stream = stream
        self._secret = secret

    def write(self, data: str) -> int:
        if isinstance(data, str) and self._secret:
            data = data.replace(self._secret, "[REDACTED_HF_TOKEN]")
        return self._stream.write(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@contextmanager
def _redacting_stdio_and_logs(hf_token: str | None, log_dir: Path):
    """Wrap stdout/stderr with token redaction and scrub all `*.log` files under `log_dir` on exit."""
    if not hf_token:
        yield
        return
    orig_out = sys.stdout
    orig_err = sys.stderr
    sys.stdout = _RedactingStream(orig_out, hf_token)
    sys.stderr = _RedactingStream(orig_err, hf_token)
    try:
        yield
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        if log_dir.is_dir():
            for log_p in log_dir.rglob("*.log"):
                try:
                    raw = log_p.read_text(encoding="utf-8", errors="replace")
                    if hf_token in raw:
                        log_p.write_text(redact_secret(raw, hf_token), encoding="utf-8")
                except OSError:
                    pass


def compute_v4_train_config_hash(
    *,
    scale: str,
    run_id: str,
    seed: int,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    target_packets: int,
    max_steps: int,
    peak_lr: float,
    warmup_frac: float = 0.05,
    weight_decay: float = 0.05,
    grad_clip_norm: float = 1.0,
    matmul_dtype: str = "bf16",
    use_remat: bool = True,
) -> tuple[str, int, int]:
    """Compute exact `config_hash` matching `scripts/train/v4_train.py:208-211`."""
    spec = make_slwm_v4_spec(profile=scale, run_id=run_id)
    pos_per_opt_step = int(seq_len) * int(batch_size) * int(grad_accum)
    total_steps = max(1, int(max_steps) if int(max_steps) > 0 else int(target_packets // pos_per_opt_step))
    warmup_steps = max(1, int(round(total_steps * float(warmup_frac))))
    train_args = {
        "profile": scale,
        "run_id": run_id,
        "seed": int(seed),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "pos_per_opt_step": pos_per_opt_step,
        "target_packets": int(target_packets),
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "peak_lr": float(peak_lr),
        "weight_decay": float(weight_decay),
        "grad_clip_norm": float(grad_clip_norm),
        "matmul_dtype": matmul_dtype,
        "use_remat": bool(use_remat),
    }
    cfg_hash = hashlib.sha256(
        json.dumps({"spec": asdict(spec), "train_args": train_args}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return cfg_hash, total_steps, pos_per_opt_step


def query_colab_usage(cfg_path: Path, *, runner=None) -> dict[str, Any]:
    """Run `colab --config <cfg_path> --auth adc usage` and parse balance, rate, and active_assignments."""
    call = run_colab if runner is None else runner
    hf_token = resolve_hf_token()
    res = call("usage", cfg_path=cfg_path, timeout=60)
    if res.returncode != 0:
        msg = redact_secret((res.stderr or res.stdout).strip(), hf_token)
        raise RuntimeError(f"colab usage failed (rc={res.returncode}): {msg}")
    txt = (res.stdout or "") + "\n" + (res.stderr or "")
    bal_m = BALANCE_RE.search(txt)
    rate_m = RATE_RE.search(txt)
    act_m = ACTIVE_ASSIGNMENTS_RE.search(txt)
    if bal_m is None or act_m is None:
        raise RuntimeError(
            f"Could not parse Colab balance/active assignments from usage output:\n{redact_secret(txt, hf_token)}"
        )
    return {
        "balance_cu": float(bal_m.group(1)),
        "usage_rate_cu_hr": float(rate_m.group(1)) if rate_m else 0.0,
        "active_assignments": int(act_m.group(1)),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically serialize JSON via same-directory temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    data = json.dumps(payload, indent=2) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def ckpt_triplet_paths(ckpt_npz: Path) -> tuple[Path, Path, Path]:
    """Return mandatory 3-sibling checkpoint paths: `(<ckpt>.npz, <ckpt>_opt.npz, <ckpt>.json)`."""
    return (
        ckpt_npz,
        ckpt_npz.with_name(ckpt_npz.stem + "_opt.npz"),
        ckpt_npz.with_suffix(".json"),
    )


def validate_ckpt_triplet(
    ckpt_npz: Path,
    *,
    expected_config_hash: str | None = None,
    require_resume_keys: bool = True,
) -> dict[str, Any] | None:
    """Validate that all 3 checkpoint siblings exist, are non-empty, have valid `.npz` archives, and match `config_hash`."""
    p_npz, p_opt, p_meta = ckpt_triplet_paths(ckpt_npz)
    if not (p_npz.is_file() and p_opt.is_file() and p_meta.is_file()):
        return None
    if p_npz.stat().st_size == 0 or p_opt.stat().st_size == 0 or p_meta.stat().st_size == 0:
        return None
    for npz_path in (p_npz, p_opt):
        if not zipfile.is_zipfile(npz_path):
            return None
        try:
            with zipfile.ZipFile(npz_path, "r") as zf:
                if zf.testzip() is not None:
                    return None
            with np.load(npz_path, allow_pickle=False) as z:
                _ = list(z.files)
        except (zipfile.BadZipFile, OSError, ValueError, EOFError):
            return None
    try:
        meta = json.loads(p_meta.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    if expected_config_hash and meta.get("config_hash") != expected_config_hash:
        return None
    if require_resume_keys and not all(k in meta for k in ("step", "rng_loop", "loader_state")):
        return None
    return meta


def inspect_local_run_state(
    run_dir: Path,
    *,
    run_id: str,
    expected_config_hash: str,
    effective_target_packets: int,
    total_steps_planned: int,
) -> dict[str, Any]:
    """Inspect `<checkpoint_root>/<run_id>/` for completion or resumable 3-sibling checkpoint."""
    summary_path = run_dir / "train_summary.json"
    final_npz = run_dir / "ckpt_final.npz"
    latest_npz = run_dir / "ckpt_latest.npz"

    summary: dict[str, Any] | None = None
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                summary = loaded
        except Exception:
            summary = None

    final_meta = validate_ckpt_triplet(
        final_npz, expected_config_hash=expected_config_hash, require_resume_keys=False
    )
    latest_meta = validate_ckpt_triplet(
        latest_npz, expected_config_hash=expected_config_hash, require_resume_keys=True
    )

    is_complete = False
    if summary is not None and final_meta is not None:
        cfg_ok = summary.get("config_hash") == expected_config_hash
        id_ok = summary.get("run_id") in (None, run_id)
        loader_stats = summary.get("loader_stats") or {}
        yielded = int(loader_stats.get("total_packets_yielded", 0))
        pkts_ok = yielded >= int(effective_target_packets)
        steps_done = summary.get("steps_completed")
        steps_plan = summary.get("total_steps_planned")
        steps_ok = True
        if steps_done is not None and steps_plan is not None:
            steps_ok = int(steps_done) >= int(steps_plan) and int(steps_done) >= int(total_steps_planned)
        elif steps_done is not None:
            steps_ok = int(steps_done) >= int(total_steps_planned)
        if cfg_ok and id_ok and pkts_ok and steps_ok:
            is_complete = True

    resume_candidates: list[tuple[int, Path, dict[str, Any]]] = []
    if not is_complete:
        for cand_npz in (latest_npz, final_npz):
            c_meta = validate_ckpt_triplet(
                cand_npz, expected_config_hash=expected_config_hash, require_resume_keys=True
            )
            if c_meta is not None:
                resume_candidates.append((int(c_meta.get("step", 0)), cand_npz, c_meta))
    resume_candidates.sort(key=lambda x: x[0], reverse=True)
    resume_ckpt = resume_candidates[0][1] if resume_candidates else None
    resume_meta = resume_candidates[0][2] if resume_candidates else None

    return {
        "is_complete": is_complete,
        "summary": summary,
        "final_meta": final_meta,
        "latest_meta": latest_meta,
        "resume_ckpt": resume_ckpt,
        "resume_meta": resume_meta,
    }


def build_v4_train_argv(
    *,
    run_id: str,
    scale: str,
    seed: int,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    target_packets: int,
    max_steps: int,
    peak_lr: float,
    hf_cache_dir: str,
    ckpt_every: int,
    stop_after_steps: int,
    remote_out_dir: str,
    remote_resume_ckpt: str | None = None,
    log_every: int = 25,
    eval_every: int = 250,
    eval_batches: int = 8,
) -> list[str]:
    """Construct exact `scripts/train/v4_train.py` CLI argument vector."""
    argv = [
        "scripts/train/v4_train.py",
        "--profile",
        scale,
        "--run-id",
        run_id,
        "--seed",
        str(int(seed)),
        "--seq-len",
        str(int(seq_len)),
        "--batch-size",
        str(int(batch_size)),
        "--grad-accum",
        str(int(grad_accum)),
        "--target-packets",
        str(int(target_packets)),
        "--peak-lr",
        str(float(peak_lr)),
        "--cache-dir",
        hf_cache_dir,
        "--out-dir",
        remote_out_dir,
        "--ckpt-every",
        str(int(ckpt_every)),
        "--log-every",
        str(int(log_every)),
        "--eval-every",
        str(int(eval_every)),
        "--eval-batches",
        str(int(eval_batches)),
        "--gate2-receipt",
        "reports/v4/gate2_v4_data_and_codec_receipt.json",
        "--exclusion-manifest",
        "reports/v4/gate2_eval_exclusion_manifest.json",
    ]
    if int(max_steps) > 0:
        argv.extend(["--max-steps", str(int(max_steps))])
    if int(stop_after_steps) > 0:
        argv.extend(["--stop-after-steps", str(int(stop_after_steps))])
    if remote_resume_ckpt:
        argv.extend(["--resume-ckpt", remote_resume_ckpt])
    return argv


def _build_v4_code_tar(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in V4_TRAIN_BUNDLE_FILES:
            fp = repo_root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Required V4 bundle file missing: {fp}")
            data = fp.read_bytes()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
        for init_rel in V4_BUNDLE_SYNTHETIC_INITS:
            ti = tarfile.TarInfo(name=init_rel)
            ti.size = 0
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(b""))
    return buf.getvalue()


def _upload_file_verified(
    session_name: str,
    local_path: Path,
    remote_path: str,
    *,
    cfg_path: Path,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> str:
    """Upload a file (chunked if > 16 MiB) and verify remote SHA-256."""
    local_sha = _sha256_file(local_path)
    sz = local_path.stat().st_size
    if sz <= chunk_bytes:
        res = run_colab("upload", "-s", session_name, str(local_path), remote_path, cfg_path=cfg_path, timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"Upload failed for {local_path.name} -> {remote_path}: {res.stderr or res.stdout}")
    else:
        part_remotes: list[str] = []
        with local_path.open("rb") as fin:
            idx = 0
            while True:
                buf = fin.read(chunk_bytes)
                if not buf:
                    break
                with tempfile.NamedTemporaryFile(suffix=".part", delete=False) as tf:
                    tf.write(buf)
                    part_local = Path(tf.name)
                rem_part = f"/content/_up_part_{idx:04d}.bin"
                try:
                    up = run_colab("upload", "-s", session_name, str(part_local), rem_part, cfg_path=cfg_path, timeout=480)
                    if up.returncode != 0:
                        raise RuntimeError(f"Part upload failed for {rem_part}: {up.stderr or up.stdout}")
                    part_remotes.append(rem_part)
                finally:
                    part_local.unlink(missing_ok=True)
                idx += 1
        asm_py = (
            "import hashlib, os\n"
            f"dst = {remote_path!r}\n"
            f"parts = {json.dumps(part_remotes)}\n"
            "os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
            "h = hashlib.sha256()\n"
            "with open(dst, 'wb') as fout:\n"
            "    for pp in parts:\n"
            "        with open(pp, 'rb') as fin:\n"
            "            b = fin.read()\n"
            "        fout.write(b)\n"
            "        h.update(b)\n"
            "        os.remove(pp)\n"
            "print('UP_ASM_SHA', h.hexdigest(), flush=True)\n"
        )
        ar = _exec_short_py(session_name, asm_py, cfg_path=cfg_path, timeout=240)
        if ar.returncode != 0 or local_sha not in ar.stdout:
            raise RuntimeError(f"Remote assembly/SHA mismatch for {remote_path}: {ar.stderr or ar.stdout}")
        return local_sha

    chk_py = (
        "import hashlib, os\n"
        f"p = {remote_path!r}\n"
        "h = hashlib.sha256()\n"
        "with open(p, 'rb') as f:\n"
        "    for b in iter(lambda: f.read(1048576), b''): h.update(b)\n"
        "print('UP_SHA', h.hexdigest(), flush=True)\n"
    )
    cr = _exec_short_py(session_name, chk_py, cfg_path=cfg_path, timeout=120)
    if cr.returncode != 0 or local_sha not in cr.stdout:
        raise RuntimeError(f"Remote SHA-256 verification failed for {remote_path}: {cr.stderr or cr.stdout}")
    return local_sha


def _upload_resume_triplet(
    session_name: str,
    local_ckpt_npz: Path,
    remote_out_dir: str,
    *,
    cfg_path: Path,
    expected_config_hash: str,
) -> str:
    """Validate and upload all 3 mandatory resume siblings to `<remote_out_dir>`."""
    meta = validate_ckpt_triplet(
        local_ckpt_npz, expected_config_hash=expected_config_hash, require_resume_keys=True
    )
    if meta is None:
        raise RuntimeError(f"Incomplete or corrupted resume checkpoint triplet for {local_ckpt_npz}")
    p_npz, p_opt, p_meta = ckpt_triplet_paths(local_ckpt_npz)
    mkdir_py = f"import os; os.makedirs({remote_out_dir!r}, exist_ok=True); print('MKDIR_OK', flush=True)\n"
    mr = _exec_short_py(session_name, mkdir_py, cfg_path=cfg_path, timeout=60)
    if mr.returncode != 0:
        raise RuntimeError(f"Failed creating {remote_out_dir}: {mr.stderr or mr.stdout}")
    for src in (p_npz, p_opt, p_meta):
        _upload_file_verified(session_name, src, f"{remote_out_dir}/{src.name}", cfg_path=cfg_path)
    return f"{remote_out_dir}/{p_npz.name}"


def _download_small_if_exists(
    session_name: str,
    remote_path: str,
    local_path: Path,
    *,
    cfg_path: Path,
) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_local = local_path.with_suffix(local_path.suffix + ".part")
    try:
        res = run_colab("download", "-s", session_name, remote_path, str(tmp_local), cfg_path=cfg_path, timeout=120)
        if res.returncode == 0 and tmp_local.is_file() and tmp_local.stat().st_size > 0:
            tmp_local.replace(local_path)
            return True
    except Exception:
        pass
    tmp_local.unlink(missing_ok=True)
    return False


def _download_ckpt_triplet(
    session_name: str,
    remote_ckpt_npz: str,
    local_ckpt_npz: Path,
    *,
    cfg_path: Path,
    log_dir: Path,
    bal_start: float,
    max_spend_cu: float,
    t_alloc: float,
) -> bool:
    """Download all 3 siblings (`<ckpt>.npz`, `<ckpt>_opt.npz`, `<ckpt>.json`) and verify completeness."""
    rem_npz = Path(remote_ckpt_npz)
    rem_opt = str(rem_npz.with_name(rem_npz.stem + "_opt.npz"))
    rem_meta = str(rem_npz.with_suffix(".json"))
    loc_npz, loc_opt, loc_meta = ckpt_triplet_paths(local_ckpt_npz)

    ok_meta = _download_small_if_exists(session_name, rem_meta, loc_meta, cfg_path=cfg_path)
    if not ok_meta:
        return False
    ok_npz = _download_file_chunked_verified(
        session_name,
        remote_ckpt_npz,
        loc_npz,
        cfg_path=cfg_path,
        log_dir=log_dir,
        bal_start=bal_start,
        max_spend_cu=max_spend_cu,
        t_alloc=t_alloc,
    )
    ok_opt = _download_file_chunked_verified(
        session_name,
        rem_opt,
        loc_opt,
        cfg_path=cfg_path,
        log_dir=log_dir,
        bal_start=bal_start,
        max_spend_cu=max_spend_cu,
        t_alloc=t_alloc,
    )
    return bool(
        ok_npz
        and ok_opt
        and ok_meta
        and validate_ckpt_triplet(
            loc_npz, require_resume_keys=(local_ckpt_npz.name != "ckpt_final.npz")
        )
        is not None
    )


def _download_run_artifacts(
    session_name: str,
    *,
    remote_out_dir: str,
    local_run_dir: Path,
    cfg_path: Path,
    log_dir: Path,
    bal_start: float,
    max_spend_cu: float,
    t_alloc: float,
) -> dict[str, Any]:
    """Download `run_config.json`, `train_summary.json`, `train_metrics.jsonl`, and checkpoint triplets."""
    local_run_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("run_config.json", "train_summary.json", "train_metrics.jsonl"):
        _download_small_if_exists(
            session_name, f"{remote_out_dir}/{fname}", local_run_dir / fname, cfg_path=cfg_path
        )

    downloaded_ckpts: list[Path] = []
    for ckpt_name in ("ckpt_final.npz", "ckpt_latest.npz"):
        loc_ckpt = local_run_dir / ckpt_name
        if _download_ckpt_triplet(
            session_name,
            f"{remote_out_dir}/{ckpt_name}",
            loc_ckpt,
            cfg_path=cfg_path,
            log_dir=log_dir,
            bal_start=bal_start,
            max_spend_cu=max_spend_cu,
            t_alloc=t_alloc,
        ):
            downloaded_ckpts.append(loc_ckpt)

    chosen_ckpt = downloaded_ckpts[0] if downloaded_ckpts else None
    hashes: dict[str, str | None] = {"ckpt_sha256": None, "opt_sha256": None, "meta_sha256": None}
    if chosen_ckpt is not None:
        p_npz, p_opt, p_meta = ckpt_triplet_paths(chosen_ckpt)
        hashes = {
            "ckpt_sha256": _sha256_file(p_npz),
            "opt_sha256": _sha256_file(p_opt),
            "meta_sha256": _sha256_file(p_meta),
        }
    return {"chosen_ckpt": chosen_ckpt, "hashes": hashes}


def _invoke_detached_remote(
    session_name: str,
    script_body: str,
    *,
    tag: str,
    cfg_path: Path,
    log_dir: Path,
    bal_start: float,
    max_spend_cu: float,
    t_alloc_start: float,
    poll_interval_s: float,
    remote_cwd: str = REMOTE_REPO_DIR,
) -> tuple[int, str, bool]:
    kwargs: dict[str, Any] = {
        "tag": tag,
        "cfg_path": cfg_path,
        "log_dir": log_dir,
        "bal_start": bal_start,
        "max_spend_cu": max_spend_cu,
        "t_alloc_start": t_alloc_start,
        "poll_interval_s": poll_interval_s,
    }
    try:
        sig = inspect.signature(_run_detached_remote_script_with_polling)
        if "remote_cwd" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["remote_cwd"] = remote_cwd
    except (TypeError, ValueError):
        pass
    return _run_detached_remote_script_with_polling(session_name, script_body, **kwargs)


def _call_verified_stop(session_name: str, cfg_path: Path) -> bool:
    if verified_stop_session is _DEFAULT_VERIFIED_STOP:
        return bool(verified_stop_session(session_name, cfg_path, runner=run_colab))
    return bool(verified_stop_session(session_name, cfg_path))


def _ensure_session_stopped_and_zero_active(
    session_name: str,
    cfg_path: Path,
    *,
    allow_existing_assignment: bool,
) -> tuple[bool, int]:
    """Stop session with retries and poll `colab usage` until `Active assignments: 0` is verified."""
    stopped_ok = False
    for _ in range(3):
        try:
            if _call_verified_stop(session_name, cfg_path):
                stopped_ok = True
                break
        except Exception:
            pass
        time.sleep(2.0)

    active_count = -1
    for _ in range(3):
        try:
            usage = query_colab_usage(cfg_path)
            active_count = int(usage["active_assignments"])
            if active_count == 0:
                return stopped_ok, 0
        except Exception:
            pass
        if not stopped_ok:
            try:
                stopped_ok = _call_verified_stop(session_name, cfg_path)
            except Exception:
                pass
        time.sleep(2.0)

    if allow_existing_assignment and stopped_ok:
        return True, active_count
    return False, active_count


def _upload_hf_token_silently(session_name: str, hf_token: str | None, *, cfg_path: Path) -> None:
    """Upload HF token via ephemeral `0o600` temp file without logging/printing token bytes."""
    if not hf_token:
        return
    tf = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tok", delete=False)
    tmp_p = Path(tf.name)
    try:
        os.chmod(tmp_p, 0o600)
        tf.write(hf_token)
        tf.close()
        up = run_colab("upload", "-s", session_name, str(tmp_p), REMOTE_HF_TOKEN_PATH, cfg_path=cfg_path, timeout=120)
        if up.returncode != 0:
            raise RuntimeError("Failed uploading HF token credential file to remote runtime")
        _exec_short_py(
            session_name,
            f"import os\nif os.path.exists({REMOTE_HF_TOKEN_PATH!r}): os.chmod({REMOTE_HF_TOKEN_PATH!r}, 0o600)\n",
            cfg_path=cfg_path,
            timeout=60,
        )
    finally:
        tmp_p.unlink(missing_ok=True)


def _init_or_load_ledger(
    ledger_path: Path,
    *,
    stage: str,
    scale: str,
    backend: str,
    queue: list[str],
    reserve_cu: float,
    max_cu_budget: float,
    bal_now: float,
    resume: bool,
    cfg_hashes: dict[str, str],
) -> dict[str, Any]:
    prior: dict[str, Any] = {}
    if resume and ledger_path.is_file():
        try:
            loaded = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prior = loaded
        except Exception:
            prior = {}

    prior_runs = dict(prior.get("runs") or {})
    runs_out: dict[str, dict[str, Any]] = {}
    for rid, prev in prior_runs.items():
        if isinstance(prev, dict):
            runs_out[rid] = dict(prev)
    for rid in queue:
        existing = runs_out.get(rid, {})
        runs_out[rid] = {
            "status": existing.get("status", "pending"),
            "steps_completed": int(existing.get("steps_completed", 0)),
            "total_packets_yielded": int(existing.get("total_packets_yielded", 0)),
            "config_hash": existing.get("config_hash") or cfg_hashes[rid],
            "ckpt_path": existing.get("ckpt_path"),
            "ckpt_sha256": existing.get("ckpt_sha256"),
            "opt_sha256": existing.get("opt_sha256"),
            "meta_sha256": existing.get("meta_sha256"),
            "cu_spent": float(existing.get("cu_spent", 0.0)),
            "val_summary": dict(existing.get("val_summary") or {}),
            "error": existing.get("error"),
        }

    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "updated_at_utc": _utc_now_iso(),
        "stage": stage,
        "scale": scale,
        "backend": backend,
        "status": "running",
        "cu_balance_start": float(prior.get("cu_balance_start", bal_now)),
        "cu_balance_latest": float(bal_now),
        "cu_spent_sweep": float(prior.get("cu_spent_sweep", 0.0)),
        "measured_cu_per_100m_pos": prior.get("measured_cu_per_100m_pos"),
        "reserve_cu": float(reserve_cu),
        "max_cu_budget": float(max_cu_budget),
        "runs": runs_out,
    }


def _pause_sweep_for_budget(
    ledger: dict[str, Any],
    ledger_path: Path,
    *,
    remaining_run_ids: list[str],
    reason: str,
) -> dict[str, Any]:
    ledger["status"] = "cu_budget_paused"
    ledger["updated_at_utc"] = _utc_now_iso()
    for rid in remaining_run_ids:
        entry = ledger["runs"].get(rid)
        if entry is not None and entry.get("status") not in ("completed", "paused_slice"):
            entry["status"] = "cu_budget_paused"
            entry["error"] = reason
    atomic_write_json(ledger_path, ledger)
    print(json.dumps({"status": "cu_budget_paused", "reason": reason, "cu_balance_latest": ledger["cu_balance_latest"], "cu_spent_sweep": ledger["cu_spent_sweep"]}), flush=True)
    return ledger


def _estimate_remaining_cu(
    remaining_run_ids: list[str],
    ledger: dict[str, Any],
    *,
    target_packets: int,
    max_steps: int,
    pos_per_opt_step: int,
) -> float | None:
    rate_per_100m = ledger.get("measured_cu_per_100m_pos")
    if rate_per_100m is None or float(rate_per_100m) <= 0.0:
        return None
    eff_target = (int(max_steps) * pos_per_opt_step) if int(max_steps) > 0 else int(target_packets)
    tot = 0.0
    for rid in remaining_run_ids:
        done_pkts = int((ledger["runs"].get(rid) or {}).get("total_packets_yielded", 0))
        rem_pkts = max(0, eff_target - done_pkts)
        tot += (rem_pkts / 1e8) * float(rate_per_100m)
    return round(tot, 4)


def run_sweep(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Execute staged `V4-S3` sweep with budget guards, 3-sibling checkpoint sync, and verified teardown."""
    queue = resolve_stage_run_ids(args.stage, getattr(args, "run_ids", "") or "")
    cfg_path = Path(args.colab_config)
    checkpoint_root = Path(args.checkpoint_root)
    ledger_path = Path(args.ledger_path)
    log_dir = checkpoint_root / "_launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    hf_token = resolve_hf_token()

    cfg_hashes: dict[str, str] = {}
    steps_planned_map: dict[str, int] = {}
    pos_per_opt_step = 0
    for rid in queue:
        ch, tot_steps, pps = compute_v4_train_config_hash(
            scale=args.scale,
            run_id=rid,
            seed=args.seed,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            target_packets=args.target_packets,
            max_steps=args.max_steps,
            peak_lr=args.peak_lr,
        )
        cfg_hashes[rid] = ch
        steps_planned_map[rid] = tot_steps
        pos_per_opt_step = pps

    usage_init = query_colab_usage(cfg_path)
    bal_now = float(usage_init["balance_cu"])
    active_now = int(usage_init["active_assignments"])

    ledger = _init_or_load_ledger(
        ledger_path,
        stage=args.stage,
        scale=args.scale,
        backend=args.backend,
        queue=queue,
        reserve_cu=args.reserve_cu,
        max_cu_budget=args.max_cu_budget,
        bal_now=bal_now,
        resume=bool(args.resume),
        cfg_hashes=cfg_hashes,
    )

    if active_now > 0 and not args.allow_existing_assignment:
        msg = f"Refusing launch: Active assignments={active_now} > 0 without --allow-existing-assignment"
        ledger["status"] = "failed"
        ledger["updated_at_utc"] = _utc_now_iso()
        atomic_write_json(ledger_path, ledger)
        raise BudgetGuardError(msg)

    if args.dry_run:
        effective_target = (int(args.max_steps) * pos_per_opt_step) if int(args.max_steps) > 0 else int(args.target_packets)
        for rid in queue:
            st = inspect_local_run_state(
                checkpoint_root / rid,
                run_id=rid,
                expected_config_hash=cfg_hashes[rid],
                effective_target_packets=effective_target,
                total_steps_planned=steps_planned_map[rid],
            )
            if args.resume and st["is_complete"]:
                ledger["runs"][rid]["status"] = "completed"
        ledger["status"] = "dry_run"
        ledger["updated_at_utc"] = _utc_now_iso()
        atomic_write_json(ledger_path, ledger)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "stage": args.stage,
                    "backend": args.backend,
                    "queue": queue,
                    "balance_cu": bal_now,
                    "reserve_cu": args.reserve_cu,
                    "active_assignments": active_now,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0, ledger

    if (bal_now - float(args.reserve_cu)) <= 0.0:
        _pause_sweep_for_budget(
            ledger,
            ledger_path,
            remaining_run_ids=queue,
            reason=f"Current balance {bal_now:.2f} CU <= reserve_cu {args.reserve_cu:.2f} CU",
        )
        return 2, ledger

    if float(ledger["cu_spent_sweep"]) >= float(args.max_cu_budget):
        _pause_sweep_for_budget(
            ledger,
            ledger_path,
            remaining_run_ids=queue,
            reason=f"cu_spent_sweep {ledger['cu_spent_sweep']:.2f} CU >= max_cu_budget {args.max_cu_budget:.2f} CU",
        )
        return 2, ledger

    code_tar: bytes | None = None
    effective_target = (int(args.max_steps) * pos_per_opt_step) if int(args.max_steps) > 0 else int(args.target_packets)

    for idx, run_id in enumerate(queue):
        local_run_dir = checkpoint_root / run_id
        run_state = inspect_local_run_state(
            local_run_dir,
            run_id=run_id,
            expected_config_hash=cfg_hashes[run_id],
            effective_target_packets=effective_target,
            total_steps_planned=steps_planned_map[run_id],
        )

        if args.resume and run_state["is_complete"]:
            summ = run_state["summary"] or {}
            final_npz = local_run_dir / "ckpt_final.npz"
            p_npz, p_opt, p_meta = ckpt_triplet_paths(final_npz)
            entry = ledger["runs"][run_id]
            entry.update(
                {
                    "status": "completed",
                    "steps_completed": int(summ.get("steps_completed", steps_planned_map[run_id])),
                    "total_packets_yielded": int((summ.get("loader_stats") or {}).get("total_packets_yielded", 0)),
                    "config_hash": cfg_hashes[run_id],
                    "ckpt_path": str(p_npz),
                    "ckpt_sha256": _sha256_file(p_npz),
                    "opt_sha256": _sha256_file(p_opt),
                    "meta_sha256": _sha256_file(p_meta),
                    "val_summary": dict(summ.get("final_dev_eval") or {}),
                    "error": None,
                }
            )
            ledger["updated_at_utc"] = _utc_now_iso()
            atomic_write_json(ledger_path, ledger)
            print(f"[V4_S3 RESUME] Skipping completed run {run_id}", flush=True)
            continue

        # Pre-run live usage & budget guard (including post-A0 projection!)
        usage_pre = query_colab_usage(cfg_path)
        bal_pre = float(usage_pre["balance_cu"])
        active_pre = int(usage_pre["active_assignments"])
        ledger["cu_balance_latest"] = bal_pre

        if active_pre > 0 and not args.allow_existing_assignment:
            msg = f"Refusing launch before {run_id}: Active assignments={active_pre} > 0"
            ledger["status"] = "failed"
            ledger["runs"][run_id]["status"] = "failed"
            ledger["runs"][run_id]["error"] = msg
            ledger["updated_at_utc"] = _utc_now_iso()
            atomic_write_json(ledger_path, ledger)
            raise BudgetGuardError(msg)

        remaining_ids = queue[idx:]
        if (bal_pre - float(args.reserve_cu)) <= 0.0:
            _pause_sweep_for_budget(
                ledger,
                ledger_path,
                remaining_run_ids=remaining_ids,
                reason=f"Current balance {bal_pre:.2f} CU <= reserve_cu {args.reserve_cu:.2f} CU",
            )
            return (2 if idx == 0 else 0), ledger

        if float(ledger["cu_spent_sweep"]) >= float(args.max_cu_budget):
            _pause_sweep_for_budget(
                ledger,
                ledger_path,
                remaining_run_ids=remaining_ids,
                reason=f"cu_spent_sweep {ledger['cu_spent_sweep']:.2f} >= max_cu_budget {args.max_cu_budget:.2f}",
            )
            return (2 if idx == 0 else 0), ledger

        proj_rem = _estimate_remaining_cu(
            remaining_ids,
            ledger,
            target_packets=args.target_packets,
            max_steps=args.max_steps,
            pos_per_opt_step=pos_per_opt_step,
        )
        if proj_rem is not None and proj_rem > (bal_pre - float(args.reserve_cu)):
            _pause_sweep_for_budget(
                ledger,
                ledger_path,
                remaining_run_ids=remaining_ids,
                reason=(
                    f"Projected remaining cost {proj_rem:.2f} CU > available "
                    f"{bal_pre - float(args.reserve_cu):.2f} CU (balance {bal_pre:.2f} - reserve {args.reserve_cu:.2f})"
                ),
            )
            return (2 if idx == 0 else 0), ledger

        if code_tar is None:
            code_tar = _build_v4_code_tar(_REPO_ROOT)

        session_name = f"{args.session_prefix}_{run_id.lower()[:16]}_{int(time.time()) % 100000}"
        remote_out_dir = f"{REMOTE_OUT_ROOT}/{run_id}"
        accel = BACKEND_TO_ACCEL[args.backend]
        fallbacks = BACKEND_FALLBACKS[args.backend]
        per_run_cap = min(
            float(args.per_run_max_cu),
            max(1.0, float(args.max_cu_budget) - float(ledger["cu_spent_sweep"])),
            max(1.0, bal_pre - float(args.reserve_cu)),
        )

        ledger["runs"][run_id]["status"] = "running"
        ledger["runs"][run_id]["error"] = None
        ledger["updated_at_utc"] = _utc_now_iso()
        atomic_write_json(ledger_path, ledger)

        created = False
        t_alloc = time.monotonic()
        run_err: str | None = None
        tripped = False
        rc = 1

        try:
            allocate_colab_session_safe(
                session_name,
                accel,
                cfg_path,
                max_attempts=4,
                sleep_s=15.0,
                fallback_accels=fallbacks,
            )
            created = True
            t_alloc = time.monotonic()

            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf_tmp:
                tf_tmp.write(code_tar)
                tar_tmp_path = Path(tf_tmp.name)
            try:
                up = run_colab(
                    "upload", "-s", session_name, str(tar_tmp_path), "/content/slwm_v4_code.tar.gz", cfg_path=cfg_path, timeout=180
                )
                if up.returncode != 0:
                    raise RuntimeError(f"Code bundle upload failed: {up.stderr or up.stdout}")
            finally:
                tar_tmp_path.unlink(missing_ok=True)

            _upload_hf_token_silently(session_name, hf_token, cfg_path=cfg_path)

            prep_py = (
                "import os, subprocess, sys, tarfile\n"
                f"for d in ({REMOTE_REPO_DIR!r}, {remote_out_dir!r}, {args.hf_cache_dir!r}, '/content/xla'):\n"
                "    os.makedirs(d, exist_ok=True)\n"
                f"with tarfile.open('/content/slwm_v4_code.tar.gz', 'r:gz') as tf:\n"
                f"    tf.extractall({REMOTE_REPO_DIR!r})\n"
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'optax', 'huggingface_hub'], check=True)\n"
                "import jax\n"
                "print('V4_S3_PREP_OK', jax.__version__, [str(d) for d in jax.devices()], flush=True)\n"
            )
            pr = _exec_short_py(session_name, prep_py, cfg_path=cfg_path, timeout=420)
            if pr.returncode != 0 or "V4_S3_PREP_OK" not in pr.stdout:
                raise RuntimeError(f"Remote prep failed (rc={pr.returncode}): {(pr.stderr or pr.stdout)[-400:]}")

            remote_resume_ckpt: str | None = None
            if args.resume and run_state["resume_ckpt"] is not None:
                remote_resume_ckpt = _upload_resume_triplet(
                    session_name,
                    run_state["resume_ckpt"],
                    remote_out_dir,
                    cfg_path=cfg_path,
                    expected_config_hash=cfg_hashes[run_id],
                )

            argv = build_v4_train_argv(
                run_id=run_id,
                scale=args.scale,
                seed=args.seed,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                target_packets=args.target_packets,
                max_steps=args.max_steps,
                peak_lr=args.peak_lr,
                hf_cache_dir=args.hf_cache_dir,
                ckpt_every=args.ckpt_every,
                stop_after_steps=args.stop_after_steps,
                remote_out_dir=remote_out_dir,
                remote_resume_ckpt=remote_resume_ckpt,
                log_every=args.log_every,
                eval_every=args.eval_every,
                eval_batches=args.eval_batches,
            )

            run_py = (
                "import os, sys, traceback\n"
                "from pathlib import Path\n"
                f"tok_p = Path({REMOTE_HF_TOKEN_PATH!r})\n"
                "_hf_tok = ''\n"
                "if tok_p.is_file():\n"
                "    _hf_tok = tok_p.read_text(encoding='utf-8').strip()\n"
                "    if _hf_tok:\n"
                "        os.environ['HF_TOKEN'] = _hf_tok\n"
                "        os.environ['HUGGING_FACE_HUB_TOKEN'] = _hf_tok\n"
                "class _RemoteRedact:\n"
                "    def __init__(self, s, sec): self._s, self._sec = s, sec\n"
                "    def write(self, d):\n"
                "        if isinstance(d, str) and self._sec: d = d.replace(self._sec, '[REDACTED_HF_TOKEN]')\n"
                "        return self._s.write(d)\n"
                "    def flush(self): self._s.flush()\n"
                "    def __getattr__(self, n): return getattr(self._s, n)\n"
                "if _hf_tok:\n"
                "    sys.stdout = _RemoteRedact(sys.stdout, _hf_tok)\n"
                "    sys.stderr = _RemoteRedact(sys.stderr, _hf_tok)\n"
                "os.environ['JAX_COMPILATION_CACHE_DIR'] = '/content/xla'\n"
                "os.environ['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] = '1'\n"
                f"os.chdir({REMOTE_REPO_DIR!r})\n"
                f"if {REMOTE_REPO_DIR!r} not in sys.path:\n"
                f"    sys.path.insert(0, {REMOTE_REPO_DIR!r})\n"
                f"sys.argv = {json.dumps(argv)}\n"
                "try:\n"
                "    from scripts.train import v4_train\n"
                "    v4_train.main()\n"
                "    print('V4_S3_TRAIN_DONE', flush=True)\n"
                "except BaseException:\n"
                "    tb = traceback.format_exc()\n"
                "    if _hf_tok: tb = tb.replace(_hf_tok, '[REDACTED_HF_TOKEN]')\n"
                "    sys.stderr.write(tb)\n"
                "    sys.stderr.flush()\n"
                "    sys.exit(1)\n"
            )

            with _redacting_stdio_and_logs(hf_token, log_dir):
                rc, out_tail, tripped = _invoke_detached_remote(
                    session_name,
                    run_py,
                    tag=f"v4_s3_{run_id}",
                    cfg_path=cfg_path,
                    log_dir=log_dir,
                    bal_start=bal_pre,
                    max_spend_cu=per_run_cap,
                    t_alloc_start=t_alloc,
                    poll_interval_s=args.poll_interval_s,
                    remote_cwd=REMOTE_REPO_DIR,
                )
            if out_tail:
                print(redact_secret(out_tail[-1500:], hf_token), flush=True)
            if rc != 0 and not tripped:
                run_err = redact_secret(f"Remote training failed rc={rc}", hf_token)
        except Exception as exc:
            run_err = redact_secret(f"{type(exc).__name__}: {exc}", hf_token)
        finally:
            with _redacting_stdio_and_logs(hf_token, log_dir):
                dl_info: dict[str, Any] = {"chosen_ckpt": None, "hashes": {"ckpt_sha256": None, "opt_sha256": None, "meta_sha256": None}}
                if created:
                    try:
                        dl_info = _download_run_artifacts(
                            session_name,
                            remote_out_dir=remote_out_dir,
                            local_run_dir=local_run_dir,
                            cfg_path=cfg_path,
                            log_dir=log_dir,
                            bal_start=bal_pre,
                            max_spend_cu=per_run_cap,
                            t_alloc=t_alloc,
                        )
                    except Exception as dl_exc:
                        dl_msg = redact_secret(f"Download error: {dl_exc}", hf_token)
                        run_err = f"{run_err}; {dl_msg}" if run_err else dl_msg

                    try:
                        _exec_short_py(
                            session_name,
                            f"import os\nif os.path.exists({REMOTE_HF_TOKEN_PATH!r}): os.remove({REMOTE_HF_TOKEN_PATH!r})\n",
                            cfg_path=cfg_path,
                            timeout=30,
                        )
                    except Exception:
                        pass

                    stopped_ok, active_after = _ensure_session_stopped_and_zero_active(
                        session_name,
                        cfg_path,
                        allow_existing_assignment=bool(args.allow_existing_assignment),
                    )
                    if not stopped_ok or (not args.allow_existing_assignment and active_after != 0):
                        dangling_msg = f"CRITICAL: Session {session_name!r} dangling (stopped_ok={stopped_ok}, active_assignments={active_after})"
                        ledger["status"] = "failed"
                        ledger["runs"][run_id]["status"] = "failed"
                        ledger["runs"][run_id]["error"] = dangling_msg
                        ledger["updated_at_utc"] = _utc_now_iso()
                        atomic_write_json(ledger_path, ledger)
                        raise DanglingAssignmentError(dangling_msg)

        # Reconcile post-run CU spend & metrics
        try:
            usage_post = query_colab_usage(cfg_path)
            bal_post = float(usage_post["balance_cu"])
        except Exception:
            bal_post = bal_pre
        run_cu_spent = round(max(0.0, bal_pre - bal_post), 4)
        ledger["cu_balance_latest"] = bal_post
        ledger["cu_spent_sweep"] = round(float(ledger["cu_spent_sweep"]) + run_cu_spent, 4)

        post_state = inspect_local_run_state(
            local_run_dir,
            run_id=run_id,
            expected_config_hash=cfg_hashes[run_id],
            effective_target_packets=effective_target,
            total_steps_planned=steps_planned_map[run_id],
        )
        summ_post = post_state["summary"] or {}
        prev_pkts = int(ledger["runs"][run_id].get("total_packets_yielded", 0))
        new_pkts = int((summ_post.get("loader_stats") or {}).get("total_packets_yielded", prev_pkts))
        new_steps = int(summ_post.get("steps_completed", ledger["runs"][run_id].get("steps_completed", 0)))
        chosen_ckpt = dl_info["chosen_ckpt"] or post_state["resume_ckpt"] or (
            (local_run_dir / "ckpt_final.npz") if (local_run_dir / "ckpt_final.npz").is_file() else None
        )
        hashes = dl_info["hashes"]
        if chosen_ckpt is not None and hashes["ckpt_sha256"] is None:
            p_npz, p_opt, p_meta = ckpt_triplet_paths(chosen_ckpt)
            if p_npz.is_file() and p_opt.is_file() and p_meta.is_file():
                hashes = {
                    "ckpt_sha256": _sha256_file(p_npz),
                    "opt_sha256": _sha256_file(p_opt),
                    "meta_sha256": _sha256_file(p_meta),
                }

        if post_state["is_complete"] and run_err is None and not tripped:
            run_status = "completed"
        elif tripped:
            run_status = "cu_budget_paused"
        elif run_err is not None:
            run_status = "failed"
        elif new_steps > 0 and new_steps < steps_planned_map[run_id]:
            run_status = "paused_slice"
        else:
            run_status = "failed" if rc != 0 else "completed"

        entry = ledger["runs"][run_id]
        entry["status"] = run_status
        entry["steps_completed"] = new_steps
        entry["total_packets_yielded"] = new_pkts
        entry["config_hash"] = cfg_hashes[run_id]
        entry["ckpt_path"] = str(chosen_ckpt) if chosen_ckpt is not None else entry.get("ckpt_path")
        entry["ckpt_sha256"] = hashes["ckpt_sha256"] or entry.get("ckpt_sha256")
        entry["opt_sha256"] = hashes["opt_sha256"] or entry.get("opt_sha256")
        entry["meta_sha256"] = hashes["meta_sha256"] or entry.get("meta_sha256")
        entry["cu_spent"] = round(float(entry.get("cu_spent", 0.0)) + run_cu_spent, 4)
        entry["val_summary"] = dict(summ_post.get("final_dev_eval") or entry.get("val_summary") or {})
        entry["error"] = run_err

        # Calibrate empirical CU per 100M positions (preferring A0 or first completed/progressed run)
        pkts_delta = max(0, new_pkts - prev_pkts)
        if run_cu_spent > 0.0 and pkts_delta > 0:
            measured_rate = round(run_cu_spent / (pkts_delta / 1e8), 4)
            if run_id == "A0_3to1_single_bank" or ledger.get("measured_cu_per_100m_pos") is None:
                ledger["measured_cu_per_100m_pos"] = measured_rate

        ledger["updated_at_utc"] = _utc_now_iso()
        atomic_write_json(ledger_path, ledger)

        if tripped:
            _pause_sweep_for_budget(
                ledger,
                ledger_path,
                remaining_run_ids=queue[idx + 1 :],
                reason=f"Budget watchdog tripped during {run_id}",
            )
            return 0, ledger

        if run_status == "failed":
            ledger["status"] = "failed"
            ledger["updated_at_utc"] = _utc_now_iso()
            atomic_write_json(ledger_path, ledger)
            return 1, ledger

    all_done = all(ledger["runs"][rid]["status"] == "completed" for rid in queue)
    ledger["status"] = "completed" if all_done else "paused_slice"
    ledger["updated_at_utc"] = _utc_now_iso()
    atomic_write_json(ledger_path, ledger)
    return 0, ledger


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SLWM-v4 V4-S3 Colab Multi-Run Sweep Launcher & Resume Manager.")
    ap.add_argument("--stage", type=str, default="s3_a", choices=("s3_a", "s3_b", "s3_c", "all", "custom"))
    ap.add_argument("--run-ids", type=str, default="", help="Comma-separated run IDs (for --stage custom).")
    ap.add_argument("--scale", type=str, default="discovery_45m")
    ap.add_argument("--backend", type=str, default="tpu_v6e", choices=BACKEND_CHOICES)
    ap.add_argument("--max-cu-budget", type=float, default=380.0)
    ap.add_argument("--reserve-cu", type=float, default=50.0)
    ap.add_argument("--per-run-max-cu", type=float, default=45.0)
    ap.add_argument("--hf-cache-dir", type=str, default="/content/hf_cache")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--stop-after-steps", type=int, default=0)
    ap.add_argument("--checkpoint-root", type=Path, default=Path(".ops/v4_s3_checkpoints"))
    ap.add_argument("--ledger-path", type=Path, default=Path("reports/v4/s3_sweep_status.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-existing-assignment", action="store_true")
    # Training hyperparameters matching v4_train.py defaults
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--target-packets", type=int, default=450_000_000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--peak-lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--poll-interval-s", type=float, default=45.0)
    ap.add_argument("--colab-config", type=Path, default=Path(".ops/colab-config.json"))
    ap.add_argument("--session-prefix", type=str, default="slwm_v4_s3")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    try:
        rc, _ = run_sweep(args)
        return int(rc)
    except (BudgetGuardError, DanglingAssignmentError, ValueError) as exc:
        msg = redact_secret(str(exc), resolve_hf_token())
        print(f"[V4_S3 ERROR] {msg}", file=sys.stderr, flush=True)
        return 2 if isinstance(exc, BudgetGuardError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
