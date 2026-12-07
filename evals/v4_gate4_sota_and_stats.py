"""SLWM-v4 Gate 4 Track 3: Dual-Track SOTA Comparators, Hierarchical Cluster CIs, Z_v4 & Promotion Gates.

Implements `docs/research/slwm_v4_gate1_spec.md §5.3 & §6` and `AGENTS.md §4.1 & §12`:
  1. Standardized Dual-Track comparator registry & ingestion (`MMAudio (157M)`, `SynchFormer`,
     `CLAP`, `ImageBind`, matched `V4` arms `A0`/`B0_v3_ref`/`B1_sw_gqa`, `trivial_copy_retrieval`,
     and `evals/v3_external_sota_suite.py` / `evals/v3_sota_benchmarks.py` bridges) carrying explicit
     `Core` vs `Strict System` params, streaming `MiB`, per-tick latency, and upstream provenance.
  2. Hierarchical seed + source/scene-cluster bootstrap 95% CIs (`evals/v3_gate4_stats_report.py`
     pattern + Advisory `A2` automatic small-cluster warning whenever `n_clusters < 10`, catching
     `EPIC-100` `2/3` and `HoloAssist` `8/3`).
  3. Exact equal-weighted 4-pillar composite:
       `Z_v4 = 0.25*Z_sync + 0.25*Z_2min + 0.25*Z_rob + 0.25*Z_lang`,
     `V4-S3` single-factor promotion (`delta_Z_v4 >= +0.15 SD` or `>= +5%` target pillar win AND
     zero regression `> 1.0%` rel / `> 0.015` abs on 4 protected floors), `C5`/`C6` retirement margin
     (`>= +2.0%` rel on `>= 2/4` pillars vs `A0`, `B1`, AND `B0` at `<= 1.10x` state bytes and
     `<= 1.15x` latency), and Gate 4 capability floors -> `promotion_verdict`
     (`PASS` / `FAIL` / `FALSIFIED_DO_NOT_PROMOTE`).
"""

from __future__ import annotations

import math
import random
from typing import Any, Mapping

import numpy as np

from evals.v3_gate4_stats_report import _mean, _se
import jax
from models.v4.model import (
    FROZEN_CODEC_PARAMS_MIMI,
    FROZEN_CODEC_PARAMS_WAN21,
    FROZEN_CODEC_STATE_BYTES_BIDIR_BF16,
    init_v4_edge_params,
    summarize_v4_accounting,
)
from models.v4.heads import init_v4_heads_params
from models.v4.spec import (
    SLWMv4Spec,
    V4_S3_DISCOVERY_RUN_IDS,
    count_tree_params,
    make_slwm_v4_spec,
)

PILLAR_METRIC_SPEC: dict[str, tuple[tuple[str, str], ...]] = {
    "Z_sync": (
        ("synchformer_desync_sec", "lower"),
        ("onset_f1_20ms", "higher"),
        ("fad", "lower"),
    ),
    "Z_2min": (
        ("fvd_60_120s", "lower"),
        ("dinov2_drift_60_120s", "lower"),
        ("reid_gt30s", "higher"),
    ),
    "Z_rob": (
        ("aloha_stage2", "higher"),
        ("aloha_stage3", "higher"),
        ("kendall_tau", "higher"),
        ("droid_auroc", "higher"),
    ),
    "Z_lang": (
        ("wt103_nll", "lower"),
        ("lambada_acc", "higher"),
    ),
}

DEFAULT_V4_S3_CORE_LATENCY_MS: dict[str, float] = {
    "A0_3to1_single_bank": 42.0,
    "B1_sw_gqa": 44.0,
    "B0_v3_ref": 98.0,
    "C5_routed_2bank": 45.0,
    "C6_routed_4bank": 46.5,
}


# ---------------------------------------------------------------------------
# 1. Dual-Track SOTA & Baseline Comparator Registry
# ---------------------------------------------------------------------------


def build_external_sota_registry() -> dict[str, dict[str, Any]]:
    """Pre-registered Dual-Track metadata for external SOTA and trivial comparators (`AGENTS.md §4.1`)."""
    frozen_v4_codecs = FROZEN_CODEC_PARAMS_WAN21 + FROZEN_CODEC_PARAMS_MIMI
    frozen_v4_mib = round(FROZEN_CODEC_STATE_BYTES_BIDIR_BF16 / (1024.0**2), 4)
    return {
        "MMAudio (157M)": {
            "comparator_id": "mmaudio_157m",
            "category": "external_sota_av_foley",
            "accounting_mode": "strict_system_comparison",
            "core_params": 157_000_000,
            "trainable_params": 157_000_000,
            "frozen_codec_params": 0,
            "strict_system_total_params": 157_000_000,
            "core_state_mib": None,
            "strict_system_state_mib": None,
            "causal_o1_streaming": False,
            "per_tick_latency_ms": None,
            "provenance": "chengxu/MMAudio (157M; VGGSound + AudioCaps + CLIP/SynchFormer pretraining; non-streaming bidirectional window)",
        },
        "SynchFormer": {
            "comparator_id": "synchformer",
            "category": "external_sota_av_sync",
            "accounting_mode": "strict_system_comparison",
            "core_params": 237_000_000,
            "trainable_params": 237_000_000,
            "frozen_codec_params": 0,
            "strict_system_total_params": 237_000_000,
            "core_state_mib": None,
            "strict_system_state_mib": None,
            "causal_o1_streaming": False,
            "per_tick_latency_ms": None,
            "provenance": "v-iashin/SynchFormer (AudioSet + VGGSound; segmented temporal sync classifier)",
        },
        "CLAP": {
            "comparator_id": "clap",
            "category": "external_audio_text_encoder",
            "accounting_mode": "strict_system_comparison",
            "core_params": 153_000_000,
            "trainable_params": 153_000_000,
            "frozen_codec_params": 0,
            "strict_system_total_params": 153_000_000,
            "core_state_mib": None,
            "strict_system_state_mib": None,
            "causal_o1_streaming": False,
            "per_tick_latency_ms": None,
            "provenance": "LAION-AI/CLAP (LAION-Audio-630K + AudioSet)",
        },
        "ImageBind": {
            "comparator_id": "imagebind",
            "category": "external_multimodal_alignment",
            "accounting_mode": "strict_system_comparison",
            "core_params": 1_200_000_000,
            "trainable_params": 1_200_000_000,
            "frozen_codec_params": 0,
            "strict_system_total_params": 1_200_000_000,
            "core_state_mib": None,
            "strict_system_state_mib": None,
            "causal_o1_streaming": False,
            "per_tick_latency_ms": None,
            "provenance": "Meta ImageBind (1.2B; Audioset/Ego4D/ImageNet/etc. joint embedding)",
        },
        "Trivial Copy/Retrieval Baseline": {
            "comparator_id": "trivial_copy_retrieval",
            "category": "trivial_baseline",
            "accounting_mode": "core_and_strict_system",
            "core_params": 0,
            "trainable_params": 0,
            "frozen_codec_params": frozen_v4_codecs,
            "strict_system_total_params": frozen_v4_codecs,
            "core_state_mib": 0.0,
            "strict_system_state_mib": frozen_v4_mib,
            "causal_o1_streaming": True,
            "per_tick_latency_ms": 0.1,
            "provenance": "Deterministic last-observed-frame/audio repeat + nearest-neighbor train retrieval + hold-pose null",
        },
    }


_EDGE_HEADS_PARAM_CACHE: dict[tuple[Any, ...], int] = {}


def infer_v4_profile_from_spec(spec: SLWMv4Spec) -> str:
    """Infer canonical SLWM-v4 scale profile name from `SLWMv4Spec`."""
    for p in ("tiny_unit", "discovery_45m", "confirmation_150m", "scale_700m", "scale_1p3b"):
        if str(spec.name).startswith(p):
            return p
    d_map = {128: "tiny_unit", 512: "discovery_45m", 896: "confirmation_150m", 1536: "scale_700m", 2048: "scale_1p3b"}
    return d_map.get(int(spec.d_model), "discovery_45m")


def compute_edge_and_heads_param_count(spec: SLWMv4Spec) -> int:
    """Compute exact edge + heads trainable parameter count for `spec` with zero array allocation."""
    key_t = (
        spec.d_model,
        spec.d_base,
        spec.video_flow_dim,
        spec.video_flow_layers,
        spec.video_head_type,
        spec.audio_depth_dim,
        spec.audio_depth_layers,
        spec.audio_depth_heads,
        spec.audio_head_type,
        spec.use_jepa_sync,
        spec.jepa_proj_dim,
        spec.use_policy_commit_gate,
        spec.policy_hidden_dim,
    )
    if key_t not in _EDGE_HEADS_PARAM_CACHE:
        k = jax.random.PRNGKey(0)
        edge_shape = jax.eval_shape(lambda kk: init_v4_edge_params(kk, spec), k)
        heads_shape = jax.eval_shape(lambda kk: init_v4_heads_params(kk, spec), k)
        _EDGE_HEADS_PARAM_CACHE[key_t] = count_tree_params(edge_shape) + count_tree_params(heads_shape)
    return _EDGE_HEADS_PARAM_CACHE[key_t]


def build_v4_arm_comparator_record(
    run_id: str,
    *,
    profile: str = "discovery_45m",
    metrics: dict[str, float] | None = None,
    per_tick_latency_ms: float | None = None,
    edge_plus_heads_params: int | None = None,
) -> dict[str, Any]:
    """Build exact Dual-Track comparator metadata for any `V4` arm (`A0`, `B0_v3_ref`, `B1_sw_gqa`, `C5`, ...)."""
    spec: SLWMv4Spec = make_slwm_v4_spec(profile=profile, run_id=run_id)
    acct = summarize_v4_accounting(spec)
    core_p = int(acct["core_params_analytic"])
    eh_p = int(edge_plus_heads_params) if edge_plus_heads_params is not None else compute_edge_and_heads_param_count(spec)
    trainable_est = core_p + eh_p
    frozen_p = int(acct["frozen_codec_params_total"])
    m_dict = dict(metrics or {})
    if per_tick_latency_ms is not None:
        lat = float(per_tick_latency_ms)
    elif "mean_ms_per_heartbeat" in m_dict and m_dict["mean_ms_per_heartbeat"] is not None:
        lat = float(m_dict["mean_ms_per_heartbeat"])
    elif "per_tick_latency_ms" in m_dict and m_dict["per_tick_latency_ms"] is not None:
        lat = float(m_dict["per_tick_latency_ms"])
    else:
        lat = DEFAULT_V4_S3_CORE_LATENCY_MS.get(run_id, 50.0)
    return {
        "comparator_id": run_id,
        "category": "matched_v4_arm",
        "accounting_mode": "core_and_strict_system",
        "profile": profile,
        "backbone_family": spec.backbone_family,
        "core_params": core_p,
        "core_params_active": int(acct["core_params_active_analytic"]),
        "edge_plus_heads_params": eh_p,
        "trainable_params": trainable_est,
        "frozen_codec_params": frozen_p,
        "strict_system_total_params": trainable_est + frozen_p,
        "core_state_bytes_b1": int(acct["core_state_bytes_b1_analytic"]),
        "core_state_mib": float(acct["core_state_mib_b1"]),
        "strict_system_state_mib": float(acct["strict_system_state_mib_b1"]),
        "causal_o1_streaming": True,
        "per_tick_latency_ms": float(lat),
        "provenance": f"SLWM-v4 {profile} ({run_id}); frozen Wan 2.1 (126.89M) + Kyutai Mimi 16-RVQ (79.31M)",
        "metrics": m_dict,
    }


def ingest_v3_comparator_results(v3_receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Ingest `evals/v3_external_sota_suite.py` / `evals/v3_sota_benchmarks.py` receipts into V4 Dual-Track format."""
    fe = v3_receipt.get("frozen_evaluations", {})
    sealed = fe.get("sealed_test", {})
    wt = sealed.get("wikitext103_test", fe.get("wikitext103_val", {}))
    lam = sealed.get("lambada_openai_test_full", {})
    rob = sealed.get("robotics_test_action_intervention", fe.get("robotics_dev_action_intervention", {}))
    return {
        "comparator_id": str(v3_receipt.get("backbone", "B0_v3_ref")),
        "seed": v3_receipt.get("seed"),
        "core_params": v3_receipt.get("trainable_core_params"),
        "core_state_bytes_b1": v3_receipt.get("core_streaming_state_bytes_b1"),
        "metrics": {
            "wt103_bpb": wt.get("bits_per_byte"),
            "wt103_ppl": wt.get("approx_word_perplexity"),
            "lambada_acc": lam.get("final_word_exact_match_acc"),
            "robotics_video_huber": rob.get("paired_next_video_huber"),
        },
        "source_schema": "slwm_v3_receipt",
    }


def assemble_comparator_table(
    observed_arms: Mapping[str, Mapping[str, Any]],
    *,
    external_metrics: Mapping[str, Mapping[str, float]] | None = None,
    profile: str = "discovery_45m",
) -> dict[str, dict[str, Any]]:
    """Assemble standardized Dual-Track comparator registry merging external SOTA + matched V4 arms."""
    table = build_external_sota_registry()
    ext = external_metrics or {}
    for ext_name, row in table.items():
        cid = row["comparator_id"]
        if ext_name in ext:
            row["metrics"] = dict(ext[ext_name])
        elif cid in ext:
            row["metrics"] = dict(ext[cid])
        else:
            row["metrics"] = {}

    for rid in ("A0_3to1_single_bank", "B1_sw_gqa", "B0_v3_ref"):
        obs = observed_arms.get(rid, {})
        rec = build_v4_arm_comparator_record(
            rid,
            profile=profile,
            metrics=dict(obs.get("metrics", obs)) if isinstance(obs, Mapping) else {},
            per_tick_latency_ms=obs.get("per_tick_latency_ms") if isinstance(obs, Mapping) else None,
        )
        table[rid] = rec

    for rid, obs in observed_arms.items():
        if rid in table:
            continue
        if rid in V4_S3_DISCOVERY_RUN_IDS:
            table[rid] = build_v4_arm_comparator_record(
                rid,
                profile=profile,
                metrics=dict(obs.get("metrics", obs)) if isinstance(obs, Mapping) else {},
                per_tick_latency_ms=obs.get("per_tick_latency_ms") if isinstance(obs, Mapping) else None,
            )
        else:
            table[rid] = dict(obs)
    return table


# ---------------------------------------------------------------------------
# 2. Hierarchical Seed + Source/Scene-Cluster Bootstrap & Advisory A2 Warnings
# ---------------------------------------------------------------------------


def hierarchical_cluster_bootstrap_ci95(
    seed_cluster_values: Mapping[Any, Mapping[str, Any]] | Mapping[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    corpus_name: str = "unspecified",
) -> dict[str, Any]:
    """Compute hierarchical (seed -> source/scene-cluster -> episode) bootstrap 95% CI with `A2` flagging.

    Accepts either:
      - Nested `{seed_id: {cluster_id: [ep_vals] | scalar}}`, OR
      - Single-seed `{cluster_id: [ep_vals] | scalar}`.
    Automatically flags `small_cluster_warning = True` and `standalone_significance_allowed = False`
    whenever `n_clusters < 10` (explicitly catching `EPIC-100` `2/3` and `HoloAssist` `8/3` per `A2`).
    """
    if not seed_cluster_values:
        return {
            "corpus": corpus_name,
            "n_seeds": 0,
            "n_clusters": 0,
            "mean": float("nan"),
            "se": float("nan"),
            "ci95": [float("nan"), float("nan")],
            "small_cluster_warning": True,
            "standalone_significance_allowed": False,
            "a2_warning_reason": f"A2: Empty cluster set for {corpus_name} (n_clusters=0 < 10).",
        }

    # Detect whether top-level values are dicts (multi-seed) or episode lists/scalars (single-seed)
    first_val = next(iter(seed_cluster_values.values()))
    if isinstance(first_val, Mapping):
        by_seed: dict[str, dict[str, list[float]]] = {}
        all_clusters: set[str] = set()
        for sk, cl_map in seed_cluster_values.items():
            c_dict: dict[str, list[float]] = {}
            for ck, vals in cl_map.items():
                arr = [float(x) for x in vals] if isinstance(vals, (list, tuple, np.ndarray)) else [float(vals)]
                if arr:
                    c_dict[str(ck)] = arr
                    all_clusters.add(str(ck))
            if c_dict:
                by_seed[str(sk)] = c_dict
    else:
        c_dict = {}
        for ck, vals in seed_cluster_values.items():
            arr = [float(x) for x in vals] if isinstance(vals, (list, tuple, np.ndarray)) else [float(vals)]
            if arr:
                c_dict[str(ck)] = arr
        by_seed = {"seed_0": c_dict} if c_dict else {}
        all_clusters = set(c_dict.keys())

    n_seeds = len(by_seed)
    n_clusters = len(all_clusters)
    seed_keys = sorted(by_seed.keys())

    # Point estimate: equal cluster weight within each seed, then mean across seeds
    seed_means: list[float] = []
    for sk in seed_keys:
        cl_means = [_mean(vs) for vs in by_seed[sk].values() if vs]
        if cl_means:
            seed_means.append(_mean(cl_means))
    point_mean = _mean(seed_means) if seed_means else float("nan")
    point_se = _se(seed_means) if len(seed_means) > 1 else (
        _se([_mean(vs) for vs in by_seed[seed_keys[0]].values()]) if (n_seeds == 1 and n_clusters > 1) else 0.0
    )

    rng = random.Random(seed)
    boot_means: list[float] = []
    if n_seeds > 0 and n_clusters > 0:
        for _ in range(int(n_boot)):
            s_draws = [seed_keys[rng.randrange(n_seeds)] for _ in range(n_seeds)]
            draw_vals: list[float] = []
            for sk in s_draws:
                c_keys = list(by_seed[sk].keys())
                nc_s = len(c_keys)
                c_draws = [c_keys[rng.randrange(nc_s)] for _ in range(nc_s)]
                for ck in c_draws:
                    ep_list = by_seed[sk][ck]
                    ne = len(ep_list)
                    ep_sample = [ep_list[rng.randrange(ne)] for _ in range(ne)]
                    draw_vals.append(_mean(ep_sample))
            boot_means.append(_mean(draw_vals))
        boot_means.sort()
        ci_lo = float(boot_means[int(0.025 * (len(boot_means) - 1))])
        ci_hi = float(boot_means[int(0.975 * (len(boot_means) - 1))])
    else:
        ci_lo, ci_hi = float("nan"), float("nan")

    small_warn = n_clusters < 10
    warn_msg = (
        f"Advisory A2: {corpus_name} has only n_clusters={n_clusters} (< 10; e.g., EPIC-100 2/3 or HoloAssist 8/3); "
        "standalone significance claims on this under-clustered subset are forbidden."
        if small_warn
        else None
    )
    return {
        "corpus": corpus_name,
        "n_seeds": n_seeds,
        "n_clusters": n_clusters,
        "mean": round(point_mean, 5) if math.isfinite(point_mean) else float("nan"),
        "se": round(point_se, 5) if math.isfinite(point_se) else float("nan"),
        "ci95": [
            round(ci_lo, 5) if math.isfinite(ci_lo) else float("nan"),
            round(ci_hi, 5) if math.isfinite(ci_hi) else float("nan"),
        ],
        "small_cluster_warning": bool(small_warn),
        "standalone_significance_allowed": not small_warn,
        "a2_warning_reason": warn_msg,
    }


def audit_corpus_cluster_counts(corpus_split_clusters: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """Flag all `(corpus, split)` entries with `n_clusters < 10` per Advisory `A2`."""
    flagged: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for corpus, splits in sorted(corpus_split_clusters.items()):
        details[corpus] = {}
        for split_name, cnt in sorted(splits.items()):
            c_i = int(cnt)
            warn = c_i < 10
            row = {
                "n_clusters": c_i,
                "small_cluster_warning": warn,
                "standalone_significance_allowed": not warn,
            }
            details[corpus][split_name] = row
            if warn:
                flagged.append({"corpus": corpus, "split": split_name, "n_clusters": c_i})
    return {
        "threshold_min_clusters": 10,
        "flagged_small_clusters": flagged,
        "has_small_cluster_warnings": len(flagged) > 0,
        "details": details,
    }


# ---------------------------------------------------------------------------
# 3. Exact Z_v4 Composite, V4-S3 Promotion, C5/C6 Retirement & Gate 4 Floors
# ---------------------------------------------------------------------------


def compute_z_v4_composite(runs_metrics: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Compute exact 4-pillar equal-weighted standardized composite `Z_v4` (`slwm_v4_gate1_spec.md §5.3`).

    `Z_v4 = 0.25*Z_sync + 0.25*Z_2min + 0.25*Z_rob + 0.25*Z_lang`.
    """
    run_ids = sorted(runs_metrics.keys())
    if not run_ids:
        return {"runs": {}, "metric_stats": {}}

    # Compute cross-run mean and population/sample std for each metric
    metric_z_by_run: dict[str, dict[str, float]] = {rid: {} for rid in run_ids}
    metric_stats: dict[str, dict[str, float]] = {}

    for pillar, specs in PILLAR_METRIC_SPEC.items():
        for m_key, direction in specs:
            vals = [
                (rid, float(runs_metrics[rid][m_key]))
                for rid in run_ids
                if m_key in runs_metrics[rid] and runs_metrics[rid][m_key] is not None and math.isfinite(float(runs_metrics[rid][m_key]))
            ]
            if not vals:
                continue
            arr = np.asarray([v for _, v in vals], dtype=np.float64)
            mu = float(np.mean(arr))
            sd = float(np.std(arr))
            metric_stats[m_key] = {"pillar": pillar, "direction": direction, "mean": round(mu, 6), "std": round(sd, 6)}
            for rid, val in vals:
                z = 0.0 if sd < 1e-12 else ((val - mu) / sd)
                if direction == "lower":
                    z = -z
                metric_z_by_run[rid][m_key] = float(z)

    out_runs: dict[str, dict[str, Any]] = {}
    for rid in run_ids:
        pillars: dict[str, float] = {}
        for p_name, specs in PILLAR_METRIC_SPEC.items():
            zs = [metric_z_by_run[rid][m_k] for m_k, _ in specs if m_k in metric_z_by_run[rid]]
            pillars[p_name] = float(np.mean(zs)) if zs else 0.0
        z_v4 = 0.25 * (pillars["Z_sync"] + pillars["Z_2min"] + pillars["Z_rob"] + pillars["Z_lang"])
        out_runs[rid] = {
            "Z_v4": round(z_v4, 5),
            "Z_sync": round(pillars["Z_sync"], 5),
            "Z_2min": round(pillars["Z_2min"], 5),
            "Z_rob": round(pillars["Z_rob"], 5),
            "Z_lang": round(pillars["Z_lang"], 5),
            "metric_z": {k: round(v, 5) for k, v in metric_z_by_run[rid].items()},
        }
    return {"runs": out_runs, "metric_stats": metric_stats}


def compute_pillar_relative_advantage_pct(
    candidate_metrics: Mapping[str, float],
    baseline_metrics: Mapping[str, float],
) -> dict[str, float]:
    """Compute signed relative percentage improvement (`+` = better) per pillar vs a comparator."""
    pillar_adv: dict[str, float] = {}
    for p_name, specs in PILLAR_METRIC_SPEC.items():
        gains: list[float] = []
        for m_key, direction in specs:
            if m_key not in candidate_metrics or m_key not in baseline_metrics:
                continue
            vc = candidate_metrics[m_key]
            vb = baseline_metrics[m_key]
            if vc is None or vb is None:
                continue
            vc_f, vb_f = float(vc), float(vb)
            if not (math.isfinite(vc_f) and math.isfinite(vb_f)):
                continue
            denom = max(abs(vb_f), 0.16) if m_key == "synchformer_desync_sec" else max(abs(vb_f), 1e-6)
            rel_pct = 100.0 * ((vb_f - vc_f) / denom if direction == "lower" else (vc_f - vb_f) / denom)
            gains.append(rel_pct)
        if gains:
            pillar_adv[p_name] = round(float(np.mean(gains)), 4)
    return pillar_adv


def check_protected_non_regression(
    candidate_metrics: Mapping[str, float],
    parent_metrics: Mapping[str, float],
    *,
    max_rel_regression_pct: float = 1.0,
    max_abs_rate_regression: float = 0.015,
) -> dict[str, Any]:
    """Enforce the 4 protected floors (`<= 1.0%` rel or `<= 0.015` abs on bounded `[0, 1]` rates / `ECE`)."""
    protected = (
        ("wt103_nll", "lower", False),
        ("aloha_stage2", "higher", True),
        ("aloha_stage3", "higher", True),
        ("synchformer_desync_sec", "lower", False),
        ("onset_f1_20ms", "higher", True),
        ("policy_ece", "lower", True),
        ("policy_clean_accuracy_ratio", "higher", True),
    )
    checks: dict[str, Any] = {}
    any_failed = False

    for m_key, direction, is_bounded in protected:
        if m_key not in parent_metrics:
            continue
        if m_key not in candidate_metrics or candidate_metrics[m_key] is None:
            checks[m_key] = {
                "candidate": None,
                "parent": parent_metrics.get(m_key),
                "abs_regression": None,
                "rel_regression_pct": None,
                "regressed": True,
                "passed": False,
                "reason": "missing_candidate_metric",
            }
            any_failed = True
            continue
        vc = float(candidate_metrics[m_key])
        vp = float(parent_metrics[m_key])
        if not (math.isfinite(vc) and math.isfinite(vp)):
            checks[m_key] = {
                "candidate": str(vc),
                "parent": str(vp),
                "abs_regression": None,
                "rel_regression_pct": None,
                "regressed": True,
                "passed": False,
                "reason": "nonfinite_metric",
            }
            any_failed = True
            continue
        # Positive delta = regression
        abs_reg = (vc - vp) if direction == "lower" else (vp - vc)
        rel_denom = max(abs(vp), 0.16) if m_key == "synchformer_desync_sec" else max(abs(vp), 1e-6)
        rel_reg_pct = 100.0 * abs_reg / rel_denom
        if is_bounded:
            regressed = (rel_reg_pct > max_rel_regression_pct + 1e-9) or (abs_reg > max_abs_rate_regression + 1e-12)
        else:
            regressed = rel_reg_pct > max_rel_regression_pct + 1e-9
        checks[m_key] = {
            "candidate": round(vc, 5),
            "parent": round(vp, 5),
            "abs_regression": round(abs_reg, 5),
            "rel_regression_pct": round(rel_reg_pct, 4),
            "regressed": bool(regressed),
            "passed": not bool(regressed),
        }
        if regressed:
            any_failed = True

    return {"all_protected_floors_pass": not any_failed, "checks": checks}


def evaluate_retirement_margin(
    candidate_id: str,
    candidate_metrics: Mapping[str, float],
    comparators: Mapping[str, Mapping[str, float]],
    *,
    candidate_state_bytes: float,
    a0_state_bytes: float,
    candidate_latency_ms: float,
    a0_latency_ms: float,
    is_v4_s4: bool = False,
    pillar_ci_lows: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Enforce `C5`/`C6` retirement margin (`>= +2.0%` rel on `>= 2/4` pillars vs `A0`, `B1`, AND `B0`)."""
    req_comps = ("A0_3to1_single_bank", "B1_sw_gqa", "B0_v3_ref")
    per_comp: dict[str, Any] = {}
    beats_all_3 = True

    for comp_id in req_comps:
        if comp_id not in comparators:
            per_comp[comp_id] = {"present": False, "beats_ge_2_pillars_2pct": False}
            beats_all_3 = False
            continue
        adv = compute_pillar_relative_advantage_pct(candidate_metrics, comparators[comp_id])
        winning = []
        for p_name, pct in adv.items():
            ci_ok = True
            if is_v4_s4 and pillar_ci_lows and comp_id in pillar_ci_lows and p_name in pillar_ci_lows[comp_id]:
                ci_ok = float(pillar_ci_lows[comp_id][p_name]) > 0.0
            if pct >= 2.0 and ci_ok:
                winning.append(p_name)
        ok_c = len(winning) >= 2
        if not ok_c:
            beats_all_3 = False
        per_comp[comp_id] = {
            "present": True,
            "pillar_relative_advantage_pct": adv,
            "pillars_winning_ge_2pct": winning,
            "beats_ge_2_pillars_2pct": ok_c,
        }

    state_ratio = float(candidate_state_bytes) / max(float(a0_state_bytes), 1.0)
    lat_ratio = float(candidate_latency_ms) / max(float(a0_latency_ms), 1e-6)
    overhead_ok = (state_ratio <= 1.10 + 1e-9) and (lat_ratio <= 1.15 + 1e-9)
    margin_pass = bool(beats_all_3 and overhead_ok)

    is_routed = candidate_id in ("C5_routed_2bank", "C6_routed_4bank") or ("routed" in candidate_id)
    return {
        "candidate_id": candidate_id,
        "is_routed_candidate": is_routed,
        "beats_a0_b1_b0_all_required": beats_all_3,
        "state_bytes_ratio_vs_a0": round(state_ratio, 4),
        "latency_ratio_vs_a0": round(lat_ratio, 4),
        "overhead_within_1p10x_state_1p15x_latency": overhead_ok,
        "per_comparator": per_comp,
        "retirement_margin_pass": margin_pass,
        "retire_routed_memory": bool(is_routed and not margin_pass),
    }


def _finite_float(d: Mapping[str, Any], key: str) -> float | None:
    if key not in d or d[key] is None or isinstance(d[key], bool):
        return None
    try:
        v = float(d[key])
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def evaluate_gate4_floors(
    metrics: Mapping[str, Any],
    *,
    b1_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed check across ALL mandatory Gate 4 capability floors (`slwm_v4_gate1_spec.md §6`)."""
    b1 = b1_metrics or {}
    checks: dict[str, dict[str, Any]] = {}

    def _chk(name: str, key: str, passed: bool, threshold: str) -> None:
        checks[name] = {
            "metric": key,
            "value": metrics.get(key),
            "threshold": threshold,
            "pass": bool(passed),
        }

    s2 = _finite_float(metrics, "aloha_stage2")
    _chk("aloha_stage2_ge_50pct", "aloha_stage2", s2 is not None and s2 >= 0.50, ">= 0.50")

    b1_s2 = _finite_float(b1, "aloha_stage2")
    _chk(
        "aloha_stage2_gt_b1_sw_gqa",
        "aloha_stage2",
        s2 is not None and b1_s2 is not None and s2 > b1_s2,
        "> B1_sw_gqa",
    )

    tau = _finite_float(metrics, "kendall_tau")
    _chk("robotics_kendall_tau_ge_0p70", "kendall_tau", tau is not None and tau >= 0.70, ">= 0.70")

    auroc = _finite_float(metrics, "droid_auroc")
    _chk("droid_auroc_ge_0p75", "droid_auroc", auroc is not None and auroc >= 0.75, ">= 0.75")

    p20 = _finite_float(metrics, "onset_f1_20ms_vs_desync_null_p")
    if p20 is None:
        p20 = _finite_float(metrics, "onset_desync_p")
    p50 = _finite_float(metrics, "onset_f1_50ms_vs_desync_null_p")
    if p50 is None:
        p50 = p20
    _chk(
        "onset_f1_beats_desync_null_p_lt_0p01",
        "onset_f1_20ms_vs_desync_null_p",
        p20 is not None and p50 is not None and (p20 < 0.01) and (p50 < 0.01),
        "p < 0.01",
    )

    rvq0_rep = _finite_float(metrics, "rvq0_adjacent_repeat_rate")
    if rvq0_rep is None:
        rvq0_rep = _finite_float(metrics, "rvq0_repeat_rate")
    _chk("rvq0_repeat_rate_le_55pct", "rvq0_adjacent_repeat_rate", rvq0_rep is not None and rvq0_rep <= 0.55, "<= 0.55")

    beats_h1 = metrics.get("beats_h1_huber")
    _chk("beats_h1_huber", "beats_h1_huber", beats_h1 is True, "== True")

    vram_g = _finite_float(metrics, "vram_growth_pct_10s_to_120s")
    if vram_g is None:
        vram_g = _finite_float(metrics, "vram_growth_10s_120s_pct")
    _chk("vram_growth_le_1pct", "vram_growth_pct_10s_to_120s", vram_g is not None and vram_g <= 1.0, "<= 1.0%")

    lat_ms = _finite_float(metrics, "mean_ms_per_heartbeat")
    if lat_ms is None:
        lat_ms = _finite_float(metrics, "live_latency_ms")
    _chk("live_latency_lt_160ms", "mean_ms_per_heartbeat", lat_ms is not None and lat_ms < 160.0, "< 160.0 ms")

    reid = _finite_float(metrics, "reid_gt30s")
    b1_reid = _finite_float(b1, "reid_gt30s")
    _chk("reid_gt30s_beats_b1", "reid_gt30s", reid is not None and b1_reid is not None and reid > b1_reid, "> B1_sw_gqa")

    all5 = metrics.get("all_5_actions_exercised")
    _chk("policy_all_5_actions_exercised", "all_5_actions_exercised", all5 is True, "== True")

    ece = _finite_float(metrics, "policy_ece")
    _chk("policy_ece_lt_0p05", "policy_ece", ece is not None and ece < 0.05, "< 0.05")

    acc_r = _finite_float(metrics, "policy_clean_accuracy_ratio")
    _chk("policy_clean_acc_ge_85pct_forced", "policy_clean_accuracy_ratio", acc_r is not None and acc_r >= 0.85, ">= 0.85")

    clean_ab = _finite_float(metrics, "policy_clean_abstention_rate")
    _chk("policy_clean_abstention_le_10pct", "policy_clean_abstention_rate", clean_ab is not None and clean_ab <= 0.10, "<= 0.10")

    ood_ab = _finite_float(metrics, "policy_ood_desync_abstention_rate")
    _chk("policy_ood_desync_abstention_ge_70pct", "policy_ood_desync_abstention_rate", ood_ab is not None and ood_ab >= 0.70, ">= 0.70")

    all_ok = all(c["pass"] for c in checks.values())
    return {"all_gate4_floors_pass": all_ok, "checks": checks}


def evaluate_promotion_and_non_regression(
    *,
    candidate_id: str,
    parent_id: str,
    runs_metrics: Mapping[str, Mapping[str, float]],
    target_pillar: str | None = None,
    candidate_state_bytes: float = 1_925_392.0,
    a0_state_bytes: float = 1_925_392.0,
    candidate_latency_ms: float = 45.0,
    a0_latency_ms: float = 42.0,
    is_v4_s4: bool = False,
    pillar_ci_lows: Mapping[str, Mapping[str, float]] | None = None,
    enforce_gate4_floors: bool = True,
) -> dict[str, Any]:
    """Run complete `Z_v4`, `V4-S3` promotion, `C5`/`C6` retirement margin, and Gate 4 floor checks.

    Returns `promotion_verdict` strictly in `{"PASS", "FAIL", "FALSIFIED_DO_NOT_PROMOTE"}`.
    """
    z_res = compute_z_v4_composite(runs_metrics)
    cand_m = runs_metrics[candidate_id]
    parent_m = runs_metrics[parent_id]

    z_cand = float(z_res["runs"][candidate_id]["Z_v4"])
    z_par = float(z_res["runs"][parent_id]["Z_v4"])
    delta_z = z_cand - z_par

    adv_vs_parent = compute_pillar_relative_advantage_pct(cand_m, parent_m)
    target_win_pct = float(adv_vs_parent.get(target_pillar, max(adv_vs_parent.values()) if adv_vs_parent else 0.0))

    non_reg = check_protected_non_regression(cand_m, parent_m)
    s3_signal_ok = (delta_z >= 0.15) or (target_win_pct >= 5.0)
    s3_promo_pass = bool(non_reg["all_protected_floors_pass"] and s3_signal_ok)

    retire_res = evaluate_retirement_margin(
        candidate_id,
        cand_m,
        {k: v for k, v in runs_metrics.items() if k in ("A0_3to1_single_bank", "B1_sw_gqa", "B0_v3_ref")},
        candidate_state_bytes=candidate_state_bytes,
        a0_state_bytes=a0_state_bytes,
        candidate_latency_ms=candidate_latency_ms,
        a0_latency_ms=a0_latency_ms,
        is_v4_s4=is_v4_s4,
        pillar_ci_lows=pillar_ci_lows,
    )

    floors_res = evaluate_gate4_floors(cand_m, b1_metrics=runs_metrics.get("B1_sw_gqa"))

    if retire_res["retire_routed_memory"]:
        verdict = "FALSIFIED_DO_NOT_PROMOTE"
    elif not non_reg["all_protected_floors_pass"] or not s3_promo_pass:
        verdict = "FAIL"
    elif enforce_gate4_floors and not floors_res["all_gate4_floors_pass"]:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    return {
        "candidate_id": candidate_id,
        "parent_id": parent_id,
        "z_v4_composite": z_res,
        "delta_z_v4_vs_parent": round(delta_z, 5),
        "target_pillar": target_pillar,
        "target_pillar_rel_gain_pct": round(target_win_pct, 4),
        "v4_s3_signal_pass": bool(s3_signal_ok),
        "non_regression_checks": non_reg,
        "v4_s3_promotion_pass": s3_promo_pass,
        "retirement_margin_audit": retire_res,
        "gate4_capability_floors": floors_res,
        "promotion_verdict": verdict,
    }
