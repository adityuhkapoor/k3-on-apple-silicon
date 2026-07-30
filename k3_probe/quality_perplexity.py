#!/usr/bin/env python3
"""Teacher-forced perplexity comparison across this project's own inference
configurations, on one real public-domain English passage.

THE POINT: every other benchmark in this repo measures speed or numerical
agreement between configurations. This one measures actual LANGUAGE MODEL
QUALITY -- teacher-forced negative log-likelihood / perplexity -- so the
project's own configurations (bf16 cold baseline vs. 8-bit resident weights,
eager MLA vs. mla_latent, top_k truncation) can be compared against each
other on real prose, not just checked for numerical similarity.

No model numerics are reimplemented. Every embedding lookup / dense Layer 0
/ MoE layer / exit-path call is the same, unmodified benchmark_token_window.
load_embedding+run_layer0 / benchmark_multilayer.run_layer / generate_token.
apply_exit_path code already validated elsewhere in this repo (see
trace_routes.py and warm_handlers.py for the same call-order pattern this
script reuses for per-layer attention-state threading across a sequence).

METHOD (teacher forcing, not generation): feed the TRUE token at each
position, read off the true next token's log-probability from that step's
logits, then advance using the TRUE next token regardless of what the model
itself predicted. perplexity = exp(-mean(true_next_logprob)).

CRITICAL IRREVERSIBLE-MONKEYPATCH ORDERING CONSTRAINT: resident_weights.
install_residency_patches() permanently rebinds load_bf16/load_attention
inside benchmark_token_window/benchmark_multilayer/generate_token for the
rest of THIS PROCESS's life -- there is no uninstall. CONFIG_SPECS below is
therefore iterated strictly in order, patches are installed at most ONCE
(the first time a residency-requiring config is about to actually run), and
the bf16_baseline config -- if it runs at all in this process -- always runs
first, before that installation, so it is a genuinely unpatched cold read.

MEMORY SAFETY (kernel panic occurred earlier today on this machine -- do not
relax these): the resident cache is capped at --max-resident-gib (default 60
GiB, enforced inside ResidentWeightCache itself via ResidentMemoryError,
raised BEFORE allocating). Independently, mx.get_active_memory() is checked
after every single token step; a config aborts cleanly (partial results
saved) if active memory would cross --active-memory-abort-gib (default 66
GiB, comfortably under the ~68 GiB danger band). A JSON checkpoint is written
to --output after every completed/aborted/errored configuration, and a
sidecar progress file is updated every --progress-every-steps (default 16)
token steps within whichever configuration is currently running, so a crash
mid-configuration still leaves recoverable partial data on disk.

CLI usage:
    # tiny sanity calibration only (cold/unpatched path, 1-2 steps, no
    # config checkpointing, does not touch --output at all):
    python quality_perplexity.py --calibrate --calibration-tokens 2

    # full run, all configs in canonical order, resumable:
    python quality_perplexity.py

    # rerun/resume only a subset (canonical order is always preserved
    # regardless of the order given here, to protect the monkeypatch
    # ordering constraint above):
    python quality_perplexity.py --configs resident_8bit resident_8bit_mla_latent
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, run_layer
from benchmark_token_window import BOS_TOKEN_ID, load_embedding, run_layer0
from generate_token import TOTAL_LAYERS, VOCAB_SIZE, apply_exit_path, max_available_layer
from k3_tokenizer import load_tokenizer
from resident_weights import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    ResidentMemoryError,
    ResidentWeightCache,
    install_residency_patches,
)


GIB = 2**30
RESULTS_DIR = Path("benchmark_results")
OUTPUT_JSON = RESULTS_DIR / "quality_perplexity_2026-07-28.json"
PROGRESS_JSON = RESULTS_DIR / "quality_perplexity_2026-07-28.progress.json"
CALIBRATION_JSON = RESULTS_DIR / "quality_perplexity_calibration_2026-07-28.json"

DEFAULT_MAX_RESIDENT_GIB = 60.0
DEFAULT_ACTIVE_MEMORY_ABORT_GIB = 66.0
DEFAULT_PROGRESS_EVERY_STEPS = 16

# Public-domain English prose: opening of Jane Austen's "Pride and Prejudice"
# (1813, public domain worldwide) -- real prose, not code, not Chinese.
PASSAGE_TEXT = (
    "It is a truth universally acknowledged, that a single man in possession "
    "of a good fortune, must be in want of a wife.\n\n"
    "However little known the feelings or views of such a man may be on his "
    "first entering a neighbourhood, this truth is so well fixed in the minds "
    "of the surrounding families, that he is considered the rightful property "
    "of some one or other of their daughters.\n\n"
    "\"My dear Mr. Bennet,\" said his lady to him one day, \"have you heard "
    "that Netherfield Park is let at last?\"\n\n"
    "Mr. Bennet replied that he had not.\n\n"
    "\"But it is,\" returned she; \"for Mrs. Long has just been here, and she "
    "told me all about it.\"\n\n"
    "Mr. Bennet made no answer.\n\n"
    "\"Do not you want to know who has taken it?\" cried his wife impatiently.\n\n"
    "\"You want to tell me, and I have no objection to hearing it.\"\n\n"
    "This was invitation enough.\n\n"
    "\"Why, my dear, you must know, Mrs. Long says that Netherfield is taken "
    "by a young man of large fortune from the north of England; that he came "
    "down on Monday in a chaise and four to see the place, and was so much "
    "delighted with it, that he agreed with Mr. Morris immediately; that he "
    "is to take possession before Michaelmas, and some of his servants are "
    "to be in the house by the end of next week.\"\n"
)

# Canonical order. THIS ORDER MUST NEVER CHANGE: bf16_baseline must always be
# the first entry so it always runs (if it runs at all in a given process)
# before install_residency_patches is ever called in that process. Every
# subsequent entry requires residency.
CONFIG_SPECS = [
    {
        "name": "bf16_baseline",
        "requires_residency": False,
        "top_k": 16,
        "use_mla_latent": False,
    },
    {
        "name": "resident_8bit",
        "requires_residency": True,
        "top_k": 16,
        "use_mla_latent": False,
    },
    {
        "name": "resident_8bit_mla_latent",
        "requires_residency": True,
        "top_k": 16,
        "use_mla_latent": True,
    },
    {
        "name": "resident_8bit_topk8",
        "requires_residency": True,
        "top_k": 8,
        "use_mla_latent": False,
        "stretch": True,
    },
    {
        "name": "float32_activation",
        "requires_residency": True,
        "top_k": 16,
        "use_mla_latent": False,
        "stretch": True,
        "float32_activation": True,
    },
]
CONFIG_NAMES = [spec["name"] for spec in CONFIG_SPECS]


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def write_progress(path: Path, config_name: str, step: int, total_steps: int, positions: list) -> None:
    write_json_atomic(
        path,
        {
            "config": config_name,
            "step": step,
            "total_steps": total_steps,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "positions_so_far": positions,
        },
    )


def logsumexp64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def run_teacher_forced_config(
    spec: dict,
    token_ids: list[int],
    cache_dir: Path,
    last_layer: int,
    args: argparse.Namespace,
) -> dict:
    """Run one configuration's full teacher-forced pass over token_ids.

    Mirrors trace_routes.run_autoregressive_trace's / warm_handlers.
    WarmContext._run_token_step's per-step body (load_embedding -> run_layer0
    -> run_layer(1..last_layer) threading attention_state per layer ->
    apply_exit_path), except the NEXT input is always the TRUE next token
    (teacher forcing), never the model's own prediction.
    """
    name = spec["name"]
    top_k = spec["top_k"]
    use_mla_latent = spec["use_mla_latent"]
    float32_activation = spec.get("float32_activation", False)

    # MLA-latent configs use a DIFFERENT attention-state type
    # (MLALatentState) than non-latent configs (MLAState) -- this dict is
    # local to this one config's run and is never reused across configs, so
    # that flip is always safe.
    attention_state_by_layer: dict[int, object] = {}
    positions: list[dict] = []
    aborted = False
    abort_reason = None
    skipped_reason = None
    started = time.perf_counter()

    num_steps = len(token_ids) - 1
    active_abort_bytes = int(args.active_memory_abort_gib * GIB)

    for i in range(num_steps):
        step_started = time.perf_counter()
        token_id_in = token_ids[i]
        true_next = token_ids[i + 1]
        try:
            hidden = load_embedding(cache_dir, token_id_in)
            if float32_activation:
                hidden = hidden.astype(mx.float32)
            hidden, block_residual, next_state0, _layer0_record = run_layer0(
                hidden, cache_dir, state=attention_state_by_layer.get(0)
            )
            attention_state_by_layer[0] = next_state0
            for layer in range(1, last_layer + 1):
                hidden, block_residual, next_state, _record = run_layer(
                    layer,
                    hidden,
                    block_residual,
                    cache_dir,
                    attention_state=attention_state_by_layer.get(layer),
                    top_k=top_k,
                    use_mla_latent=use_mla_latent,
                    total_layers=last_layer + 1,
                )
                attention_state_by_layer[layer] = next_state
            logits, _exit_info = apply_exit_path(hidden, block_residual, cache_dir)
            mx.clear_cache()
        except ResidentMemoryError as exc:
            aborted = True
            abort_reason = f"ResidentMemoryError at position {i + 1}: {exc}"
            print(f"ABORT [{name}]: {abort_reason}")
            break
        except Exception as exc:  # noqa: BLE001
            if float32_activation:
                # This is the documented "cheap-only" stretch config: if the
                # pipeline doesn't tolerate a float32 activation end-to-end
                # without real surgery in kda.py/mla.py/quantized_linear.py,
                # we do NOT attempt that surgery -- just record the skip.
                skipped_reason = (
                    f"{type(exc).__name__}: {exc} (at position {i + 1}); "
                    "not cheaply feasible without editing kda.py/mla.py/"
                    "quantized_linear.py -- skipped per task scope."
                )
                print(f"SKIP [{name}]: {skipped_reason}")
                break
            raise

        logits_np = np.asarray(logits).astype(np.float64)
        logp_true = float(logits_np[true_next] - logsumexp64(logits_np))
        top1 = int(np.argmax(logits_np))
        step_wall_ms = (time.perf_counter() - step_started) * 1000
        active_gib = mx.get_active_memory() / GIB

        positions.append(
            {
                "position": i + 1,
                "token_id_in": token_id_in,
                "true_next_token_id": true_next,
                "logprob_true_next": logp_true,
                "top1_predicted_token_id": top1,
                "step_wall_ms": step_wall_ms,
                "active_memory_gib": active_gib,
            }
        )

        if (i + 1) % args.progress_every_steps == 0 or (i + 1) == num_steps:
            write_progress(args.progress_file, name, i + 1, num_steps, positions)
        print(
            f"[{name}] step={i + 1:4d}/{num_steps} token_in={token_id_in:6d} "
            f"true_next={true_next:6d} logp={logp_true:9.4f} top1={top1:6d} "
            f"top1_match={top1 == true_next} step_ms={step_wall_ms:9.1f} "
            f"active_gib={active_gib:.2f}"
        )

        if active_gib * GIB > active_abort_bytes:
            aborted = True
            abort_reason = (
                f"active memory {active_gib:.2f} GiB exceeded the "
                f"{args.active_memory_abort_gib:.0f} GiB abort threshold after "
                f"position {i + 1}"
            )
            print(f"ABORT [{name}]: {abort_reason}")
            break

    wall_time_s = time.perf_counter() - started
    completed = len(positions)
    if skipped_reason is not None:
        status = "skipped"
    elif aborted:
        status = "aborted"
    elif completed == num_steps:
        status = "complete"
    else:
        status = "incomplete"

    summary = None
    if positions:
        logprobs = np.array([p["logprob_true_next"] for p in positions], dtype=np.float64)
        mean_logprob = float(np.mean(logprobs))
        summary = {
            "perplexity": float(np.exp(-mean_logprob)),
            "mean_logprob": mean_logprob,
            "tokens_per_config": completed,
            "wall_time_s": wall_time_s,
            "seconds_per_token": wall_time_s / completed if completed else None,
            "quantize_cap": (
                f"{DEFAULT_BITS}-bit affine group_size={DEFAULT_GROUP_SIZE} resident"
                if spec["requires_residency"]
                else "bf16 (cold, no quantization)"
            ),
            "top_k": top_k,
            "use_mla_latent": use_mla_latent,
        }

    return {
        "status": status,
        "skipped_reason": skipped_reason,
        "abort_reason": abort_reason,
        "top_k": top_k,
        "use_mla_latent": use_mla_latent,
        "float32_activation": float32_activation,
        "num_steps_requested": num_steps,
        "num_steps_completed": completed,
        "wall_time_s": wall_time_s,
        "positions": positions,
        "summary": summary,
    }


def compute_top1_agreement(results: dict) -> None:
    baseline = results["configs"].get("bf16_baseline")
    if not baseline or not baseline.get("positions"):
        return
    baseline_map = {p["position"]: p["top1_predicted_token_id"] for p in baseline["positions"]}
    for name, cfg in results["configs"].items():
        if name == "bf16_baseline" or not cfg.get("positions") or not cfg.get("summary"):
            continue
        matches = 0
        total = 0
        for p in cfg["positions"]:
            baseline_top1 = baseline_map.get(p["position"])
            if baseline_top1 is None:
                continue
            total += 1
            if p["top1_predicted_token_id"] == baseline_top1:
                matches += 1
        cfg["summary"]["top1_agreement_vs_bf16"] = matches / total if total else None
        cfg["summary"]["top1_agreement_positions_compared"] = total


def build_summary_table(results: dict) -> dict:
    table = {}
    for name, cfg in results["configs"].items():
        if not cfg.get("summary"):
            continue
        table[name] = dict(cfg["summary"])
        table[name]["status"] = cfg["status"]
    return table


def load_existing_results(output_path: Path, meta: dict, force_rerun: bool) -> dict:
    if force_rerun or not output_path.exists():
        return {"meta": meta, "configs": {}}
    try:
        existing = json.loads(output_path.read_text())
    except Exception:  # noqa: BLE001 -- corrupt/partial file, start fresh
        return {"meta": meta, "configs": {}}
    old_meta = existing.get("meta", {})
    if (
        old_meta.get("token_ids") != meta["token_ids"]
        or old_meta.get("last_layer_executed") != meta["last_layer_executed"]
    ):
        print(
            f"WARNING: existing {output_path} was computed with a different "
            "passage/token set or model depth than this run -- ignoring its "
            "config results and starting fresh (the file itself is only "
            "overwritten once the first config in this run completes/aborts)."
        )
        return {"meta": meta, "configs": {}}
    existing["meta"] = meta
    existing.setdefault("configs", {})
    return existing


def run_calibration(args: argparse.Namespace) -> None:
    """Tiny sanity + timing calibration: 1-2 teacher-forced steps of the
    cold/unpatched (bf16, no residency) path, run BEFORE anything in this
    process ever calls install_residency_patches. Does not touch --output or
    any config checkpoint -- writes only --calibration-output.
    """
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    tokenizer = load_tokenizer(args.cache)
    token_ids = [BOS_TOKEN_ID] + tokenizer.encode(PASSAGE_TEXT)
    available = max_available_layer(args.cache)
    if available < 0:
        raise SystemExit(f"layer 0 shard missing under {args.cache}; cannot run")
    last_layer = available

    n = max(1, min(args.calibration_tokens, len(token_ids) - 1))
    calib_token_ids = token_ids[: n + 1]
    print(
        f"CALIBRATION: cold/unpatched bf16 path, {n} teacher-forced step(s), "
        f"last_layer={last_layer} (of {TOTAL_LAYERS - 1}), tokens={calib_token_ids}"
    )

    calib_spec = {
        "name": "calibration_cold",
        "requires_residency": False,
        "top_k": 16,
        "use_mla_latent": False,
    }
    result = run_teacher_forced_config(calib_spec, calib_token_ids, args.cache, last_layer, args)
    result["note"] = (
        "Tiny cold/unpatched-path calibration only -- NOT the full BF16 "
        "baseline configuration. For real seconds/token and quality numbers, "
        "run this script without --calibrate."
    )
    result["calibration_tokens_requested"] = args.calibration_tokens
    result["last_layer_executed"] = last_layer
    result["metal_memory_mib"] = {
        "active": mx.get_active_memory() / 2**20,
        "peak": mx.get_peak_memory() / 2**20,
    }
    write_json_atomic(args.calibration_output, result)

    if result["positions"]:
        step_seconds = [p["step_wall_ms"] / 1000 for p in result["positions"]]
        print(
            f"CALIBRATION seconds/token: {[f'{s:.2f}' for s in step_seconds]} "
            f"mean={np.mean(step_seconds):.2f}s"
        )
    print(f"wrote {args.calibration_output} status={result['status']}")


def run_full(args: argparse.Namespace) -> None:
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    tokenizer = load_tokenizer(args.cache)
    token_ids = [BOS_TOKEN_ID] + tokenizer.encode(PASSAGE_TEXT)
    if args.max_passage_tokens is not None:
        token_ids = token_ids[: args.max_passage_tokens + 1]
    if len(token_ids) < 2:
        raise SystemExit("need at least 1 passage token beyond BOS to score any position")

    available = max_available_layer(args.cache)
    if available < 0:
        raise SystemExit(f"layer 0 shard missing under {args.cache}; cannot run")
    last_layer = available
    full_depth = last_layer == TOTAL_LAYERS - 1
    if not full_depth:
        print(
            f"WARNING: only layers 0-{last_layer} of {TOTAL_LAYERS - 1} are "
            "locally complete. Perplexity from a truncated forward pass is a "
            "PLUMBING TEST ONLY, not a valid quality measurement (see "
            "generate_token.py's own truncated-run warning)."
        )

    meta = {
        "passage_text": PASSAGE_TEXT,
        "token_ids": token_ids,
        "num_tokens_total": len(token_ids),
        "num_positions_scored": len(token_ids) - 1,
        "bos_token_id": BOS_TOKEN_ID,
        "last_layer_executed": last_layer,
        "total_layers": TOTAL_LAYERS,
        "full_depth": full_depth,
        "vocab_size": VOCAB_SIZE,
        "cache_dir": str(args.cache),
        "max_resident_gib": args.max_resident_gib,
        "active_memory_abort_gib": args.active_memory_abort_gib,
    }

    results = load_existing_results(args.output, meta, args.force_rerun)

    requested = set(args.configs) if args.configs else set(CONFIG_NAMES)
    resident_cache: ResidentWeightCache | None = None
    patches_installed = False

    for spec in CONFIG_SPECS:  # canonical order -- never reorder, see module docstring
        name = spec["name"]
        if name not in requested:
            continue
        existing = results["configs"].get(name)
        if existing and existing.get("status") == "complete" and not args.force_rerun:
            print(f"=== skip {name}: already complete (resumed from {args.output}) ===")
            continue

        if spec["requires_residency"] and not patches_installed:
            print(
                f"installing resident-weight patches ({DEFAULT_BITS}-bit affine, "
                f"group_size={DEFAULT_GROUP_SIZE}, cap={args.max_resident_gib:.0f} "
                "GiB) -- IRREVERSIBLE for the rest of this process"
            )
            resident_cache = ResidentWeightCache(
                group_size=DEFAULT_GROUP_SIZE,
                bits=DEFAULT_BITS,
                max_resident_bytes=int(args.max_resident_gib * GIB),
            )
            install_residency_patches(resident_cache)
            patches_installed = True

        print(
            f"=== running config: {name} (top_k={spec['top_k']} "
            f"mla_latent={spec['use_mla_latent']} "
            f"float32_activation={spec.get('float32_activation', False)}) ==="
        )
        try:
            config_result = run_teacher_forced_config(spec, token_ids, args.cache, last_layer, args)
        except Exception as exc:  # noqa: BLE001 -- always persist partial results
            config_result = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "top_k": spec["top_k"],
                "use_mla_latent": spec["use_mla_latent"],
                "float32_activation": spec.get("float32_activation", False),
                "num_steps_requested": len(token_ids) - 1,
                "num_steps_completed": 0,
                "wall_time_s": None,
                "positions": [],
                "summary": None,
            }
            print(f"ERROR in config {name}: {config_result['error']}")

        results["configs"][name] = config_result
        if resident_cache is not None:
            results["resident_cache_stats"] = {
                **resident_cache.stats,
                "bytes_resident_gib": resident_cache.stats["bytes_resident"] / GIB,
            }
        compute_top1_agreement(results)
        results["summary_table"] = build_summary_table(results)
        results["skipped_configs"] = {
            n: c.get("skipped_reason") for n, c in results["configs"].items() if c.get("status") == "skipped"
        }
        results["memory_safety_aborts"] = {
            n: c.get("abort_reason") for n, c in results["configs"].items() if c.get("status") == "aborted"
        }
        results["metal_memory_mib"] = {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        }
        write_json_atomic(args.output, results)
        print(f"checkpoint written: {args.output} (config {name} status={config_result['status']})")

    print(f"done. final results at {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--progress-file", type=Path, default=PROGRESS_JSON)
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=CONFIG_NAMES,
        default=None,
        help="subset of configs to run (canonical order is always preserved "
        "regardless of the order listed here); default: all of "
        f"{CONFIG_NAMES}",
    )
    parser.add_argument("--max-resident-gib", type=float, default=DEFAULT_MAX_RESIDENT_GIB)
    parser.add_argument("--active-memory-abort-gib", type=float, default=DEFAULT_ACTIVE_MEMORY_ABORT_GIB)
    parser.add_argument("--progress-every-steps", type=int, default=DEFAULT_PROGRESS_EVERY_STEPS)
    parser.add_argument(
        "--max-passage-tokens",
        type=int,
        default=None,
        help="truncate the passage to this many tokens after BOS (default: use the full passage)",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="ignore any existing complete results in --output and rerun every selected config",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="run ONLY a tiny cold/unpatched-path calibration (--calibration-tokens steps) "
        "and exit; does not touch --output or any config checkpoint",
    )
    parser.add_argument("--calibration-tokens", type=int, default=2)
    parser.add_argument("--calibration-output", type=Path, default=CALIBRATION_JSON)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.calibrate:
        run_calibration(args)
        return
    run_full(args)


if __name__ == "__main__":
    main()
