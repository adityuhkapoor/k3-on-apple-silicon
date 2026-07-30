#!/usr/bin/env python3
"""Unattended overnight pipeline: wait for the live shard download to finish,
verify integrity, fill any gaps, then run a full-depth (0-92) K3 forward pass
to produce the project's first real generated token -- and write a
human-readable summary no matter what happens along the way.

Designed to run detached with nobody watching, e.g.:

    cd $HOME/dev/projects/kimi-k3-mac
    nohup .venv312/bin/python k3_probe/overnight_pipeline.py > logs/overnight.log 2>&1 &
    disown

Every phase is wrapped in its own try/except: a failure anywhere is logged
with a full traceback and does NOT prevent later phases (especially the
final summary) from running. Nothing here deletes any file.

Use --dry-run to exercise every code path (shard verification for real,
everything else simulated: no waiting, no relaunching a second downloader
alongside the live one, no real generation) and confirm the summary file is
written correctly.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
K3_PROBE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(K3_PROBE_DIR))

import watch_integrity  # noqa: E402  (needs K3_PROBE_DIR on sys.path)

VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
CACHE_DIR = watch_integrity.DEFAULT_CACHE
HEADERS_DIR = watch_integrity.DEFAULT_HEADERS
LOGS_DIR = REPO_ROOT / "logs"
BENCHMARK_RESULTS_DIR = REPO_ROOT / "benchmark_results"
SUMMARY_PATH = LOGS_DIR / "overnight_summary.txt"

DOWNLOAD_SCRIPT = K3_PROBE_DIR / "download_shards.py"
GENERATE_SCRIPT = K3_PROBE_DIR / "generate_token.py"

# Shard N+1 holds transformer layer N. Shards 1-94 cover layers 0-92 plus
# shard 94's embeddings/final-norm/lm_head -- everything text generation
# needs. Shards 95-96 are vision and are NOT required here.
REQUIRED_SHARD_NUMBERS = list(range(1, 95))
TOTAL_LAYERS = 93
FULL_LAST_LAYER = TOTAL_LAYERS - 1  # 92
BOS_TOKEN_ID = 163584
# Ordinary (non-special) BPE token ids for extra data points; special tokens
# live at 163584-163839, so anything well below that is an ordinary token.
EXTRA_TOKEN_IDS = [1000, 5000, 20000]

MAX_DOWNLOAD_WAIT_S = 8 * 3600
POLL_INTERVAL_S = 60
MAX_RELAUNCH_ATTEMPTS = 2
RELAUNCH_TIMEOUT_S = 4 * 3600
GENERATION_TIMEOUT_S = 3 * 3600
REDUCED_DEPTH_LAYER = 46
SOURCE_IP = "192.168.1.160"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def log_exception(phase: str, exc: BaseException) -> str:
    tb = traceback.format_exc()
    log(f"ERROR in {phase}: {exc!r}")
    log(tb)
    return tb


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def is_download_running() -> bool:
    try:
        result = subprocess.run(
            ["pgrep", "-f", "download_shards.py"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except Exception as exc:
        log(f"WARNING: could not check for a running download_shards.py process ({exc!r}); assuming not running")
        return False


def source_ip_available(ip: str) -> bool:
    """True if `ip` is bindable on this machine right now (interface present)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((ip, 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


# --------------------------------------------------------------------------
# Phase 1: wait for the live download to finish
# --------------------------------------------------------------------------

def wait_for_download(dry_run: bool) -> dict:
    start_ts = ts()
    if dry_run:
        log("[dry-run] Phase 1: skipping the actual wait (the real download is live and must not be touched); "
            "simulating 'nothing to wait for'")
        return {"start": start_ts, "end": ts(), "waited_s": 0, "timed_out": False, "was_running_at_start": None}

    log("Phase 1: checking whether download_shards.py is currently running...")
    running = is_download_running()
    if not running:
        log("Phase 1: download_shards.py is NOT running (already finished, or never started); proceeding immediately")
        return {"start": start_ts, "end": ts(), "waited_s": 0, "timed_out": False, "was_running_at_start": False}

    log("Phase 1: download_shards.py is running; polling every 60s until it exits (giving up after 8h)")
    waited = 0.0
    timed_out = False
    last_hour_logged = -1
    while is_download_running():
        if waited >= MAX_DOWNLOAD_WAIT_S:
            log(
                f"Phase 1: !!!! WARNING WARNING WARNING !!!! download_shards.py is STILL RUNNING after "
                f"{waited / 3600:.2f}h (>= 8h cap). Proceeding to verification with whatever is on disk. "
                "THE DOWNLOAD DID NOT FINISH IN TIME -- results below may be based on an incomplete checkpoint."
            )
            timed_out = True
            break
        time.sleep(POLL_INTERVAL_S)
        waited += POLL_INTERVAL_S
        hour_mark = int(waited // 3600)
        if hour_mark != last_hour_logged:
            log(f"Phase 1: still waiting for download_shards.py... {waited / 60:.0f} min elapsed")
            last_hour_logged = hour_mark
    if not timed_out:
        log(f"Phase 1: download_shards.py has exited after {waited / 60:.1f} min of waiting")
    return {"start": start_ts, "end": ts(), "waited_s": waited, "timed_out": timed_out, "was_running_at_start": True}


# --------------------------------------------------------------------------
# Phase 2: verify shard completeness/integrity (via watch_integrity, no dup)
# --------------------------------------------------------------------------

def verify_shards() -> dict:
    """Real, read-only scan -- safe to run even while a download is live
    (watch_integrity.scan only opens files whose size already matches the
    expected final size, per its own module docstring)."""
    log(f"Phase 2: scanning shards via watch_integrity.scan(cache={CACHE_DIR}, headers={HEADERS_DIR})")
    records = watch_integrity.scan(CACHE_DIR, HEADERS_DIR)
    totals = watch_integrity.summarize(records)
    by_name = {r["file"]: r for r in records}
    required_names = [f"model-{n:05d}-of-000096.safetensors" for n in REQUIRED_SHARD_NUMBERS]
    missing_or_bad = []
    for name in required_names:
        rec = by_name.get(name)
        status = rec.get("status") if rec else "not_found"
        if status != "ok":
            missing_or_bad.append((name, status))
    required_complete = not missing_or_bad

    out_path = BENCHMARK_RESULTS_DIR / "integrity_status_overnight.json"
    try:
        watch_integrity.write_report(out_path, records)
    except Exception as exc:
        log(f"Phase 2: WARNING could not write integrity report to {out_path}: {exc!r}")

    log(
        f"Phase 2: totals ok={totals['ok']} corrupt={totals['corrupt']} "
        f"in_progress={totals['in_progress']} missing={totals['missing']} "
        f"reference_header_error={totals['reference_header_error']}"
    )
    if required_complete:
        log("Phase 2: all required shards (1-94) are present and OK")
    else:
        preview = ", ".join(f"{n}:{s}" for n, s in missing_or_bad[:10])
        more = f" (+{len(missing_or_bad) - 10} more)" if len(missing_or_bad) > 10 else ""
        log(f"Phase 2: {len(missing_or_bad)}/{len(required_names)} required shards are NOT ok: {preview}{more}")

    return {
        "totals": totals,
        "required_complete": required_complete,
        "missing_or_bad": missing_or_bad,
        "required_count": len(required_names),
    }


# --------------------------------------------------------------------------
# Phase 3: relaunch download_shards.py (at most twice) to fill gaps
# --------------------------------------------------------------------------

def relaunch_download(attempt: int, dry_run: bool) -> dict:
    ip_ok = source_ip_available(SOURCE_IP)
    cmd = [str(VENV_PYTHON), str(DOWNLOAD_SCRIPT), "--workers", "12"]
    if ip_ok:
        cmd += ["--source-ip", SOURCE_IP]

    if dry_run:
        path_desc = "with --source-ip" if ip_ok else "WITHOUT --source-ip (interface not available)"
        log(f"[dry-run] Phase 3 attempt {attempt}: source IP {SOURCE_IP} available={ip_ok}; "
            f"would relaunch {path_desc}: {' '.join(cmd)} -- SKIPPED (the real download is live, must not touch it)")
        return {"attempt": attempt, "dry_run": True, "used_source_ip": ip_ok, "returncode": None, "path": "dry_run"}

    if ip_ok:
        log(f"Phase 3 attempt {attempt}: source IP {SOURCE_IP} is available; relaunching WITH --source-ip")
        path = "with_source_ip"
    else:
        log(f"Phase 3 attempt {attempt}: source IP {SOURCE_IP} is NOT available on this machine right now "
            "(interface changed?); falling back to relaunching WITHOUT --source-ip")
        path = "without_source_ip_fallback"

    log(f"Phase 3 attempt {attempt}: running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=RELAUNCH_TIMEOUT_S
        )
        log(f"Phase 3 attempt {attempt}: download_shards.py exited with code {result.returncode}")
        if result.stdout:
            log("Phase 3 stdout tail:\n" + "\n".join(result.stdout.splitlines()[-40:]))
        if result.stderr:
            log("Phase 3 stderr tail:\n" + "\n".join(result.stderr.splitlines()[-40:]))
        return {"attempt": attempt, "dry_run": False, "used_source_ip": ip_ok, "returncode": result.returncode, "path": path}
    except subprocess.TimeoutExpired:
        log(f"Phase 3 attempt {attempt}: TIMED OUT after {RELAUNCH_TIMEOUT_S / 3600:.1f}h; proceeding with whatever is on disk")
        return {"attempt": attempt, "dry_run": False, "used_source_ip": ip_ok, "returncode": None, "path": path, "timed_out": True}


def ensure_shards(dry_run: bool) -> tuple[dict, list]:
    verify_result = verify_shards()
    relaunches: list = []
    attempt = 0
    while not verify_result["required_complete"] and attempt < MAX_RELAUNCH_ATTEMPTS:
        attempt += 1
        relaunches.append(relaunch_download(attempt, dry_run))
        verify_result = verify_shards()
    if not verify_result["required_complete"] and relaunches:
        log(f"Phase 3: still incomplete after {len(relaunches)} relaunch attempt(s); proceeding with whatever is available")
    return verify_result, relaunches


# --------------------------------------------------------------------------
# Phases 4-6: generation
# --------------------------------------------------------------------------

def run_generation_subprocess(token_id: int, last_layer, json_path: Path, dry_run: bool) -> dict:
    """`last_layer` is an int, or None to let generate_token.py auto-detect
    the deepest fully-downloaded layer (its own --last-layer default)."""
    cmd = [str(VENV_PYTHON), str(GENERATE_SCRIPT), "--token-id", str(token_id), "--json", str(json_path)]
    if last_layer is not None:
        cmd += ["--last-layer", str(last_layer)]

    if dry_run:
        log(f"[dry-run] would run: {' '.join(cmd)} -- SKIPPED (no real generation in dry-run)")
        return {"dry_run": True, "cmd": cmd, "returncode": None, "ok": False}

    log(f"running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=GENERATION_TIMEOUT_S
        )
        log(f"generate_token.py exited {result.returncode}")
        if result.stdout:
            log("generate_token.py stdout:\n" + result.stdout)
        if result.stderr:
            log("generate_token.py stderr:\n" + result.stderr)
        return {"dry_run": False, "cmd": cmd, "returncode": result.returncode, "ok": result.returncode == 0}
    except subprocess.TimeoutExpired:
        log(f"ERROR: generate_token.py timed out after {GENERATION_TIMEOUT_S / 3600:.1f}h (token_id={token_id}, last_layer={last_layer})")
        return {"dry_run": False, "cmd": cmd, "returncode": None, "ok": False, "error": "timeout"}
    except Exception as exc:
        log(f"ERROR: generate_token.py subprocess raised: {exc!r} (token_id={token_id}, last_layer={last_layer})")
        return {"dry_run": False, "cmd": cmd, "returncode": None, "ok": False, "error": repr(exc)}


def run_full_depth_and_extras(dry_run: bool) -> tuple[list, Path]:
    """Steps 4 + 5: full-depth (0-92) run for BOS, then a few extra tokens.
    Only called once shards 1-94 are confirmed complete and valid."""
    gen_results = []
    json_path = BENCHMARK_RESULTS_DIR / "first_token_full_depth_2026-07-27.json"
    log(f"Phase 4: FULL-DEPTH (layers 0-{FULL_LAST_LAYER}) generation for BOS token {BOS_TOKEN_ID} -> {json_path}")
    result = run_generation_subprocess(BOS_TOKEN_ID, FULL_LAST_LAYER, json_path, dry_run)
    gen_results.append({"token_id": BOS_TOKEN_ID, "last_layer": FULL_LAST_LAYER, "json_path": str(json_path),
                         "role": "primary_bos_full_depth", **result})

    primary_ok = dry_run or result["ok"]

    if not dry_run and not result["ok"]:
        log(
            f"Phase 4: full-depth generation FAILED (returncode={result.get('returncode')}). This may be memory "
            f"pressure. Retrying ONCE at reduced depth --last-layer {REDUCED_DEPTH_LAYER} purely to capture "
            "evidence of how far execution got. THIS RETRY IS A TRUNCATED RUN, NOT A VALID PREDICTION."
        )
        reduced_json = BENCHMARK_RESULTS_DIR / "first_token_reduced_depth_retry_2026-07-27.json"
        retry_result = run_generation_subprocess(BOS_TOKEN_ID, REDUCED_DEPTH_LAYER, reduced_json, dry_run)
        gen_results.append({"token_id": BOS_TOKEN_ID, "last_layer": REDUCED_DEPTH_LAYER, "json_path": str(reduced_json),
                             "role": "reduced_depth_retry_after_failure", **retry_result})

    if primary_ok:
        for i, tok in enumerate(EXTRA_TOKEN_IDS, start=1):
            extra_json = BENCHMARK_RESULTS_DIR / f"extra_token_{tok}_full_depth_2026-07-27.json"
            log(f"Phase 5: full-depth generation for extra token id {tok} ({i}/{len(EXTRA_TOKEN_IDS)}) -> {extra_json}")
            extra_result = run_generation_subprocess(tok, FULL_LAST_LAYER, extra_json, dry_run)
            gen_results.append({"token_id": tok, "last_layer": FULL_LAST_LAYER, "json_path": str(extra_json),
                                 "role": "extra_full_depth", **extra_result})
    else:
        log("Phase 5: SKIPPED -- primary full-depth generation did not succeed, so no extra tokens were run")

    return gen_results, json_path


def run_truncated_fallback(dry_run: bool) -> tuple[list, Path]:
    """Step 6: required shards are NOT all complete. Run the deepest
    contiguous depth actually available (generate_token.py auto-detects this
    itself when --last-layer is omitted) and label it clearly as truncated."""
    log("Phase 6: required shards 1-94 are NOT all complete/valid -- will NOT run a full-depth generation.")
    log("Phase 6: running the deepest contiguous depth actually available instead. "
        "This is a PLUMBING TEST ONLY and is NOT a valid model prediction.")
    json_path = BENCHMARK_RESULTS_DIR / "first_token_truncated_2026-07-27.json"
    result = run_generation_subprocess(BOS_TOKEN_ID, None, json_path, dry_run)
    gen_results = [{"token_id": BOS_TOKEN_ID, "last_layer": "auto (deepest available)", "json_path": str(json_path),
                     "role": "truncated_fallback_NOT_VALID", **result}]
    if not dry_run:
        if result["ok"]:
            log(f"Phase 6: truncated fallback run finished; see {json_path} -- valid_prediction is expected to be false")
        else:
            log(f"Phase 6: truncated fallback run also failed (returncode={result.get('returncode')})")
    return gen_results, json_path


# --------------------------------------------------------------------------
# Phase 7: summary
# --------------------------------------------------------------------------

def extract_top5(json_path: Path) -> list[dict]:
    try:
        if not json_path.exists():
            return []
        data = json.loads(json_path.read_text())
        if not data.get("valid_prediction"):
            return []
        candidates = data.get("top_candidates", [])[:5]
        return [
            {"rank": i + 1, "token_id": c["token_id"], "probability": c["probability"], "text": c["text"]}
            for i, c in enumerate(candidates)
        ]
    except Exception as exc:
        log(f"WARNING: could not extract top-5 from {json_path}: {exc!r}")
        return []


def extract_peak_memory_mib(json_paths: list) -> float | None:
    peaks = []
    for p in json_paths:
        try:
            p = Path(p)
            if p.exists():
                data = json.loads(p.read_text())
                mem = data.get("metal_memory_mib", {}).get("peak")
                if mem is not None:
                    peaks.append(float(mem))
        except Exception:
            continue
    return max(peaks) if peaks else None


def write_summary(context: dict) -> None:
    lines = []
    lines.append("=" * 72)
    lines.append("OVERNIGHT PIPELINE SUMMARY")
    lines.append(f"Generated: {ts()}    (dry_run={context['dry_run']})")
    lines.append("=" * 72)
    lines.append("")

    lines.append("PHASE TIMELINE")
    for name, info in context["phase_timing"].items():
        extra = f"  [ERROR: {info['error']}]" if info.get("error") else ""
        lines.append(f"  {name}: start={info.get('start', '?')}  end={info.get('end', '?')}{extra}")
    lines.append("")

    vr = context["verify_result"]
    totals = vr["totals"]
    lines.append("SHARD STATUS (final verification, watch_integrity.scan)")
    lines.append(f"  ok={totals['ok']}  corrupt={totals['corrupt']}  in_progress={totals['in_progress']}  "
                 f"missing={totals['missing']}  reference_header_error={totals['reference_header_error']}")
    lines.append(f"  required shards 1-94 all complete and valid: {vr['required_complete']}")
    if vr["missing_or_bad"]:
        preview = ", ".join(f"{n}:{s}" for n, s in vr["missing_or_bad"][:20])
        more = f" (+{len(vr['missing_or_bad']) - 20} more)" if len(vr["missing_or_bad"]) > 20 else ""
        lines.append(f"  missing/bad required shards ({len(vr['missing_or_bad'])}/{vr['required_count']}): {preview}{more}")
    lines.append("")

    lines.append("DOWNLOAD RELAUNCH ATTEMPTS (to fill gaps, max 2)")
    if context["relaunches"]:
        for r in context["relaunches"]:
            lines.append(f"  attempt {r['attempt']}: used_source_ip={r.get('used_source_ip')} "
                         f"returncode={r.get('returncode')} dry_run={r.get('dry_run')}")
    else:
        lines.append("  none needed")
    lines.append("")

    lines.append("GENERATION RESULTS")
    lines.append(f"  Valid full-depth (0-92) prediction produced: {context['valid_full_depth_produced']}")
    for g in context["gen_results"]:
        lines.append(f"  - role={g.get('role'):32s} token_id={g.get('token_id')!s:8s} "
                     f"last_layer={g.get('last_layer')!s:6s} ok={g.get('ok')}  json={g.get('json_path')}")
    lines.append("")

    if context["top5"]:
        lines.append("TOP-5 TOKENS (primary BOS full-depth run -- a VALID model prediction)")
        for c in context["top5"]:
            lines.append(f"  #{c['rank']}  token_id={c['token_id']:6d}  p={c['probability']:.6f}  text={c['text']!r}")
    else:
        lines.append("TOP-5 TOKENS: N/A -- no valid full-depth prediction was produced. "
                     "Any truncated/reduced-depth output above is a plumbing test only, NOT a real prediction.")
    lines.append("")

    peak = context["peak_memory_mib"]
    lines.append(f"PEAK MLX METAL MEMORY: {f'{peak:.1f} MiB' if peak is not None else 'unknown (no generation JSON produced)'}")
    lines.append(f"TOTAL WALL TIME: {context['total_wall_time']}")
    lines.append("")

    lines.append("ERRORS ENCOUNTERED")
    if context["errors"]:
        for e in context["errors"]:
            lines.append(f"  [{e['phase']}] {e['message']}")
        lines.append("  (full tracebacks are in the pipeline log)")
    else:
        lines.append("  none")
    lines.append("=" * 72)

    text = "\n".join(lines) + "\n"
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(text)
    log(f"Phase 7: wrote summary to {SUMMARY_PATH}")
    print(text, flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                         help="exercise all logic/reporting paths without waiting for the download or running real generation")
    args = parser.parse_args()
    dry_run = args.dry_run

    pipeline_start = time.monotonic()
    log("=" * 72)
    log(f"overnight_pipeline.py starting (dry_run={dry_run})")
    log("=" * 72)

    phase_timing: dict = {}
    errors: list = []
    verify_result = {"totals": {"ok": 0, "corrupt": 0, "in_progress": 0, "missing": 0, "reference_header_error": 0},
                      "required_complete": False, "missing_or_bad": [], "required_count": len(REQUIRED_SHARD_NUMBERS)}
    relaunches: list = []
    gen_results: list = []
    primary_json_path = None
    valid_full_depth_produced = False
    top5: list = []
    peak_memory_mib = None

    # ---- Phase 1 ----
    try:
        phase_timing["phase1_wait_for_download"] = wait_for_download(dry_run)
    except Exception as exc:
        tb = log_exception("phase1_wait_for_download", exc)
        errors.append({"phase": "phase1_wait_for_download", "message": repr(exc), "traceback": tb})
        phase_timing["phase1_wait_for_download"] = {"start": ts(), "end": ts(), "error": str(exc)}

    # ---- Phase 2 + 3 ----
    try:
        p_start = ts()
        verify_result, relaunches = ensure_shards(dry_run)
        phase_timing["phase2_3_verify_and_relaunch"] = {"start": p_start, "end": ts()}
    except Exception as exc:
        tb = log_exception("phase2_3_verify_and_relaunch", exc)
        errors.append({"phase": "phase2_3_verify_and_relaunch", "message": repr(exc), "traceback": tb})
        phase_timing["phase2_3_verify_and_relaunch"] = {"start": ts(), "end": ts(), "error": str(exc)}

    # ---- Phase 4/5/6 ----
    try:
        p_start = ts()
        if dry_run:
            log("[dry-run] Phase 4-6: exercising BOTH the full-depth path and the truncated-fallback path "
                "for verification (real shard state right now is only partial, so forcing the full-depth "
                "path here is synthetic -- clearly a dry-run-only exercise, not a real capability claim).")
            gen_full, primary_json_path = run_full_depth_and_extras(dry_run=True)
            gen_trunc, _ = run_truncated_fallback(dry_run=True)
            gen_results = gen_full + gen_trunc
            valid_full_depth_produced = False
        elif verify_result["required_complete"]:
            gen_results, primary_json_path = run_full_depth_and_extras(dry_run=False)
            valid_full_depth_produced = any(
                g.get("role") == "primary_bos_full_depth" and g.get("ok") for g in gen_results
            )
        else:
            log("Phase 4: SKIPPED -- required shards 1-94 are incomplete; see Phase 6 truncated fallback")
            gen_results, primary_json_path = run_truncated_fallback(dry_run=False)
            valid_full_depth_produced = False
        phase_timing["phase4_5_6_generation"] = {"start": p_start, "end": ts()}
    except Exception as exc:
        tb = log_exception("phase4_5_6_generation", exc)
        errors.append({"phase": "phase4_5_6_generation", "message": repr(exc), "traceback": tb})
        phase_timing["phase4_5_6_generation"] = {"start": ts(), "end": ts(), "error": str(exc)}

    # ---- post-processing: top-5 + peak memory ----
    try:
        if valid_full_depth_produced and primary_json_path is not None:
            top5 = extract_top5(primary_json_path)
        json_paths = [g["json_path"] for g in gen_results if g.get("json_path")]
        peak_memory_mib = extract_peak_memory_mib(json_paths)
    except Exception as exc:
        tb = log_exception("post_processing", exc)
        errors.append({"phase": "post_processing", "message": repr(exc), "traceback": tb})

    total_wall_time = time.monotonic() - pipeline_start
    context = dict(
        dry_run=dry_run,
        phase_timing=phase_timing,
        verify_result=verify_result,
        relaunches=relaunches,
        gen_results=gen_results,
        valid_full_depth_produced=valid_full_depth_produced,
        top5=top5,
        peak_memory_mib=peak_memory_mib,
        total_wall_time=fmt_duration(total_wall_time),
        errors=errors,
    )

    # ---- Phase 7: ALWAYS write a summary ----
    try:
        write_summary(context)
    except Exception as exc:
        log_exception("phase7_write_summary", exc)
        try:
            SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
            SUMMARY_PATH.write_text(
                "OVERNIGHT PIPELINE SUMMARY (minimal fallback -- error writing the full summary)\n"
                f"Generated: {ts()}\nError: {exc!r}\nSee logs/overnight.log for full detail.\n"
            )
        except Exception:
            log("CRITICAL: could not write even the minimal fallback summary")

    log(f"overnight_pipeline.py finished. total wall time = {fmt_duration(total_wall_time)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as top_exc:  # absolute last resort -- never crash silently
        print(f"[{ts()}] FATAL: unhandled exception escaped main(): {top_exc!r}", flush=True)
        traceback.print_exc()
        try:
            SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
            SUMMARY_PATH.write_text(
                "OVERNIGHT PIPELINE SUMMARY -- FATAL ERROR\n"
                f"Generated: {ts()}\n"
                "The pipeline crashed with an unhandled exception before it could finish normally.\n"
                f"Error: {top_exc!r}\nSee logs/overnight.log for the traceback.\n"
            )
        except Exception:
            pass
        sys.exit(1)
