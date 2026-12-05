"""Self-contained Windows-native multi-round overnight pipeline (100% detached from SSH / Mac sleep).

Runs sequentially on Windows RTX 4060 via Windows Task Scheduler (`schtasks`), with:
  - Continuous timestamped logging (`D:\AI4COC\runs\overnight_th19_threat.log`)
  - Windows keep-awake (`SetThreadExecutionState`)
  - Auto ADB reconnect + Attacker return-home recovery between stages
  - `result.png` 9/9 troop-deployment audit + circuit breaker
  - Strict Device 4 holdout enforcement (`--no-record-bc` on all Device 4 benchmarks)

Pipeline stages (~5.5h total):
  Stage 1: Collect 36 TH19 3-axis threat-aware eps (A/B x 2 rounds, v3b UCB + iter9 + flank-explore)
           -> runs/grp-th19-threat-r1-ab36
  Stage 2: Train Round-1 threat-aware models:
           - models/flank-hero-micro-v2.pt (31-dim, pure new threat features)
           - models/stage2-rl-iter11.pt    (34-dim, warm-started 28->34 from iter9, ul=0.09, kl=0.14)
  Stage 3: Collect 36 MORE on-policy threat-aware eps (A/B x 2 rounds, v3b UCB + iter11 + flank-v2)
           -> runs/grp-th19-threat-r2-ab36  (total 72 brand-new threat-aware episodes!)
  Stage 4: Train Final threat-aware models:
           - models/flank-hero-micro-v3.pt (31-dim, all 72 new threat-aware episodes)
           - models/stage2-rl-iter12.pt    (34-dim, warm-started from iter11, rl_mix=0.65)
           - models/opening-planner-v4.pt  (pure-72 frozen-backbone fine-tune on ~175+ episodes)
  Stage 5: Device 4 strictly held-out unseen 9-base benchmarks (--no-record-bc --record-video):
           - 5a: val-dev4-v3b-rl11-flank2-all9  (v3b + iter11 + flank-v2)
           - 5b: val-dev4-v3b-rl12-flank3-all9  (v3b + iter12 + flank-v3)
           - 5c: val-dev4-v4-rl12-flank3-all9   (v4  + iter12 + flank-v3)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\AI4COC")
PY = str(ROOT / "yolo-cuda" / "Scripts" / "python.exe")
ADB = r"D:\MuMuPlayer\nx_device\15.0\shell\adb.exe"
LOG_PATH = ROOT / "runs" / "overnight_th19_threat.log"
SUMMARY_PATH = ROOT / "runs" / "overnight_th19_threat_summary.json"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def keep_windows_awake() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        except Exception:
            pass


def run_step(name: str, cmd: list[str], *, check: bool = False) -> int:
    keep_windows_awake()
    log(f"=== START {name} ===")
    log("CMD: " + " ".join(cmd))
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env)
    dur_m = (time.monotonic() - t0) / 60.0
    log(f"=== END {name} | rc={proc.returncode} | elapsed={dur_m:.1f} min ===")
    if check and proc.returncode != 0:
        raise RuntimeError(f"Step {name} exited with rc={proc.returncode}")
    return proc.returncode


def ensure_adb_and_home() -> None:
    """Reconnect both MuMu devices and cleanly return Attacker (16480) to Home Village."""
    try:
        for ser in ("127.0.0.1:16448", "127.0.0.1:16480"):
            subprocess.run([ADB, "connect", ser], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        from capture_realistic_layouts import leave_battle, read_frame, taps
        from recognize_hud import BATTLE_REFERENCE, REFERENCE, RESULT_REFERENCE, normalized_image

        atk_adb = [ADB, "-s", "127.0.0.1:16480"]
        templates = [normalized_image(p)[0] for p in (REFERENCE, BATTLE_REFERENCE, RESULT_REFERENCE)]
        _, _, phase = read_frame(atk_adb, templates)
        log(f"[PREFLIGHT] Attacker 16480 phase={phase}")
        if phase in ("pre_deployment", "battle"):
            leave_battle(atk_adb, templates)
            time.sleep(2.5)
        elif phase == "result":
            taps(atk_adb, "input tap 902 1193")
            time.sleep(3.0)
    except Exception as exc:
        log(f"[PREFLIGHT] Warning during ADB/home recovery: {exc}")


def clean_incomplete_dirs(run_root: Path) -> None:
    if not run_root.exists():
        return
    for d in sorted(run_root.iterdir()):
        if not d.is_dir():
            continue
        rj = d / "run.json"
        if not rj.exists():
            shutil.rmtree(d, ignore_errors=True)
            log(f"[CLEAN] Removed partial dir (no run.json): {d.name}")
            continue
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
            if data.get("final_destruction") is None:
                shutil.rmtree(d, ignore_errors=True)
                log(f"[CLEAN] Removed partial dir (no result): {d.name}")
        except Exception:
            shutil.rmtree(d, ignore_errors=True)


def read_fc_metrics(run_dir: Path) -> dict | None:
    p = run_dir / "fc_summary.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    eps = d.get("episodes") or []
    audit_pass = sum(1 for e in eps if e.get("audit_pass", True))
    return {
        "completed": d.get("completed"),
        "target": d.get("target"),
        "audit_pass": audit_pass,
        "mean_destruction": d.get("mean_destruction"),
        "mean_stars": d.get("mean_stars"),
        "three_star_count": d.get("three_star_count"),
    }


def count_valid_eps(run_dir: Path, required_file: str = "bc-trajectory.npz") -> int:
    if not run_dir.exists():
        return 0
    return sum(1 for _ in run_dir.rglob(required_file))


def existing_dirs(paths: list[Path]) -> list[str]:
    return [str(p) for p in paths if p.exists()]


def main() -> None:
    keep_windows_awake()
    log("===================================================================")
    log("AI4COC OVERNIGHT TH19 3-AXIS THREAT PIPELINE STARTED (DETACHED)")
    log("===================================================================")

    summary: dict = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}}

    def save_summary() -> None:
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    save_summary()

    # Historical pure-72 opening dirs & pure-DPS Stage 2 dirs (Device 4 NEVER included!)
    pure72_history = [
        ROOT / "runs" / "grp-opening-v2-ab36-r1",
        ROOT / "runs" / "grp-opening-v2-ab36-r1b",
        ROOT / "runs" / "grp-opening-v2-ab36-r2",
        ROOT / "runs" / "grp-joint-ucb-v3-ab36",
        ROOT / "runs" / "grp-v3b-rl9-flank-ab36",
    ]
    pure_dps_bc_dirs = [
        ROOT / "runs" / "grp-stage2-dps-ab18-r1",
        ROOT / "runs" / "grp-opening-explore-ab36-r1",
        ROOT / "runs" / "grp-opening-explore-ab36-r1b",
        ROOT / "runs" / "grp-opening-explore-ab36-r2",
        ROOT / "runs" / "grp-opening-v2-ab36-r1",
        ROOT / "runs" / "grp-opening-v2-ab36-r1b",
        ROOT / "runs" / "grp-opening-v2-ab36-r2",
        ROOT / "runs" / "grp-joint-ucb-v3-ab36",
        ROOT / "runs" / "grp-v3b-rl9-flank-ab36",
    ]

    op_v3b = ROOT / "models" / "opening-planner-v3b.pt"
    op_v2 = ROOT / "models" / "opening-planner-v2.pt"
    iter9_ckpt = ROOT / "models" / "stage2-rl-iter9.pt"

    r1_dir = ROOT / "runs" / "grp-th19-threat-r1-ab36"
    r2_dir = ROOT / "runs" / "grp-th19-threat-r2-ab36"
    flank_v2 = ROOT / "models" / "flank-hero-micro-v2.pt"
    flank_v3 = ROOT / "models" / "flank-hero-micro-v3.pt"
    iter11_ckpt = ROOT / "models" / "stage2-rl-iter11.pt"
    iter12_ckpt = ROOT / "models" / "stage2-rl-iter12.pt"
    op_v4 = ROOT / "models" / "opening-planner-v4.pt"

    # ------------------------------------------------------------------
    # Stage 1: Round-1 Collection (36 eps on A/B with new TH19 3-axis probes)
    # ------------------------------------------------------------------
    ensure_adb_and_home()
    rc1 = run_step(
        "Stage1_Collect_TH19_Threat_R1_AB36",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--defender-accounts", "A,B",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "2",
            "--opening-planner", str(op_v3b),
            "--opening-temp", "0.0",
            "--opening-explore", "ucb",
            "--opening-history-dirs", *existing_dirs(pure72_history),
            "--stage2-policy", str(iter9_ckpt),
            "--stage2-temp", "0.0",
            "--flank-explore",
            "--record-bc",
            "--max-consecutive-failures", "3",
            "--out-root", str(r1_dir),
        ],
        check=False,
    )
    clean_incomplete_dirs(r1_dir)
    r1_n_bc = count_valid_eps(r1_dir, "bc-trajectory.npz")
    r1_n_flank = count_valid_eps(r1_dir, "flank_micro.npz")
    summary["stages"]["stage1_collect_r1"] = {
        "rc": rc1,
        "n_bc": r1_n_bc,
        "n_flank": r1_n_flank,
        "metrics": read_fc_metrics(r1_dir),
    }
    save_summary()

    # ------------------------------------------------------------------
    # Stage 2: Train Round-1 Threat-Aware Models (flank-v2 + iter11)
    # ------------------------------------------------------------------
    if r1_n_flank >= 8:
        run_step(
            "Stage2a_Diag_FlankMicro_V2",
            [PY, "-u", "-m", "flank_micro.train", "--data-dirs", str(r1_dir), "--diag-only"],
            check=False,
        )
        rc2a = run_step(
            "Stage2a_Train_FlankMicro_V2",
            [
                PY, "-u", "-m", "flank_micro.train",
                "--data-dirs", str(r1_dir),
                "--out", str(flank_v2),
                "--bc-epochs", "20",
                "--rl-epochs", "16",
                "--batch-size", "64",
                "--ul-coef", "0.35",
                "--kl-coef", "0.15",
            ],
            check=False,
        )
        f2_meta = (
            json.loads(flank_v2.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            if flank_v2.with_suffix(".metrics.json").exists()
            else {}
        )
        summary["stages"]["stage2a_train_flank_v2"] = {"rc": rc2a, "exists": flank_v2.exists(), "metrics": f2_meta}
    else:
        log(f"[SKIP] Stage2a skipped (only {r1_n_flank} flank episodes in {r1_dir})")
        summary["stages"]["stage2a_train_flank_v2"] = {"skipped": True, "n_flank": r1_n_flank}
    save_summary()

    if r1_n_bc >= 8:
        rc2b = run_step(
            "Stage2b_Train_Stage2_RL_Iter11",
            [
                PY, "-u", "-m", "stage2.train_rl",
                "--init-ckpt", str(iter9_ckpt),
                "--bc-dirs", *existing_dirs(pure_dps_bc_dirs),
                "--rl-dirs", str(r1_dir),
                "--out", str(iter11_ckpt),
                "--epochs", "10",
                "--min-save-epoch", "3",
                "--batch-size", "24",
                "--epoch-samples", "10000",
                "--lr", "3e-5",
                "--rl-mix-ratio", "0.55",
                "--unlikelihood-coef", "0.09",
                "--kl-coef", "0.14",
            ],
            check=False,
        )
        i11_meta = (
            json.loads(iter11_ckpt.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            if iter11_ckpt.with_suffix(".metrics.json").exists()
            else {}
        )
        summary["stages"]["stage2b_train_iter11"] = {"rc": rc2b, "exists": iter11_ckpt.exists(), "metrics": i11_meta}
    else:
        log(f"[SKIP] Stage2b skipped (only {r1_n_bc} bc episodes in {r1_dir})")
        summary["stages"]["stage2b_train_iter11"] = {"skipped": True, "n_bc": r1_n_bc}
    save_summary()

    # ------------------------------------------------------------------
    # Stage 3: Round-2 On-Policy Threat-Aware Collection (36 eps on A/B)
    # ------------------------------------------------------------------
    ensure_adb_and_home()
    r2_stage2 = iter11_ckpt if iter11_ckpt.exists() else iter9_ckpt
    r2_cmd = [
        PY, "-u", "run_dual_fc.py",
        "--defender-serial", "127.0.0.1:16448",
        "--attacker-serial", "127.0.0.1:16480",
        "--adb", ADB,
        "--chat-mode", "group",
        "--defender-accounts", "A,B",
        "--layouts", "1,2,3,4,5,6,7,8,9",
        "--rounds", "2",
        "--opening-planner", str(op_v3b),
        "--opening-temp", "0.0",
        "--opening-explore", "ucb",
        "--opening-history-dirs", *existing_dirs([*pure72_history, r1_dir]),
        "--stage2-policy", str(r2_stage2),
        "--stage2-temp", "0.0",
        "--record-bc",
        "--max-consecutive-failures", "3",
        "--out-root", str(r2_dir),
    ]
    if flank_v2.exists():
        r2_cmd += ["--flank-policy", str(flank_v2)]
    else:
        r2_cmd += ["--flank-explore"]

    rc3 = run_step("Stage3_Collect_TH19_Threat_R2_AB36", r2_cmd, check=False)
    clean_incomplete_dirs(r2_dir)
    r2_n_bc = count_valid_eps(r2_dir, "bc-trajectory.npz")
    r2_n_flank = count_valid_eps(r2_dir, "flank_micro.npz")
    summary["stages"]["stage3_collect_r2"] = {
        "rc": rc3,
        "stage2_used": r2_stage2.name,
        "flank_used": flank_v2.name if flank_v2.exists() else "flank-explore",
        "n_bc": r2_n_bc,
        "n_flank": r2_n_flank,
        "metrics": read_fc_metrics(r2_dir),
    }
    save_summary()

    # ------------------------------------------------------------------
    # Stage 4: Train Final Threat-Aware Models (flank-v3 + iter12 + opening-v4)
    # ------------------------------------------------------------------
    new_threat_dirs = [d for d in (r1_dir, r2_dir) if count_valid_eps(d, "flank_micro.npz") > 0]
    total_new_flank = r1_n_flank + r2_n_flank
    if new_threat_dirs and total_new_flank >= 12 and r2_n_flank >= 6:
        run_step(
            "Stage4a_Diag_FlankMicro_V3",
            [PY, "-u", "-m", "flank_micro.train", "--data-dirs", *[str(d) for d in new_threat_dirs], "--diag-only"],
            check=False,
        )
        rc4a = run_step(
            "Stage4a_Train_FlankMicro_V3",
            [
                PY, "-u", "-m", "flank_micro.train",
                "--data-dirs", *[str(d) for d in new_threat_dirs],
                "--out", str(flank_v3),
                "--bc-epochs", "22",
                "--rl-epochs", "18",
                "--batch-size", "64",
                "--ul-coef", "0.35",
                "--kl-coef", "0.15",
            ],
            check=False,
        )
        f3_meta = (
            json.loads(flank_v3.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            if flank_v3.with_suffix(".metrics.json").exists()
            else {}
        )
        summary["stages"]["stage4a_train_flank_v3"] = {"rc": rc4a, "exists": flank_v3.exists(), "metrics": f3_meta}
    else:
        log(f"[SKIP] Stage4a skipped (r1={r1_n_flank}, r2={r2_n_flank})")
        summary["stages"]["stage4a_train_flank_v3"] = {"skipped": True, "r1_flank": r1_n_flank, "r2_flank": r2_n_flank}
    save_summary()

    new_bc_dirs = [d for d in (r1_dir, r2_dir) if count_valid_eps(d, "bc-trajectory.npz") > 0]
    if new_bc_dirs and r2_n_bc >= 6:
        init_12 = iter11_ckpt if iter11_ckpt.exists() else iter9_ckpt
        rc4b = run_step(
            "Stage4b_Train_Stage2_RL_Iter12",
            [
                PY, "-u", "-m", "stage2.train_rl",
                "--init-ckpt", str(init_12),
                "--bc-dirs", *existing_dirs(pure_dps_bc_dirs),
                "--rl-dirs", *[str(d) for d in new_bc_dirs],
                "--out", str(iter12_ckpt),
                "--epochs", "10",
                "--min-save-epoch", "3",
                "--batch-size", "24",
                "--epoch-samples", "10000",
                "--lr", "2.5e-5",
                "--rl-mix-ratio", "0.65",
                "--unlikelihood-coef", "0.09",
                "--kl-coef", "0.14",
            ],
            check=False,
        )
        i12_meta = (
            json.loads(iter12_ckpt.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            if iter12_ckpt.with_suffix(".metrics.json").exists()
            else {}
        )
        summary["stages"]["stage4b_train_iter12"] = {"rc": rc4b, "exists": iter12_ckpt.exists(), "metrics": i12_meta}
    else:
        log(f"[SKIP] Stage4b skipped (r1={r1_n_bc}, r2={r2_n_bc})")
        summary["stages"]["stage4b_train_iter12"] = {"skipped": True, "r1_bc": r1_n_bc, "r2_bc": r2_n_bc}
    save_summary()

    # Stage 4c: Train Opening Planner v4 (frozen backbone from v2 on all pure-72 episodes)
    if (r1_n_bc + r2_n_bc) >= 12 and op_v2.exists():
        rc4c = run_step(
            "Stage4c_Train_OpeningPlanner_V4",
            [
                PY, "-u", "-m", "opening_planner.train",
                "--init-ckpt", str(op_v2),
                "--freeze-backbone",
                "--reweight-qshift",
                "--epochs", "35",
                "--batch-size", "48",
                "--base-ch", "24",
                "--lr", "2e-4",
                "--data-dirs", *existing_dirs([*pure72_history, r1_dir, r2_dir]),
                "--out", str(op_v4),
            ],
            check=False,
        )
        v4_meta = (
            json.loads(op_v4.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            if op_v4.with_suffix(".metrics.json").exists()
            else {}
        )
        summary["stages"]["stage4c_train_opening_v4"] = {"rc": rc4c, "exists": op_v4.exists(), "metrics": v4_meta}
    else:
        summary["stages"]["stage4c_train_opening_v4"] = {"skipped": True}
    save_summary()

    # ------------------------------------------------------------------
    # Stage 5: Strictly Held-Out Device 4 Benchmarks (16480 self-FC, --no-record-bc!)
    # ------------------------------------------------------------------
    def run_dev4_val(stage_key: str, step_name: str, out_dir: Path, op_ckpt: Path, s2_ckpt: Path, fl_ckpt: Path | None) -> None:
        ensure_adb_and_home()
        cmd = [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16480",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "1",
            "--opening-planner", str(op_ckpt),
            "--opening-temp", "0.0",
            "--stage2-policy", str(s2_ckpt),
            "--stage2-temp", "0.0",
            "--max-consecutive-failures", "2",
            "--no-record-bc",
            "--record-video",
            "--out-root", str(out_dir),
        ]
        if fl_ckpt is not None and fl_ckpt.exists():
            cmd += ["--flank-policy", str(fl_ckpt)]
        rc = run_step(step_name, cmd, check=False)
        summary["stages"][stage_key] = {
            "rc": rc,
            "opening": op_ckpt.name,
            "stage2": s2_ckpt.name,
            "flank": fl_ckpt.name if (fl_ckpt and fl_ckpt.exists()) else "rules",
            "metrics": read_fc_metrics(out_dir),
        }
        save_summary()

    # 5a: v3b + iter11 + flank-v2 (Round-1 threat-aware benchmark on proven v3b)
    if iter11_ckpt.exists():
        run_dev4_val(
            "stage5a_val_v3b_rl11_flank2",
            "Stage5a_Val_Dev4_V3b_Iter11_Flank2",
            ROOT / "runs" / "val-dev4-v3b-rl11-flank2-all9",
            op_v3b,
            iter11_ckpt,
            flank_v2 if flank_v2.exists() else None,
        )

    # 5b: v3b + iter12 + flank-v3 (Final Round-2 threat-aware benchmark on proven v3b)
    if iter12_ckpt.exists():
        run_dev4_val(
            "stage5b_val_v3b_rl12_flank3",
            "Stage5b_Val_Dev4_V3b_Iter12_Flank3",
            ROOT / "runs" / "val-dev4-v3b-rl12-flank3-all9",
            op_v3b,
            iter12_ckpt,
            flank_v3 if flank_v3.exists() else (flank_v2 if flank_v2.exists() else None),
        )

    # 5c: v4 + iter12 + flank-v3 (Full new stack!)
    if op_v4.exists() and (iter12_ckpt.exists() or iter11_ckpt.exists()):
        run_dev4_val(
            "stage5c_val_v4_rl12_flank3",
            "Stage5c_Val_Dev4_V4_Iter12_Flank3",
            ROOT / "runs" / "val-dev4-v4-rl12-flank3-all9",
            op_v4,
            iter12_ckpt if iter12_ckpt.exists() else iter11_ckpt,
            flank_v3 if flank_v3.exists() else (flank_v2 if flank_v2.exists() else None),
        )

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_summary()
    log("===================================================================")
    log(f"ALL OVERNIGHT TH19 THREAT STAGES COMPLETE! Summary -> {SUMMARY_PATH}")
    log("===================================================================")


if __name__ == "__main__":
    main()
