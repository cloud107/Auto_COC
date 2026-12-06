"""Fully Detached Overnight Paid Pro-Bases Pipeline (Runs Directly on Windows, Zero SSH Dependency).

Strict Train/Val Isolation:
  - Training Accounts (Device 3 `127.0.0.1:16448`, `--record-bc`):
      * A (`cloud`, 9 bases)
      * B (`cloud10710`, 9 bases)
      * CLOUD1 (`cloud1`, 9 global TH19 paid pro bases)
      * 17 verified Device 3 human 3-star master replays (`human-3star-replays` + `human-3star-replays-accA`)
  - Strictly Held-Out Validation Sets (ALWAYS `--no-record-bc --record-video`, zero exploration):
      * CLOUD2 (`cloud2` on Device 3, 7 global TH19 paid pro bases, attacked by Device 4)
      * CLOUD (Device 4 `127.0.0.1:16480` self-FC, 9 unseen original bases)

Stages (~4.5 hours total):
  1. Stage 1: Zero-Shot Pro-Base Baseline on CLOUD2 (7 paid pro bases) with `v3b + iter14c + flank-v3b`
  2. Stage 2: Collect 18 paid pro-base episodes on CLOUD1 (`grp-cloud1-pro-r1-c18`, UCB opening + OG explore)
  3. Stage 3: Collect 18 more paid pro-base episodes on CLOUD1 (`grp-cloud1-pro-r2-c18`, UCB + OG explore)
  4. Stage 4: Collect 18 fresh `iter14c` episodes on A/B (`grp-ab-iter14c-r1-ab18`, UCB + OG explore)
  5. Stage 5: Train Next-Gen Pro-Meta Models on RTX 4060:
       - 5a: `flank-hero-micro-v4.pt` (clock-free decoupled FlankHeroMicroNet on all 126 3-axis training eps)
       - 5b: `stage2-rl-iter15.pt` (17 human 3-star `--expert-slot-anchor` + 126 3-axis eps incl. 36 paid pro bases)
       - 5c: `opening-planner-v5.pt` (warm-start from v2, frozen backbone, trained on all 27 training bases)
  6. Stage 6: Complete 16-Base Dual Validation Suite (7 CLOUD2 paid pro + 9 Dev4 original, `--no-record-bc`):
       - 6a: `val-cloud2-v3b-rl15-flank4-all7`
       - 6b: `val-cloud2-v5-rl15-flank4-all7`
       - 6c: `val-dev4-v3b-rl15-flank4-all9`
       - 6d: `val-dev4-v5-rl15-flank4-all9`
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
LOG_PATH = ROOT / "runs" / "overnight_pro_bases.log"
SUMMARY_PATH = ROOT / "runs" / "overnight_pro_bases_summary.json"


def prevent_sleep() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        except Exception:
            pass


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_step(name: str, cmd: list[str], *, check: bool = False) -> int:
    log(f"===== START {name} =====")
    log("CMD: " + " ".join(cmd))
    t0 = time.monotonic()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            lf.write(raw_line)
            lf.flush()
            try:
                sys.stdout.write(raw_line)
                sys.stdout.flush()
            except Exception:
                pass
        rc = proc.wait()
    dt = time.monotonic() - t0
    log(f"===== END {name} (rc={rc}, dur={dt:.1f}s) =====")
    if check and rc != 0:
        raise RuntimeError(f"Step {name} failed with rc={rc}")
    return rc


def ensure_adb_and_home() -> None:
    for ser in ("127.0.0.1:16448", "127.0.0.1:16480"):
        subprocess.run([ADB, "connect", ser], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Tap potential "重新载入游戏" idle modal safely if stuck on disconnect overlay
        # (non-destructive on Home Village because (650, 830) is empty/building select)
    time.sleep(1.5)


def clean_incomplete_dirs(root_dir: Path) -> int:
    removed = 0
    if not root_dir.exists():
        return 0
    for ep_dir in sorted(root_dir.glob("*layout-*")):
        if not ep_dir.is_dir():
            continue
        rj = ep_dir / "run.json"
        if not rj.exists():
            shutil.rmtree(ep_dir, ignore_errors=True)
            removed += 1
            continue
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
            if d.get("final_destruction") is None or d.get("final_stars") is None:
                shutil.rmtree(ep_dir, ignore_errors=True)
                removed += 1
        except Exception:
            shutil.rmtree(ep_dir, ignore_errors=True)
            removed += 1
    if removed:
        log(f"[CLEAN] Removed {removed} incomplete episode dirs from {root_dir.name}")
    return removed


def count_valid_eps(root_dir: Path, filename: str) -> int:
    if not root_dir.exists():
        return 0
    cnt = 0
    for f in root_dir.rglob(filename):
        rj = f.parent / "run.json"
        if not rj.exists():
            continue
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
            if d.get("final_destruction") is not None and d.get("final_stars") is not None:
                cnt += 1
        except Exception:
            continue
    return cnt


def read_fc_metrics(root_dir: Path) -> dict:
    if not root_dir.exists():
        return {}
    dests, stars, audits = [], [], []
    for rj in sorted(root_dir.glob("*layout-*/run.json")):
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
            if d.get("final_destruction") is None or d.get("final_stars") is None:
                continue
            dests.append(int(d["final_destruction"]))
            stars.append(int(d["final_stars"]))
            aud = d.get("result_audit") or {}
            audits.append(bool(aud.get("all_core_deployed", False)))
        except Exception:
            continue
    if not dests:
        return {"n": 0}
    return {
        "n": len(dests),
        "avg_dest": round(sum(dests) / len(dests), 1),
        "avg_stars": round(sum(stars) / len(stars), 2),
        "three_stars": sum(1 for s in stars if s == 3),
        "ge2_stars": sum(1 for s in stars if s >= 2),
        "min_dest": min(dests),
        "audit_pass": sum(1 for a in audits if a),
    }


def existing_dirs(paths: list[Path]) -> list[str]:
    return [str(p) for p in paths if p.exists()]


def main() -> None:
    prevent_sleep()
    os.chdir(str(ROOT))
    log("============================================================")
    log("STARTING DETACHED OVERNIGHT PAID PRO-BASES PIPELINE")
    log("============================================================")

    summary: dict = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}}

    def save_summary() -> None:
        summary["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Existing checkpoints
    op_v2 = ROOT / "models" / "opening-planner-v2.pt"
    op_v3b = ROOT / "models" / "opening-planner-v3b.pt"
    iter9_ckpt = ROOT / "models" / "stage2-rl-iter9.pt"
    iter14c_ckpt = ROOT / "models" / "stage2-rl-iter14c.pt"
    flank_v3b = ROOT / "models" / "flank-hero-micro-v3b.pt"

    # New checkpoints to train in Stage 5
    flank_v4 = ROOT / "models" / "flank-hero-micro-v4.pt"
    iter15_ckpt = ROOT / "models" / "stage2-rl-iter15.pt"
    op_v5 = ROOT / "models" / "opening-planner-v5.pt"

    # Existing training dirs (strictly Device 3 A/B only — ZERO Device 4 / CLOUD2!)
    pure72_history = [
        ROOT / "runs" / "grp-opening-v2",
        ROOT / "runs" / "grp-joint-ucb-v3",
        ROOT / "runs" / "grp-v3b-rl9-flank",
    ]
    th19_r1 = ROOT / "runs" / "grp-th19-threat-r1-ab36"
    th19_r2 = ROOT / "runs" / "grp-th19-threat-r2-ab36"
    human_b = ROOT / "runs" / "human-3star-replays"
    human_a = ROOT / "runs" / "human-3star-replays-accA"

    # New run dirs
    val_c2_base = ROOT / "runs" / "val-cloud2-v3b-rl14c-flank3b-all7"
    c1_r1_dir = ROOT / "runs" / "grp-cloud1-pro-r1-c18"
    c1_r2_dir = ROOT / "runs" / "grp-cloud1-pro-r2-c18"
    ab_14c_dir = ROOT / "runs" / "grp-ab-iter14c-r1-ab18"

    # ------------------------------------------------------------------
    # Stage 1: Zero-Shot Pro-Base Baseline on CLOUD2 (7 Paid Pro Bases, --no-record-bc!)
    # ------------------------------------------------------------------
    ensure_adb_and_home()
    if val_c2_base.exists():
        shutil.rmtree(val_c2_base, ignore_errors=True)
    rc1 = run_step(
        "Stage1_Val_Cloud2_ZeroShot_V3b_Iter14c_Flank3b",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--defender-accounts", "CLOUD2",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--layouts", "1,2,3,4,5,6,7",
            "--rounds", "1",
            "--opening-planner", str(op_v3b),
            "--opening-temp", "0.0",
            "--stage2-policy", str(iter14c_ckpt),
            "--stage2-temp", "0.0",
            "--flank-policy", str(flank_v3b),
            "--max-consecutive-failures", "2",
            "--no-record-bc",
            "--record-video",
            "--out-root", str(val_c2_base),
        ],
        check=False,
    )
    summary["stages"]["stage1_val_cloud2_baseline"] = {
        "rc": rc1,
        "models": [op_v3b.name, iter14c_ckpt.name, flank_v3b.name],
        "metrics": read_fc_metrics(val_c2_base),
    }
    save_summary()

    # ------------------------------------------------------------------
    # Stage 2: Collect 18 Paid Pro-Base Training Episodes on CLOUD1 (Round 1)
    # ------------------------------------------------------------------
    ensure_adb_and_home()
    rc2 = run_step(
        "Stage2_Collect_Cloud1_Pro_R1_18",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--defender-accounts", "CLOUD1",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "2",
            "--opening-planner", str(op_v3b),
            "--opening-temp", "0.0",
            "--opening-explore", "ucb",
            "--stage2-policy", str(iter14c_ckpt),
            "--stage2-temp", "0.0",
            "--og-explore",
            "--flank-policy", str(flank_v3b),
            "--record-bc",
            "--max-consecutive-failures", "3",
            "--out-root", str(c1_r1_dir),
        ],
        check=False,
    )
    clean_incomplete_dirs(c1_r1_dir)
    c1_r1_bc = count_valid_eps(c1_r1_dir, "bc-trajectory.npz")
    summary["stages"]["stage2_collect_cloud1_r1"] = {
        "rc": rc2,
        "n_bc": c1_r1_bc,
        "n_flank": count_valid_eps(c1_r1_dir, "flank_micro.npz"),
        "metrics": read_fc_metrics(c1_r1_dir),
    }
    save_summary()

    # ------------------------------------------------------------------
    # Stage 3: Collect 18 More Paid Pro-Base Training Episodes on CLOUD1 (Round 2)
    # ------------------------------------------------------------------
    ensure_adb_and_home()
    rc3 = run_step(
        "Stage3_Collect_Cloud1_Pro_R2_18",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--defender-accounts", "CLOUD1",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "2",
            "--opening-planner", str(op_v3b),
            "--opening-temp", "0.0",
            "--opening-explore", "ucb",
            "--opening-history-dirs", *existing_dirs([c1_r1_dir]),
            "--stage2-policy", str(iter14c_ckpt),
            "--stage2-temp", "0.0",
            "--og-explore",
            "--flank-policy", str(flank_v3b),
            "--record-bc",
            "--max-consecutive-failures", "3",
            "--out-root", str(c1_r2_dir),
        ],
        check=False,
    )
    clean_incomplete_dirs(c1_r2_dir)
    c1_r2_bc = count_valid_eps(c1_r2_dir, "bc-trajectory.npz")
    summary["stages"]["stage3_collect_cloud1_r2"] = {
        "rc": rc3,
        "n_bc": c1_r2_bc,
        "n_flank": count_valid_eps(c1_r2_dir, "flank_micro.npz"),
        "metrics": read_fc_metrics(c1_r2_dir),
    }
    save_summary()

    # ------------------------------------------------------------------
    # Stage 4: Collect 18 Fresh iter14c Episodes on A/B (1 round each, UCB + OG explore)
    # ------------------------------------------------------------------
    ensure_adb_and_home()
    rc4 = run_step(
        "Stage4_Collect_AB_Iter14c_R1_18",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--defender-accounts", "A,B",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "1",
            "--opening-planner", str(op_v3b),
            "--opening-temp", "0.0",
            "--opening-explore", "ucb",
            "--opening-history-dirs", *existing_dirs([*pure72_history, th19_r1, th19_r2]),
            "--stage2-policy", str(iter14c_ckpt),
            "--stage2-temp", "0.0",
            "--og-explore",
            "--flank-policy", str(flank_v3b),
            "--record-bc",
            "--max-consecutive-failures", "3",
            "--out-root", str(ab_14c_dir),
        ],
        check=False,
    )
    clean_incomplete_dirs(ab_14c_dir)
    ab_14c_bc = count_valid_eps(ab_14c_dir, "bc-trajectory.npz")
    summary["stages"]["stage4_collect_ab_iter14c"] = {
        "rc": rc4,
        "n_bc": ab_14c_bc,
        "n_flank": count_valid_eps(ab_14c_dir, "flank_micro.npz"),
        "metrics": read_fc_metrics(ab_14c_dir),
    }
    save_summary()

    # ------------------------------------------------------------------
    # Stage 5: Train Next-Gen Pro-Meta Models (Flank v4 + Stage2 iter15 + Opening v5)
    # ------------------------------------------------------------------
    all_3axis_dirs = [d for d in (th19_r1, th19_r2, c1_r1_dir, c1_r2_dir, ab_14c_dir) if count_valid_eps(d, "bc-trajectory.npz") > 0]
    all_flank_dirs = [d for d in (th19_r1, th19_r2, c1_r1_dir, c1_r2_dir, ab_14c_dir) if count_valid_eps(d, "flank_micro.npz") > 0]
    new_pro_bc = c1_r1_bc + c1_r2_bc + ab_14c_bc

    # 5a: FlankHeroMicroNet v4 (clock-free decoupled architecture on all 3-axis + pro-base data)
    if all_flank_dirs and new_pro_bc >= 6:
        rc5a = run_step(
            "Stage5a_Train_FlankMicro_V4",
            [
                PY, "-u", "-m", "flank_micro.train",
                "--data-dirs", *[str(d) for d in all_flank_dirs],
                "--out", str(flank_v4),
                "--bc-epochs", "24",
                "--rl-epochs", "18",
                "--batch-size", "64",
                "--ul-coef", "0.35",
                "--kl-coef", "0.15",
            ],
            check=False,
        )
        summary["stages"]["stage5a_train_flank_v4"] = {
            "rc": rc5a,
            "exists": flank_v4.exists(),
            "metrics": json.loads(flank_v4.with_suffix(".metrics.json").read_text(encoding="utf-8")) if flank_v4.with_suffix(".metrics.json").exists() else {},
        }
    else:
        summary["stages"]["stage5a_train_flank_v4"] = {"skipped": True, "new_pro_bc": new_pro_bc}
    save_summary()

    # 5b: Stage 2 RL iter15 (17 verified Device 3 human 3* `--expert-slot-anchor` + all 3-axis + paid pro-base pool!)
    if all_3axis_dirs and new_pro_bc >= 6:
        rc5b = run_step(
            "Stage5b_Train_Stage2_RL_Iter15",
            [
                PY, "-u", "-m", "stage2.train_rl",
                "--init-ckpt", str(iter9_ckpt),
                "--rl-dirs", *[str(d) for d in all_3axis_dirs],
                "--expert-dirs", *existing_dirs([human_b, human_a]),
                "--expert-slot-anchor",
                "--expert-val-count", "2",
                "--expert-mix-ratio", "0.55",
                "--expert-act-weight", "3.5",
                "--expert-noop-weight", "1.5",
                "--action-fraction", "0.40",
                "--grid-ul-coef", "0.06",
                "--unlikelihood-coef", "0.06",
                "--kl-coef", "0.0",
                "--lr", "6e-5",
                "--epochs", "8",
                "--min-save-epoch", "6",
                "--epoch-samples", "12000",
                "--batch-size", "32",
                "--out", str(iter15_ckpt),
            ],
            check=False,
        )
        summary["stages"]["stage5b_train_iter15"] = {
            "rc": rc5b,
            "exists": iter15_ckpt.exists(),
            "metrics": json.loads(iter15_ckpt.with_suffix(".metrics.json").read_text(encoding="utf-8")) if iter15_ckpt.with_suffix(".metrics.json").exists() else {},
        }
    else:
        summary["stages"]["stage5b_train_iter15"] = {"skipped": True, "new_pro_bc": new_pro_bc}
    save_summary()

    # 5c: Opening Planner v5 (warm-start from v2, frozen backbone, trained on ALL 27 training bases incl. cloud1 pro bases!)
    if new_pro_bc >= 6 and op_v2.exists():
        rc5c = run_step(
            "Stage5c_Train_OpeningPlanner_V5",
            [
                PY, "-u", "-m", "opening_planner.train",
                "--init-ckpt", str(op_v2),
                "--freeze-backbone",
                "--reweight-qshift",
                "--epochs", "35",
                "--batch-size", "48",
                "--base-ch", "24",
                "--lr", "2e-4",
                "--data-dirs", *existing_dirs([*pure72_history, th19_r1, th19_r2, c1_r1_dir, c1_r2_dir, ab_14c_dir]),
                "--out", str(op_v5),
            ],
            check=False,
        )
        summary["stages"]["stage5c_train_opening_v5"] = {
            "rc": rc5c,
            "exists": op_v5.exists(),
            "metrics": json.loads(op_v5.with_suffix(".metrics.json").read_text(encoding="utf-8")) if op_v5.with_suffix(".metrics.json").exists() else {},
        }
    else:
        summary["stages"]["stage5c_train_opening_v5"] = {"skipped": True, "new_pro_bc": new_pro_bc}
    save_summary()

    # ------------------------------------------------------------------
    # Stage 6: Dual Strictly Held-Out Validation Suite (7 CLOUD2 Paid Pro + 9 Dev4 Original)
    # ------------------------------------------------------------------
    s2_use = iter15_ckpt if iter15_ckpt.exists() else iter14c_ckpt
    fl_use = flank_v4 if flank_v4.exists() else flank_v3b

    def run_cloud2_val(stage_key: str, step_name: str, out_dir: Path, op_ckpt: Path, s2_ckpt: Path, fl_ckpt: Path) -> None:
        ensure_adb_and_home()
        rc = run_step(
            step_name,
            [
                PY, "-u", "run_dual_fc.py",
                "--defender-serial", "127.0.0.1:16448",
                "--defender-accounts", "CLOUD2",
                "--attacker-serial", "127.0.0.1:16480",
                "--adb", ADB,
                "--chat-mode", "group",
                "--layouts", "1,2,3,4,5,6,7",
                "--rounds", "1",
                "--opening-planner", str(op_ckpt),
                "--opening-temp", "0.0",
                "--stage2-policy", str(s2_ckpt),
                "--stage2-temp", "0.0",
                "--flank-policy", str(fl_ckpt),
                "--max-consecutive-failures", "2",
                "--no-record-bc",
                "--record-video",
                "--out-root", str(out_dir),
            ],
            check=False,
        )
        summary["stages"][stage_key] = {
            "rc": rc,
            "models": [op_ckpt.name, s2_ckpt.name, fl_ckpt.name],
            "metrics": read_fc_metrics(out_dir),
        }
        save_summary()

    def run_dev4_val(stage_key: str, step_name: str, out_dir: Path, op_ckpt: Path, s2_ckpt: Path, fl_ckpt: Path) -> None:
        ensure_adb_and_home()
        rc = run_step(
            step_name,
            [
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
                "--flank-policy", str(fl_ckpt),
                "--max-consecutive-failures", "2",
                "--no-record-bc",
                "--record-video",
                "--out-root", str(out_dir),
            ],
            check=False,
        )
        summary["stages"][stage_key] = {
            "rc": rc,
            "models": [op_ckpt.name, s2_ckpt.name, fl_ckpt.name],
            "metrics": read_fc_metrics(out_dir),
        }
        save_summary()

    if iter15_ckpt.exists():
        run_cloud2_val(
            "stage6a_val_cloud2_v3b_rl15_flank4",
            "Stage6a_Val_Cloud2_V3b_Iter15_Flank4",
            ROOT / "runs" / "val-cloud2-v3b-rl15-flank4-all7",
            op_v3b, s2_use, fl_use,
        )
    if op_v5.exists():
        run_cloud2_val(
            "stage6b_val_cloud2_v5_rl15_flank4",
            "Stage6b_Val_Cloud2_V5_Iter15_Flank4",
            ROOT / "runs" / "val-cloud2-v5-rl15-flank4-all7",
            op_v5, s2_use, fl_use,
        )
    if iter15_ckpt.exists():
        run_dev4_val(
            "stage6c_val_dev4_v3b_rl15_flank4",
            "Stage6c_Val_Dev4_V3b_Iter15_Flank4",
            ROOT / "runs" / "val-dev4-v3b-rl15-flank4-all9",
            op_v3b, s2_use, fl_use,
        )
    if op_v5.exists():
        run_dev4_val(
            "stage6d_val_dev4_v5_rl15_flank4",
            "Stage6d_Val_Dev4_V5_Iter15_Flank4",
            ROOT / "runs" / "val-dev4-v5-rl15-flank4-all9",
            op_v5, s2_use, fl_use,
        )

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_summary()
    log("============================================================")
    log("OVERNIGHT PAID PRO-BASES PIPELINE COMPLETE!")
    log(json.dumps(summary["stages"], indent=2))
    log("============================================================")


if __name__ == "__main__":
    main()
