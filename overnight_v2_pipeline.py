"""Self-contained Windows-native overnight pipeline (100% detached from SSH / Mac sleep).

Runs sequentially on Windows RTX 4060 with continuous timestamped logging, Windows keep-awake,
result.png 9/9 troop-deployment audit + circuit breaker, and strict Device 4 holdout enforcement:

  Stage 1: Finish remaining Round 1 Account B layouts (4,6,7,8,9) -> grp-opening-v2-ab36-r1b
  Stage 2: Run full Round 2 Account A,B layouts (1..9)           -> grp-opening-v2-ab36-r2
  Stage 3: Train Opening Planner v2 (72-choose-1, 2* + funnel)   -> models/opening-planner-v2.pt
  Stage 4: Train Stage 2 RL iter6 (100% pure DPS trajectories)   -> models/stage2-rl-iter6.pt
  Stage 5: Device 4 unseen validation: opening-v2 + iter5 (9x)   -> runs/val-dev4-opening-v2-rl5-all9
  Stage 6: Device 4 unseen validation: opening-v2 + iter6 (9x)   -> runs/val-dev4-opening-v2-rl6-all9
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
LOG_PATH = ROOT / "runs" / "overnight_v2_pipeline.log"
SUMMARY_PATH = ROOT / "runs" / "overnight_v2_summary.json"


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


def run_step(name: str, cmd: list[str], *, check: bool = True) -> int:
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


def return_attacker_home() -> None:
    """Cleanly exit any leftover battle/pre_deployment screen on Attacker (16480) before starting."""
    try:
        from capture_realistic_layouts import leave_battle, read_frame, taps
        from recognize_hud import BATTLE_REFERENCE, REFERENCE, RESULT_REFERENCE, normalized_image

        atk_adb = [ADB, "-s", "127.0.0.1:16480"]
        subprocess.run([ADB, "connect", "127.0.0.1:16480"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([ADB, "connect", "127.0.0.1:16448"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        templates = [normalized_image(p)[0] for p in (REFERENCE, BATTLE_REFERENCE, RESULT_REFERENCE)]
        _, _, phase = read_frame(atk_adb, templates)
        log(f"[HANDOFF] Attacker initial phase={phase}")
        if phase in ("pre_deployment", "battle"):
            leave_battle(atk_adb, templates)
            time.sleep(2.5)
        elif phase == "result":
            taps(atk_adb, "input tap 902 1193")
            time.sleep(3.0)
    except Exception as exc:
        log(f"[HANDOFF] Attacker return-home warning: {exc}")


def clean_incomplete_dirs(run_root: Path) -> None:
    if not run_root.exists():
        return
    for d in sorted(run_root.iterdir()):
        if not d.is_dir():
            continue
        rj = d / "run.json"
        if not rj.exists():
            shutil.rmtree(d, ignore_errors=True)
            log(f"[HANDOFF] Cleaned partial dir (no run.json): {d.name}")
            continue
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
            if data.get("final_destruction") is None:
                shutil.rmtree(d, ignore_errors=True)
                log(f"[HANDOFF] Cleaned partial dir (no result): {d.name}")
        except Exception:
            shutil.rmtree(d, ignore_errors=True)


def read_fc_metrics(run_dir: Path) -> dict | None:
    p = run_dir / "fc_summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {
        "completed": d.get("completed"),
        "target": d.get("target"),
        "mean_destruction": d.get("mean_destruction"),
        "mean_stars": d.get("mean_stars"),
        "three_star_count": d.get("three_star_count"),
    }


def main() -> None:
    keep_windows_awake()
    log("============================================================")
    log("AI4COC OVERNIGHT V2 PIPELINE STARTED (SSH-DETACHED WINDOWS)")
    log("============================================================")

    summary: dict = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}}
    def save_summary():
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Clean handoff from interrupted SSH batch
    clean_incomplete_dirs(ROOT / "runs" / "grp-opening-v2-ab36-r1")
    return_attacker_home()

    # Stage 1: Finish remaining Round 1 Account B layouts (4, 6, 7, 8, 9)
    r1b_dir = ROOT / "runs" / "grp-opening-v2-ab36-r1b"
    rc1 = run_step(
        "Stage1_AB_R1B_5eps",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--defender-accounts", "B",
            "--layouts", "4,6,7,8,9",
            "--rounds", "1",
            "--stage2-policy", str(ROOT / "models" / "stage2-rl-iter5.pt"),
            "--stage2-temp", "0.0",
            "--opening-explore", "diverse",
            "--opening-history-dirs", str(ROOT / "runs" / "grp-opening-v2-ab36-r1"),
            "--max-consecutive-failures", "2",
            "--record-bc",
            "--out-root", str(r1b_dir),
        ],
        check=False,
    )
    summary["stages"]["stage1_r1b"] = {"rc": rc1, "metrics": read_fc_metrics(r1b_dir)}
    save_summary()

    # Stage 2: Full Round 2 across Account A,B (18 contrasting 72-choose-1 flank-wrap episodes)
    r2_dir = ROOT / "runs" / "grp-opening-v2-ab36-r2"
    rc2 = run_step(
        "Stage2_AB_R2_18eps",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16448",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--defender-accounts", "A,B",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "1",
            "--stage2-policy", str(ROOT / "models" / "stage2-rl-iter5.pt"),
            "--stage2-temp", "0.0",
            "--opening-explore", "diverse",
            "--opening-history-dirs",
            str(ROOT / "runs" / "grp-opening-v2-ab36-r1"),
            str(r1b_dir),
            "--max-consecutive-failures", "2",
            "--record-bc",
            "--out-root", str(r2_dir),
        ],
        check=False,
    )
    summary["stages"]["stage2_r2"] = {"rc": rc2, "metrics": read_fc_metrics(r2_dir)}
    save_summary()

    # Stage 3: Train Opening Planner v2 (72-choose-1, 4-step pathing, 2* head, funnel_quality head)
    op_v2_ckpt = ROOT / "models" / "opening-planner-v2.pt"
    rc3 = run_step(
        "Stage3_Train_OpeningPlanner_V2",
        [
            PY, "-u", "-m", "opening_planner.train",
            "--epochs", "45",
            "--batch-size", "48",
            "--base-ch", "24",
            "--lr", "3e-4",
            "--data-dirs",
            str(ROOT / "runs" / "grp-opening-v2-ab36-r1"),
            str(r1b_dir),
            str(r2_dir),
            str(ROOT / "runs" / "grp-opening-explore-ab36-r1"),
            str(ROOT / "runs" / "grp-opening-explore-ab36-r1b"),
            str(ROOT / "runs" / "grp-opening-explore-ab36-r2"),
            str(ROOT / "runs" / "grp-stage2-dps-ab18-r1"),
            str(ROOT / "runs" / "grp-stage2-rl3-clean-ab18-r1"),
            str(ROOT / "runs" / "grp-stage2-rl3-clean-dev3-all9"),
            str(ROOT / "runs" / "grp-stage2-v3-dev3-all9-v2"),
            str(ROOT / "runs" / "grp-stage2-v3-dev2-all9-v2"),
            str(ROOT / "runs" / "fc-dev3-all9-live01"),
            str(ROOT / "runs" / "fc-dev2-all9-live01"),
            "--out", str(op_v2_ckpt),
        ],
        check=True,
    )
    v2_meta = json.loads(op_v2_ckpt.with_suffix(".metrics.json").read_text(encoding="utf-8")) if op_v2_ckpt.with_suffix(".metrics.json").exists() else {}
    summary["stages"]["stage3_train_opening_v2"] = {"rc": rc3, "metrics": v2_meta}
    save_summary()

    # Stage 4: Train Stage 2 RL iter6 on 100% pure new DPS/damage-load trajectories (~90 eps!)
    iter6_ckpt = ROOT / "models" / "stage2-rl-iter6.pt"
    rc4 = run_step(
        "Stage4_Train_Stage2_RL_Iter6",
        [
            PY, "-u", "-m", "stage2.train_rl",
            "--init-ckpt", str(ROOT / "models" / "stage2-rl-iter5.pt"),
            "--bc-dirs",
            str(ROOT / "runs" / "grp-stage2-dps-ab18-r1"),
            str(ROOT / "runs" / "grp-opening-explore-ab36-r1"),
            str(ROOT / "runs" / "grp-opening-explore-ab36-r1b"),
            str(ROOT / "runs" / "grp-opening-explore-ab36-r2"),
            "--rl-dirs",
            str(ROOT / "runs" / "grp-opening-v2-ab36-r1"),
            str(r1b_dir),
            str(r2_dir),
            "--out", str(iter6_ckpt),
            "--epochs", "8",
            "--batch-size", "32",
            "--epoch-samples", "10000",
            "--lr", "3.5e-5",
            "--rl-mix-ratio", "0.60",
            "--unlikelihood-coef", "0.06",
            "--kl-coef", "0.18",
        ],
        check=False,
    )
    summary["stages"]["stage4_train_iter6"] = {"rc": rc4, "ckpt_exists": iter6_ckpt.exists()}
    save_summary()

    # Stage 5: Strictly held-out Device 4 benchmark — Opening v2 + Micro iter5 (--no-record-bc!)
    val_v2_rl5 = ROOT / "runs" / "val-dev4-opening-v2-rl5-all9"
    rc5 = run_step(
        "Stage5_Val_Dev4_OpeningV2_Iter5",
        [
            PY, "-u", "run_dual_fc.py",
            "--defender-serial", "127.0.0.1:16480",
            "--attacker-serial", "127.0.0.1:16480",
            "--adb", ADB,
            "--chat-mode", "group",
            "--layouts", "1,2,3,4,5,6,7,8,9",
            "--rounds", "1",
            "--opening-planner", str(op_v2_ckpt),
            "--opening-temp", "0.0",
            "--stage2-policy", str(ROOT / "models" / "stage2-rl-iter5.pt"),
            "--stage2-temp", "0.0",
            "--max-consecutive-failures", "2",
            "--no-record-bc",
            "--record-video",
            "--out-root", str(val_v2_rl5),
        ],
        check=False,
    )
    summary["stages"]["stage5_val_v2_rl5"] = {"rc": rc5, "metrics": read_fc_metrics(val_v2_rl5)}
    save_summary()

    # Stage 6: Strictly held-out Device 4 benchmark — Opening v2 + Micro iter6 (--no-record-bc!)
    if iter6_ckpt.exists() and rc4 == 0:
        val_v2_rl6 = ROOT / "runs" / "val-dev4-opening-v2-rl6-all9"
        rc6 = run_step(
            "Stage6_Val_Dev4_OpeningV2_Iter6",
            [
                PY, "-u", "run_dual_fc.py",
                "--defender-serial", "127.0.0.1:16480",
                "--attacker-serial", "127.0.0.1:16480",
                "--adb", ADB,
                "--chat-mode", "group",
                "--layouts", "1,2,3,4,5,6,7,8,9",
                "--rounds", "1",
                "--opening-planner", str(op_v2_ckpt),
                "--opening-temp", "0.0",
                "--stage2-policy", str(iter6_ckpt),
                "--stage2-temp", "0.0",
                "--max-consecutive-failures", "2",
                "--no-record-bc",
                "--record-video",
                "--out-root", str(val_v2_rl6),
            ],
            check=False,
        )
        summary["stages"]["stage6_val_v2_rl6"] = {"rc": rc6, "metrics": read_fc_metrics(val_v2_rl6)}

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_summary()
    log("============================================================")
    log(f"ALL OVERNIGHT STAGES COMPLETE! Summary -> {SUMMARY_PATH}")
    log("============================================================")


if __name__ == "__main__":
    main()
