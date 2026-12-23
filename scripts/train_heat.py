"""Shared GPU safety guard for non-training jobs (baselines, red-team): same rules as train_detector.py.
Pause at 80 C until 72 C; GPU lost or >= 90 C three times -> write results/EMERGENCY_STOP and exit(3);
pause while on battery below 40%."""
import sys, time
from pathlib import Path

import pynvml

ROOT = Path(__file__).resolve().parents[1]
STOP_FLAG = ROOT / "results" / "EMERGENCY_STOP"
HOT, RESUME, EMERG = 80, 72, 90
pynvml.nvmlInit()
_H = pynvml.nvmlDeviceGetHandleByIndex(0)
_emerg = 0
if STOP_FLAG.exists():
    print("EMERGENCY_STOP flag present - not starting"); sys.exit(3)


def _log(s):
    print(time.strftime("%H:%M:%S ") + s, flush=True)


def temp():
    try:
        return pynvml.nvmlDeviceGetTemperature(_H, 0)
    except Exception:
        return None


def heat_check(tag, log=_log):
    global _emerg
    t = temp()
    if t is None or t >= EMERG:
        _emerg += 1
        log(f"WARNING gpu temp={t} ({_emerg}/3) at {tag}")
        if _emerg >= 3:
            STOP_FLAG.write_text(f"{time.ctime()} {tag}: gpu temp={t}")
            log("EMERGENCY STOP"); sys.exit(3)
        time.sleep(20)
        return
    _emerg = 0
    if t >= HOT:
        log(f"HOT {t}C at {tag}: pausing until {RESUME}C")
        while True:
            time.sleep(20)
            t = temp()
            if t is not None and t <= RESUME:
                break
            if t is None or t >= EMERG:
                return heat_check(tag, log)
        log(f"cooled to {t}C, resuming")
    try:
        import psutil
        b = psutil.sensors_battery()
        if b is not None and not b.power_plugged and b.percent < 40:
            log(f"ON BATTERY {b.percent}% at {tag}: pausing until charger is plugged in")
            while True:
                time.sleep(30)
                b = psutil.sensors_battery()
                if b is None or b.power_plugged:
                    break
            log("charger back, resuming")
    except Exception:
        pass
