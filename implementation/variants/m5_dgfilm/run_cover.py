"""Single-card Cover Blocks launcher. Reuse M5 training, scoring and batch boundaries."""
import argparse
from collections import Counter
from datetime import datetime
import ctypes
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
from threading import Thread
from types import SimpleNamespace

from .report import MODEL, report

CODE = Path(__file__).resolve().parents[2] / "rmbench"
sys.path.insert(0, str(CODE))
from run_ablation import (card_is_available, complete, evaluation_done, jobs, launch,
                          record_status, train_marker)
from run_m4 import cards, compute_processes, pci_address, record, run_job, stop_own_job

RANGES = ((0, 12), (12, 24), (24, 36), (36, 50))
CHECK_SECONDS = 3600


# Leave space for the other tenants even when all four workers start together.
SHARED_RESERVE_MIB = 48 * 1024
WORKER_MIB = 12 * 1024


def shared_load_ok(card, running):
    """Check other processes only at admission, excluding our own process groups."""
    groups = {job.pid for _, job in running.values()}
    try:
        samples = subprocess.check_output(
            ["nvidia-smi", "pmon", "-i", str(card.index), "-c", "3", "-s", "u"],
            text=True, timeout=15,
        )
    except (subprocess.SubprocessError, OSError) as error:
        record("shared_load_unavailable", reason=str(error))
        return False
    sm = 0
    for row in samples.splitlines():
        fields = row.split()
        if len(fields) < 4 or not fields[1].isdigit() or not fields[3].isdigit():
            continue
        try:
            if os.getpgid(int(fields[1])) not in groups:
                sm += int(fields[3])
        except ProcessLookupError:
            continue
    record("shared_admission", gpu=card.index, free_mib=card.free_mib,
           other_sm_percent=round(sm / 3, 1))
    return sm / 3 < 30


def select_card(running, shared_gpu):
    busy = {} if shared_gpu else compute_processes()
    for card in cards():
        if running and card.uuid != next(iter(running))[0]:
            continue
        render = Path("/dev/dri/by-path") / f"pci-0000:{pci_address(card.pci)}-render"
        if shared_gpu:
            if (card.uuid == shared_gpu and render.exists()
                    and card.free_mib >= SHARED_RESERVE_MIB + WORKER_MIB
                    and shared_load_ok(card, running)):
                return card
            continue
        if (render.exists() and card.free_mib >= 24000
                and card_is_available(card, running, busy.get(card.uuid, ()))):
            return card
    return None


def note(root, text):
    with (root / "progress.md").open("a") as f:
        print(datetime.now().astimezone().isoformat(), text, file=f)


def wait_for_exit(child, done):
    done.put((child.pid, child.wait()))


def wake_on_checkpoint(directory, done):
    """Wake on atomic rename of a completed epoch file, without polling training."""
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        return  # Hourly dispatch still handles all checkpoints.
    try:
        if libc.inotify_add_watch(fd, os.fsencode(directory), 0x80) < 0:  # IN_MOVED_TO
            return
        while True:
            data = os.read(fd, 4096)
            if b"epoch_" in data:
                done.put((None, None))
    finally:
        os.close(fd)


def dispatch(args, spec, lock):
    root = args.root
    running, failures, done = {}, Counter(), Queue()
    if args.shared_gpu:
        directory = spec.root / "checkpoints" / spec.model
        directory.mkdir(parents=True, exist_ok=True)
        Thread(target=wake_on_checkpoint, args=(directory, done), daemon=True).start()
    try:
        while True:
            pending = list(jobs([spec], True, RANGES))
            if not pending and not running:
                return
            available = [c for c in pending if all(c != job for job, _ in running.values())
                         and failures[c[0], c[2], c[3]] < 2]
            if not running and not available:
                raise RuntimeError(f"Job retries exhausted: {failures}")
            if available and len(running) < 4:
                card = select_card(running, args.shared_gpu)
                if card is not None:
                    free = card.free_mib
                    if args.shared_gpu:
                        free -= SHARED_RESERVE_MIB
                    for candidate in available:
                        if len(running) >= 4 or free < (WORKER_MIB if args.shared_gpu else 24000):
                            break
                        kind, _, epoch, span = candidate
                        if kind == "train":
                            child = run_job(
                                "train.py", ["--root", spec.root, "--model", MODEL, "--data", spec.data,
                                             "--goal-targets", spec.targets],
                                spec.root / f"logs/{MODEL}_train.log", card, lock,
                            )
                        else:
                            child = launch(candidate, card, lock, args.rmbench)
                        running[card.uuid, child.pid] = candidate, child
                        Thread(target=wait_for_exit, args=(child, done), daemon=True).start()
                        note(root, f"卡 {card.index} 启动 {kind} 进程 {child.pid}，节点 {epoch}，分片 {span}。")
                        free -= WORKER_MIB
            if running:
                record_status(root / "queue.json", "running", gpu=next(iter(running))[0],
                              pids=[child.pid for _, child in running.values()])
            elif args.shared_gpu:
                record_status(root / "queue.json", "waiting_for_shared_capacity",
                              gpu=args.shared_gpu, next_check_seconds=CHECK_SECONDS)
                record("waiting_for_shared_capacity", next_check_seconds=CHECK_SECONDS)
            else:
                record_status(root / "queue.json", "waiting_for_idle_gpu", next_check_seconds=CHECK_SECONDS)
                record("waiting_for_idle_gpu", next_check_seconds=CHECK_SECONDS)
            try:
                pid, code = done.get(timeout=CHECK_SECONDS)
            except Empty:
                continue
            if pid is None:
                continue
            slot = next(key for key in running if key[1] == pid)
            (kind, _, epoch, span), _ = running.pop(slot)
            finished = (complete(train_marker(spec), epoch=250) if kind == "train"
                        else evaluation_done(spec, epoch, span))
            record("job_exit", kind=kind, epoch=epoch, span=span, pid=pid, code=code, complete=finished)
            if code == 75:
                raise KeyboardInterrupt
            if code or not finished:
                failures[kind, epoch, span] += 1
                note(root, f"{kind} 节点 {epoch} 分片 {span} 退出码 {code}，已完成标记 {finished}。")
            elif kind == "train":
                note(root, "已完成 250 轮训练并保存全部五个评测权重。")
    finally:
        for (kind, _, _, _), child in running.values():
            stop_own_job(child, group=(kind == "eval"))


def interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "rmbench", "baseline", "data"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--shared-gpu", help="Pin this queue to a single shared GPU UUID")
    args = parser.parse_args()
    root, baseline = args.root, args.baseline
    run = root / "seed0"
    spec = SimpleNamespace(root=run, model=MODEL, data=args.data, targets=baseline / "annotations")
    if (root / "logs/contract_checks.log").read_text().splitlines()[-1] != "PASS 6/6":
        raise RuntimeError("Run the full pre-training checks before scheduling")
    for rel in ("configs/protocol.json", "evaluation/reset_seeds.json"):
        if json.loads((run / rel).read_text()) != json.loads((baseline / rel).read_text()):
            raise ValueError(f"Expected the historical M5 {rel}")
    os.environ["RMBENCH_ISOLATE_RENDER_GPU"] = "1"
    signal.signal(signal.SIGTERM, interrupt)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "queue.json"
        path.write_text(json.dumps({"jobs": [vars(spec)], "eval_ranges": RANGES,
                                    "max_gpu": 1, "max_workers": 4,
                                    "shared_gpu": args.shared_gpu}, default=str, indent=2) + "\n")
        try:
            dispatch(args, spec, lock)
            report(root, baseline)
            record_status(path, "completed")
            note(root, "已完成五节点评测和配对统计，见 REPORT.md 和 RESULTS.json。")
            plan = root / "task_plan.md"
            plan.write_text(plan.read_text().replace("4. in_progress", "4. complete")
                            .replace("5. pending", "5. in_progress"))
        except KeyboardInterrupt:
            record_status(path, "paused")
            return 75
        except Exception as error:
            record_status(path, "failed", error=str(error))
            note(root, f"调度或汇总失败，{error}")
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
