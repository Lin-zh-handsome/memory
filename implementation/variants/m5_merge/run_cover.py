"""Run M5-Merge Cover Blocks using the existing single-GPU ablation dispatcher."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time


CODE = Path(__file__).resolve().parents[2] / "rmbench"
sys.path.insert(0, str(CODE))
from run_m4 import cards, compute_processes, pci_address, record


MODEL = "M5-Merge"
IDLE_CHECK_SECONDS = 3600


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def status(root, state, **details):
    save_json(root / "logs/launcher_status.json", {
        "time": datetime.now().astimezone().isoformat(),
        "status": state,
        **details,
    })


def select_card(root):
    while True:
        processes = compute_processes()
        for card in cards():
            render = Path("/dev/dri/by-path") / f"pci-0000:{pci_address(card.pci)}-render"
            if render.is_file() or render.is_symlink():
                if not processes.get(card.uuid) and card.allocated_mib <= 128:
                    return card
        status(root, "waiting_for_idle_gpu", gpu_count=0, next_check_seconds=IDLE_CHECK_SECONDS)
        record("waiting_for_idle_gpu", next_check_seconds=IDLE_CHECK_SECONDS)
        time.sleep(IDLE_CHECK_SECONDS)


def collect_results(root):
    run = root / "seed0"
    protocol = json.loads((run / "configs/protocol.json").read_text())
    seeds = json.loads((run / "evaluation/reset_seeds.json").read_text())["seeds"]
    training = json.loads((run / f"logs/{MODEL}_complete.json").read_text())
    if training["epoch"] != protocol["epochs"]:
        raise ValueError("Training record does not match the planned epoch count")
    nodes = []
    for epoch in protocol["eval_epochs"]:
        path = run / f"evaluation/{MODEL}/epoch_{epoch:03d}"
        summary = json.loads((path / "summary.json").read_text())
        rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines() if line]
        successes = sum(row["success"] for row in rows)
        if (summary["model"] != MODEL or summary["epoch"] != epoch or not summary["complete"]
                or summary["episodes"] != protocol["eval_episodes"]
                or summary["successes"] != successes or [row["seed"] for row in rows] != seeds):
            raise ValueError(f"Invalid or incomplete five-node evaluation record: {path}")
        memory = [row["memory"] for row in rows]
        nodes.append({
            "epoch": epoch,
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
            "median_write_rate": statistics.median(m["write_count"] / m["observations"] for m in memory),
            "median_merge_count": statistics.median(m["merge_count"] for m in memory),
            "initial_retained_episodes": sum(m["initial_retained"] for m in memory),
            "summary": str((path / "summary.json").relative_to(root)),
            "episodes_file": str((path / "episodes.jsonl").relative_to(root)),
        })
    best = max(nodes, key=lambda n: (n["successes"], -n["epoch"]))
    save_json(root / "RESULTS.json", {
        "model": MODEL, "task": protocol["task"], "seed": protocol["seed"],
        "training": training, "complete": True, "nodes": nodes, "best": best,
    })
    table = [
        "| 轮次 | 成功回合 | 成功率 | 写入率中位数 | 合并次数中位数 | 首帧保留回合 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    table.extend(
        f"| {n['epoch']} | {n['successes']}/{n['episodes']} | {n['success_rate']:.0%} | "
        f"{n['median_write_rate']:.2%} | {n['median_merge_count']:g} | {n['initial_retained_episodes']} |"
        for n in nodes
    )
    report = [
        "# M5-Merge 方块覆盖", "",
        f"训练种子 0 的最佳节点为第 {best['epoch']} 轮，成功 {best['successes']}/{best['episodes']} "
        f"回合（{best['success_rate']:.0%}）。同分时取较早节点。", "",
        f"使用 50 条官方示范训练 {training['epoch']} 轮，共 {training['updates']} 次参数更新。"
        "五个指数移动平均权重节点使用同一批 50 个固定有效初态。", "",
        *table, "",
        "历史方块覆盖 M5 同时使用固定相似度阈值和旧图像范围处理。本轮采用固定间隔写入、"
        "加权合并及恒等图像范围处理。跨版本结果包含这些改动。", "",
        "[逐节点及回合明细](RESULTS.json) · [实验协议](seed0/configs/protocol.json)",
    ]
    (root / "REPORT.md").write_text("\n".join(report) + "\n")


def interrupted(*_):
    raise KeyboardInterrupt


def run(root, rmbench):
    if (root / "RESULTS.json").exists():
        return 0
    card = select_card(root)
    record("gpu_selected", index=card.index, uuid=card.uuid, pci=card.pci)
    argv = [
        sys.executable, "-u", str(CODE / "run_ablation.py"),
        "--queue", str(root / "queue.json"), "--rmbench", str(rmbench),
        "--gpu", card.uuid, "--train-slots", "1", "--eval-slots", "3",
        "--split-evaluations", "--fill-idle-slots",
    ]
    process = None
    try:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
        status(root, "dispatched", gpu_index=card.index, gpu_uuid=card.uuid, dispatcher_pid=process.pid)
        code = process.wait()
        if code:
            status(root, "dispatcher_failed", gpu_index=card.index, dispatcher_exit_code=code)
            return 1
        collect_results(root)
        status(root, "completed", gpu_index=card.index)
        record("results_ready", path=str(root / "RESULTS.json"))
        return 0
    except KeyboardInterrupt:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--rmbench", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    signal.signal(signal.SIGTERM, interrupted)
    with (root / "logs/launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return run(root, args.rmbench.resolve())
        except KeyboardInterrupt:
            status(root, "paused")
            return 75
        except Exception as error:
            status(root, "failed", error=str(error))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
