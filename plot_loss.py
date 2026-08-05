"""从训练日志（每epoch一行的汇总格式）解析loss并画图。

用法：
    python plot_loss.py training_log3.txt
    python plot_loss.py training_log3.txt training_log2.txt  # 多个日志按epoch顺序拼在一起画
"""

from __future__ import annotations

import argparse
import re
import sys

import matplotlib.pyplot as plt

_LINE_RE = re.compile(
    r"\[epoch (\d+)/(\d+)\]\s+"
    r"loss=([\d.eE+-]+)\s+full=([\d.eE+-]+)\s+mouth=([\d.eE+-]+)\s+"
    r"temp=([\d.eE+-]+)\s+temp_m=([\d.eE+-]+)\s+percep=([\d.eE+-]+)"
)


def _read_text(path: str) -> str:
    for encoding in ("utf-16", "utf-8", "utf-8-sig"):
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except (UnicodeError, UnicodeDecodeError):
            continue
    raise ValueError(f"无法识别 {path} 的编码")


def parse_log(path: str) -> list[dict]:
    rows = []
    for line in _read_text(path).splitlines():
        m = _LINE_RE.search(line)
        if not m:
            continue
        epoch, total_epochs, loss, full, mouth, temp, temp_m, percep = m.groups()
        rows.append(
            {
                "epoch": int(epoch),
                "loss": float(loss),
                "full": float(full),
                "mouth": float(mouth),
                "temp": float(temp),
                "temp_m": float(temp_m),
                "percep": float(percep),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Plot per-epoch loss from training logs")
    parser.add_argument("logs", nargs="+", help="one or more training_log*.txt files, in chronological order")
    parser.add_argument("--out", default="loss_curve.png")
    args = parser.parse_args()

    rows = []
    for path in args.logs:
        rows.extend(parse_log(path))

    if not rows:
        print("没有解析到任何一行 [epoch ...] 记录，检查一下日志文件是不是用新代码跑的。", file=sys.stderr)
        sys.exit(1)

    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax = axes[0]
    for key in ("loss", "full", "mouth"):
        ax.plot(epochs, [r[key] for r in rows], label=key)
    ax.set_ylabel("loss")
    ax.set_title("total / full / mouth")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    for key in ("temp", "temp_m"):
        ax.plot(epochs, [r[key] for r in rows], label=key)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("temp / temp_m (抖动相关，重点看这两条)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"解析到 {len(rows)} 个epoch，图存到了 {args.out}")


if __name__ == "__main__":
    main()
