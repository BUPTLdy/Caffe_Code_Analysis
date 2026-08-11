#!/usr/bin/env python3
"""Report source files that contain Chinese annotations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


CHINESE_CHARACTER = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
SOURCE_SUFFIXES = {".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".proto"}


def collect_stats(root: Path) -> list[dict[str, int | str]]:
    """Return per-file line counts for source files containing Chinese text."""

    results: list[dict[str, int | str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SOURCE_SUFFIXES:
            continue

        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue

        annotated_lines = sum(bool(CHINESE_CHARACTER.search(line)) for line in lines)
        if annotated_lines:
            results.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "annotated_lines": annotated_lines,
                    "total_lines": len(lines),
                }
            )

    return sorted(
        results,
        key=lambda item: (-int(item["annotated_lines"]), str(item["path"])),
    )


def render_markdown(stats: list[dict[str, int | str]], top: int | None) -> str:
    selected = stats[:top] if top else stats
    lines = [
        "| File | Chinese annotation lines | Total lines |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(
        f"| `{item['path']}` | {item['annotated_lines']} | {item['total_lines']} |"
        for item in selected
    )
    lines.append("")
    lines.append(
        f"Found {sum(int(item['annotated_lines']) for item in stats)} annotated lines "
        f"across {len(stats)} source files."
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count source lines containing Chinese characters."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "caffe",
        help="Source directory to scan (default: repository caffe directory).",
    )
    parser.add_argument("--top", type=int, help="Only display the top N files.")
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format.",
    )
    parser.add_argument(
        "--fail-if-empty",
        action="store_true",
        help="Exit with status 1 when no annotated source lines are found.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"Source directory does not exist: {root}")

    stats = collect_stats(root)
    if args.format == "json":
        selected = stats[: args.top] if args.top else stats
        print(json.dumps(selected, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(stats, args.top))

    return 1 if args.fail_if_empty and not stats else 0


if __name__ == "__main__":
    raise SystemExit(main())
