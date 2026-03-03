#!/usr/bin/env python3
"""Создает случайное подмножество парных валидационных изображений.

Ожидаемая структура исходной папки:
    <val_dir>/
      input/
      target/

Структура выходной папки:
    <parent_of_val_dir>/val_<num_samples>/
      input/
      target/
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def _build_stem_map(directory: Path) -> dict[str, Path]:
    files = [p for p in directory.iterdir() if p.is_file()]
    mapping: dict[str, Path] = {}
    duplicates: set[str] = set()

    for path in files:
        stem = path.stem
        if stem in mapping:
            duplicates.add(stem)
        mapping[stem] = path

    if duplicates:
        duplicate_list = ", ".join(sorted(duplicates)[:10])
        raise ValueError(
            f"Duplicate filenames by stem in '{directory}': {duplicate_list}"
        )
    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Randomly copy N paired files from val/input and val/target "
            "to a new sibling folder named val_<N>."
        )
    )
    parser.add_argument(
        "--val-dir",
        required=True,
        type=Path,
        help="Path to validation directory containing 'input' and 'target'.",
    )
    parser.add_argument(
        "--num-samples",
        required=True,
        type=int,
        help="How many pairs to sample.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    val_dir = args.val_dir.resolve()
    input_dir = val_dir / "input"
    target_dir = val_dir / "target"

    if not val_dir.exists() or not val_dir.is_dir():
        raise FileNotFoundError(f"Validation directory does not exist: {val_dir}")
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Missing input directory: {input_dir}")
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Missing target directory: {target_dir}")

    if args.num_samples <= 0:
        raise ValueError("--num-samples must be > 0.")

    input_map = _build_stem_map(input_dir)
    target_map = _build_stem_map(target_dir)

    common_stems = sorted(set(input_map.keys()) & set(target_map.keys()))
    if not common_stems:
        raise RuntimeError("No paired files found between input and target.")

    if args.num_samples > len(common_stems):
        raise ValueError(
            f"Requested {args.num_samples} pairs, but only {len(common_stems)} pairs "
            "are available."
        )

    rng = random.Random(args.seed)
    selected_stems = rng.sample(common_stems, args.num_samples)

    output_dir = val_dir.parent / f"val_{args.num_samples}"
    if output_dir.exists():
        raise FileExistsError(
            f"Destination already exists: {output_dir}. Remove it or choose another N."
        )

    out_input_dir = output_dir / "input"
    out_target_dir = output_dir / "target"
    out_input_dir.mkdir(parents=True, exist_ok=False)
    out_target_dir.mkdir(parents=True, exist_ok=False)

    for stem in selected_stems:
        shutil.copy2(input_map[stem], out_input_dir / input_map[stem].name)
        shutil.copy2(target_map[stem], out_target_dir / target_map[stem].name)

    print(f"Source val dir      : {val_dir}")
    print(f"Available pairs     : {len(common_stems)}")
    print(f"Selected pairs      : {len(selected_stems)}")
    print(f"Output dir          : {output_dir}")
    print(f"Seed                : {args.seed}")


if __name__ == "__main__":
    main()
