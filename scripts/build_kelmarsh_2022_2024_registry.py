"""Build the frozen 2022-2024 CASE/MILESTONE registry from raw status files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.event_registry import (  # noqa: E402
    build_event_registry,
    load_event_selection_profile,
    write_event_registry,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-folder", action="append", type=Path, required=True)
    parser.add_argument(
        "--profile",
        type=Path,
        default=ROOT / "configs" / "kelmarsh_2022_2024_event_selection_v1.yaml",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = tuple(
        sorted(
            path for folder in args.status_folder for path in folder.glob("Status_Kelmarsh_*.csv")
        )
    )
    registry = build_event_registry(load_event_selection_profile(args.profile), paths)
    write_event_registry(registry, args.output)
    print(
        f"registry={registry.registry_version} hash={registry.registry_hash} "
        f"raw={registry.raw_status_record_count} cases={len(registry.cases)} "
        f"milestones={len(registry.milestones)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
