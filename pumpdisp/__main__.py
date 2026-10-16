"""CLI + GUI entry point.

Examples
--------
python -m pumpdisp
python -m pumpdisp --demo-export artifacts/demo_test.xlsx
python -m pumpdisp path/to/daq.pkl --stand pumpdisp/stands/example_closed_loop.yaml --export out.xlsx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .demo_data import make_demo_session
from .ingest import load_stand
from .pipeline import analyze, analyze_file, export_analyzed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Centrifugal pump test-curve disposition")
    parser.add_argument("input", nargs="?", help="DAQ session file (.tdms/.pkl/.json/.npz/.yaml)")
    parser.add_argument("--stand", help="Stand YAML mapping / geometry")
    parser.add_argument("--export", help="Write Excel workbook and exit")
    parser.add_argument("--demo-export", help="Analyze synthetic demo and write Excel")
    parser.add_argument("--demo-npsh-export", help="Write synthetic NPSH TDMS + Excel when no real sweep exists")
    parser.add_argument("--gui", action="store_true", default=False, help="Force GUI even if other flags set")
    parser.add_argument("--no-gui", action="store_true", help="Never launch the GUI")
    args = parser.parse_args(argv)

    if args.demo_export:
        session = analyze(make_demo_session())
        path = export_analyzed(session, args.demo_export)
        print(f"Wrote {path}")
        if args.no_gui and not args.gui:
            return 0

    if args.demo_npsh_export:
        from .demo_npsh import make_npsh_demo

        xlsx = Path(args.demo_npsh_export)
        tdms = xlsx.with_suffix(".tdms")
        if xlsx.suffix.lower() != ".xlsx":
            xlsx = Path(str(args.demo_npsh_export) + ".xlsx")
        session, tdms_path, xlsx_path = make_npsh_demo(tdms_path=tdms, xlsx_path=xlsx)
        print(f"Wrote {tdms_path}")
        print(f"Wrote {xlsx_path}")
        print(f"Points: {len(session.points)}  test_type={session.stand.test_type}")
        if args.no_gui and not args.gui:
            return 0

    if args.input and args.export:
        stand = load_stand(args.stand) if args.stand else None
        session = analyze_file(args.input, stand=stand)
        path = export_analyzed(session, args.export)
        print(f"Wrote {path}")
        if not args.gui:
            return 0

    if args.no_gui:
        return 0

    from .gui.app import run_app

    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
