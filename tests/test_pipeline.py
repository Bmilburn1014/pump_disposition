from pumpdisp.demo_data import make_demo_session
from pumpdisp.pipeline import analyze, export_analyzed


def test_demo_flags_planted_faults(tmp_path):
    session = analyze(make_demo_session())
    assert len(session.points) == 8
    by_id = {p.point_id: p for p in session.points}
    # TP02 hunting flow should trip HI fluctuation or instability
    assert by_id["TP02"].validity.flags
    # TP07 flatlined discharge should fail
    assert by_id["TP07"].validity.auto_valid is False
    assert any(f.code == "flatline" for f in by_id["TP07"].validity.flags)
    # At least some points remain usable for a curve
    assert sum(p.reduced.include_in_curve for p in session.points) >= 4
    # Reduced head exists on a clean point
    assert by_id["TP05"].reduced.h_corr_m is not None
    out = export_analyzed(session, tmp_path / "demo.xlsx")
    assert out.exists() and out.stat().st_size > 2000
