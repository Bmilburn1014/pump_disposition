from pathlib import Path

from pumpdisp.pipeline import analyze_file, export_analyzed


TDMS = Path("/home/workdir/artifacts/TDMS_test 1.tdms")


def test_real_tdms_ingests_seven_points(tmp_path):
    session = analyze_file(TDMS)
    assert len(session.points) == 7
    assert session.stand.test_type == "performance"
    assert session.stand.rated_flow == 150.0
    assert session.stand.rated_head == 48.0
    assert session.stand.rated_speed_rpm == 3520.0
    p0 = session.points[0]
    assert "flow" in p0.waveforms
    assert "suction_pressure" in p0.waveforms
    assert "discharge_pressure" in p0.waveforms
    assert "power" in p0.waveforms
    assert p0.reduced.q_m3s is not None
    assert p0.reduced.head_m is not None
    assert p0.reduced.npsha_m is not None
    # 7 points should produce a workbook
    out = export_analyzed(session, tmp_path / "from_tdms.xlsx")
    assert out.exists() and out.stat().st_size > 3000
