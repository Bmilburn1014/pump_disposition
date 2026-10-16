from pumpdisp.demo_npsh import FLOWS_GPM, NPSH3_FT, write_npsh_tdms
from pumpdisp.npsh import npsh3_by_flow
from pumpdisp.pipeline import analyze_file


def test_synthetic_npsh3_near_planted(tmp_path):
    tdms = write_npsh_tdms(tmp_path / "npsh.tdms")
    session = analyze_file(tdms)
    session.stand.test_type = "npsh"
    results = npsh3_by_flow(session)
    assert len(results) == 4
    planted = dict(zip([float(q) for q in FLOWS_GPM], [float(v) for v in NPSH3_FT]))
    for r in results:
        # Interpolator should land within 3 ft of the planted breakdown
        nearest = min(planted, key=lambda q: abs(q - r.q_display))
        assert r.npsh3_display is not None
        assert abs(r.npsh3_display - planted[nearest]) < 3.0
