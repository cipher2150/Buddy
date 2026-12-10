import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from train import cqr_margin  # noqa: E402


def test_cqr_reaches_target_coverage_on_heldout():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40_000)
    lo, hi = np.full_like(y, -0.5), np.full_like(y, 0.5)  # deliberately too narrow (~38 % coverage)
    q = cqr_margin(lo[:20_000], hi[:20_000], y[:20_000], alpha=0.2)
    cov = np.mean((y[20_000:] >= lo[20_000:] - q) & (y[20_000:] <= hi[20_000:] + q))
    assert abs(cov - 0.8) < 0.01


def test_cqr_shrinks_too_wide_interval():
    y = np.zeros(1000)
    assert cqr_margin(np.full(1000, -5.0), np.full(1000, 5.0), y) < 0  # negative margin narrows the band


def test_mondrian_per_category_and_fallback():
    from train import mondrian_margins

    from core.models import GLOBAL_MARGIN, conformal_margin

    rng = np.random.default_rng(1)
    n = 20_000
    cat = np.where(np.arange(n) % 2 == 0, "narrow_noise", "wide_noise")
    y = rng.normal(size=n) * np.where(cat == "wide_noise", 3.0, 0.5)
    lo, hi = np.full(n, -0.5), np.full(n, 0.5)
    cal = np.arange(n) < n // 2
    m = mondrian_margins(lo[cal], hi[cal], y[cal], cat[cal])
    assert m["wide_noise"] > m[GLOBAL_MARGIN] > m["narrow_noise"]
    margin = conformal_margin(m, cat[~cal])
    inside = (y[~cal] >= lo[~cal] - margin) & (y[~cal] <= hi[~cal] + margin)
    for c in ("narrow_noise", "wide_noise"):  # each category hits 80 %, which one global margin cannot
        assert abs(inside[cat[~cal] == c].mean() - 0.8) < 0.02
    assert conformal_margin(m, np.array(["never_seen"]))[0] == m[GLOBAL_MARGIN]
    small = mondrian_margins(lo[:150], hi[:150], y[:150], np.array(["a"] * 50 + ["b"] * 100))
    assert "a" not in small and "b" in small
