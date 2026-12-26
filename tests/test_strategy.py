import numpy as np
import pandas as pd
import pytest

from src.strategy import (
    choose_cutoff,
    cutoff_curve,
    empirical_lgd,
    expected_loss,
    financial_impact,
    risk_bands,
)


@pytest.fixture
def scored():
    rng = np.random.default_rng(5)
    n = 5000
    score = rng.uniform(450, 750, n)
    p_bad = 1 / (1 + np.exp((score - 560) / 40))  # monotone: higher score, fewer bads
    bad = (rng.random(n) < p_bad).astype(int)
    funded = rng.integers(1000, 30000, n).astype(float)
    return pd.DataFrame(
        {
            "score": score,
            "pd_hat": p_bad,
            "bad": bad,
            "funded_amnt": funded,
            "recoveries": np.where(bad == 1, funded * 0.1, 0.0),
        }
    )


def test_cutoff_zero_approves_everyone(scored):
    row = cutoff_curve(scored, "score", "bad", [0]).iloc[0]
    assert row["approval_rate"] == 1.0
    assert row["bad_rate_approved"] == pytest.approx(scored["bad"].mean())


def test_cutoff_above_max_approves_nobody_without_error(scored):
    row = cutoff_curve(scored, "score", "bad", [10_000]).iloc[0]
    assert row["approval_rate"] == 0.0 and np.isnan(row["bad_rate_approved"])


def test_bad_rate_non_increasing_in_cutoff(scored):
    curve = cutoff_curve(scored, "score", "bad", np.arange(450, 700, 10))
    rates = curve["bad_rate_approved"].dropna().to_numpy()
    assert (np.diff(rates) <= 0.02).all() and rates[-1] < rates[0]
    assert curve["approval_rate"].is_monotonic_decreasing


def test_empirical_lgd_formula_and_bounds():
    df = pd.DataFrame(
        {"bad": [1, 1, 0], "funded_amnt": [1000.0, 3000.0, 5000.0], "recoveries": [100.0, 300.0, 0.0]}
    )
    assert empirical_lgd(df) == pytest.approx(1 - 400 / 4000)
    over = df.assign(recoveries=[2000.0, 4000.0, 0.0])
    assert empirical_lgd(over) == 0.0  # clipped, recoveries cannot make LGD negative


def test_expected_loss_formula():
    assert expected_loss(np.array([0.1]), 0.5, np.array([1000.0]))[0] == pytest.approx(50.0)


def test_risk_bands_have_monotone_bad_rate_and_cover_all_rows(scored):
    bands = risk_bands(scored, "score", n_bands=5)
    assert list(bands.columns) == ["band", "score_min", "score_max", "n", "bad_rate"]
    assert bands["n"].sum() == len(scored) and len(bands) == 5
    assert bands["bad_rate"].is_monotonic_decreasing  # band 1 = riskiest


def test_risk_bands_use_given_edges(scored):
    bands = risk_bands(scored, "score", n_bands=3, edges=[500.0, 600.0])
    assert bands["n"].sum() == len(scored)
    assert (scored["score"] < 500).sum() == bands.loc[bands["band"] == 1, "n"].iloc[0]


def test_choose_cutoff_picks_lowest_cutoff_meeting_the_bad_rate_target(scored):
    curve = cutoff_curve(scored, "score", "bad", np.arange(450, 700, 10))
    base = scored["bad"].mean()
    cut = choose_cutoff(curve, base, 0.75)
    ok = curve[(curve["bad_rate_approved"] <= 0.75 * base) & (curve["approval_rate"] > 0)]
    assert cut == ok["cutoff"].min()
    assert choose_cutoff(curve, base, 0.0001) is None


def test_financial_impact_matches_manual_sums(scored):
    out = financial_impact(scored, "score", "pd_hat", [0.0], lgd=0.9).iloc[0]
    assert out["approved_exposure"] == pytest.approx(scored["funded_amnt"].sum())
    assert out["expected_loss"] == pytest.approx((scored["pd_hat"] * 0.9 * scored["funded_amnt"]).sum())
    actual = (scored["bad"] * (scored["funded_amnt"] - scored["recoveries"])).sum()
    assert out["actual_loss"] == pytest.approx(actual)
    assert out["actual_loss_rate"] == pytest.approx(actual / scored["funded_amnt"].sum())
