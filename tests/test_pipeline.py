"""Unit and property tests for the analysis machinery.

The tests that matter most are at the bottom: :class:`TestRecovery` builds a
synthetic market in which tone causes a known post-event drift, runs the real
event-study code over it, and checks that the estimated effect matches the
injected one. A pipeline that cannot recover an effect it was handed has no
business reporting one it found.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.eventstudy import (EventStudy, _prediction_variance, assign_event_days,
                             build_return_panel, estimate_event)
from ecsa.sentiment_finbert import FinBERTScorer
from ecsa.sentiment_lm import LMDictionary
from ecsa.stats_tests import (bmp_test, corrado_rank_test, generalized_sign_test,
                              newey_west_mean, patell_z, t_test, two_way_cluster_ols)
from ecsa.textprep import (parse_call, split_md_qa_from_turns, split_sentences,
                           systematic_subsample)


# ---------------------------------------------------------------------------
class TestSentenceSplitting:
    def test_protects_decimals_and_abbreviations(self):
        text = ("Revenue rose 12.5% to $1.4 billion. Mr. Cook said U.S. demand "
                "was strong across all regions.")
        sents = split_sentences(text, min_words=3)
        assert len(sents) == 2
        assert "12.5%" in sents[0] and "$1.4" in sents[0]
        assert sents[1].startswith("Mr. Cook")

    def test_splits_after_fiscal_quarter(self):
        # "Q3." at a sentence end must NOT be treated as an abbreviation.
        text = "Margins expanded in Q3. We expect that to continue next year."
        sents = split_sentences(text, min_words=3)
        assert len(sents) == 2

    def test_drops_safe_harbour_boilerplate(self):
        text = ("This call contains forward-looking statements as defined in the "
                "Private Securities Litigation Reform Act. Revenue grew sharply "
                "across every single business line.")
        sents = split_sentences(text, min_words=3)
        assert len(sents) == 1
        assert "Revenue grew" in sents[0]

    def test_long_runon_is_chunked(self):
        text = " ".join(["word"] * 400) + "."
        sents = split_sentences(text, min_words=3, max_words=50)
        assert len(sents) > 1
        assert all(len(s.split()) <= 50 for s in sents)

    def test_empty_and_none(self):
        assert split_sentences("") == []
        assert split_sentences(None) == []


class TestSectionSplit:
    def test_opening_operator_turn_does_not_trigger_split(self):
        """The regression that motivated this test.

        The operator's opening turn always pre-announces the Q&A. Splitting on
        it assigns the entire call to Q&A and empties the MD section.
        """
        turns = [
            ("Operator", "Welcome. After the speakers' remarks there will be a "
                         "question-and-answer session. [Operator Instructions]"),
            ("IR", "Thank you and welcome to our fourth quarter call."),
            ("CEO", "We delivered record revenue and expanding margins."),
            ("Operator", "[Operator Instructions] Our first question comes from Jane Doe."),
            ("Analyst", "Can you walk through the guidance assumptions?"),
            ("CEO", "Sure, we assume mid single digit growth."),
        ]
        md, qa, method = split_md_qa_from_turns(turns)
        assert method == "operator_cue"
        assert len(md) == 3          # opening operator + IR + CEO
        assert len(qa) == 2
        assert "record revenue" in md[2][1]
        assert "guidance assumptions" in qa[0][1]

    def test_fallback_to_second_operator_turn(self):
        turns = [("Operator", "Welcome to the call."),
                 ("CEO", "We had a very strong quarter with record margins."),
                 ("Operator", "Our first question comes from the line of A. B."),
                 ("Analyst", "What drove the gross margin expansion this quarter?")]
        md, qa, method = split_md_qa_from_turns(turns)
        assert method == "operator_second"
        assert len(md) == 2 and len(qa) == 1

    def test_parse_call_populates_both_sections(self):
        turns = [("Operator", "Welcome, after remarks we will hold a Q&A."),
                 ("CEO", "Revenue grew strongly and margins expanded nicely."),
                 ("Operator", "We will now begin the question-and-answer session."),
                 ("Analyst", "How should we think about next year's guidance?")]
        pc = parse_call(None, turns)
        assert pc.md_sentences and pc.qa_sentences
        assert pc.n_words > 0


class TestSubsample:
    def test_preserves_order_and_length(self):
        items = [str(i) for i in range(100)]
        out = systematic_subsample(items, 10)
        assert len(out) == 10
        assert out == sorted(out, key=lambda s: items.index(s))
        assert out[0] == "0"

    def test_no_op_when_under_cap(self):
        items = list("abc")
        assert systematic_subsample(items, 10) == items

    def test_spans_the_whole_document(self):
        """The cap must not silently discard the Q&A at the end of the call."""
        items = [str(i) for i in range(1000)]
        out = systematic_subsample(items, 10)
        assert int(out[-1]) > 850


# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lm():
    """The dictionary is loaded once: it is 86k rows and parsing it is slow."""
    return LMDictionary()


class TestLMDictionary:

    def test_dictionary_vintage(self, lm):
        # The LM master dictionary has 354 positive and 2,355 negative words.
        assert len(lm.sets["positive"]) == 354
        assert len(lm.sets["negative"]) == 2355

    def test_negation_flips_positive(self, lm):
        plain = lm.score_text("performance was strong")
        negated = lm.score_text("performance was not strong")
        assert plain["lm_tone"] > 0
        assert negated["lm_tone"] < 0
        assert negated["lm_n_negated"] == 1

    def test_negation_window_is_respected(self, lm):
        # Negator more than three tokens before the positive word: no flip.
        far = lm.score_text("not a single one of these results was strong")
        assert far["lm_n_negated"] == 0

    def test_tone_bounds(self, lm):
        s = lm.score_text("strong excellent great gains improved profitable")
        assert -1.0 <= s["lm_tone"] <= 1.0
        assert s["lm_tone"] == pytest.approx(1.0)

    def test_empty_document(self, lm):
        s = lm.score_text("")
        assert s["lm_n_words"] == 0
        assert np.isnan(s["lm_tone"])


class TestFinBERTAggregation:
    def test_net_tone_arithmetic(self):
        probs = np.array([[0.9, 0.05, 0.05],
                          [0.1, 0.8, 0.1],
                          [0.2, 0.2, 0.6]])
        agg = FinBERTScorer.aggregate(probs, ["a b c", "d e f", "g h i"])
        assert agg["fb_net_tone"] == pytest.approx(((0.85) + (-0.7) + 0.0) / 3)
        assert agg["fb_pos_share"] == pytest.approx(1 / 3)
        assert agg["fb_neg_share"] == pytest.approx(1 / 3)
        assert agg["fb_polarity"] == pytest.approx(0.0)
        assert agg["fb_n_sentences"] == 3

    def test_word_weighting_favours_long_sentences(self):
        probs = np.array([[0.9, 0.0, 0.1], [0.0, 0.9, 0.1]])
        short_pos = ["good " * 2, "bad " * 100]
        agg = FinBERTScorer.aggregate(probs, [s.strip() for s in short_pos])
        # The long negative sentence should dominate the weighted measure.
        assert agg["fb_net_tone_wtd"] < agg["fb_net_tone"]

    def test_empty(self):
        agg = FinBERTScorer.aggregate(np.zeros((0, 3)), [])
        assert agg["fb_n_sentences"] == 0
        assert np.isnan(agg["fb_net_tone"])


# ---------------------------------------------------------------------------
class TestEventAlignment:
    @staticmethod
    def _calendar():
        # Weekdays of January 2024.
        days = pd.bdate_range("2024-01-01", "2024-02-29")
        return pd.DatetimeIndex(days)

    def test_after_close_rolls_to_next_session(self):
        cal = self._calendar()
        calls = pd.DataFrame({"call_datetime": [pd.Timestamp("2024-01-10 16:30")]})
        out = assign_event_days(calls, cal, cutoff_hour=16)
        assert out.loc[0, "event_date"] == pd.Timestamp("2024-01-11")
        assert bool(out.loc[0, "after_close"])

    def test_morning_call_uses_same_session(self):
        cal = self._calendar()
        calls = pd.DataFrame({"call_datetime": [pd.Timestamp("2024-01-10 08:30")]})
        out = assign_event_days(calls, cal, cutoff_hour=16)
        assert out.loc[0, "event_date"] == pd.Timestamp("2024-01-10")

    def test_friday_evening_rolls_over_the_weekend(self):
        cal = self._calendar()
        calls = pd.DataFrame({"call_datetime": [pd.Timestamp("2024-01-12 17:00")]})
        out = assign_event_days(calls, cal, cutoff_hour=16)
        assert out.loc[0, "event_date"] == pd.Timestamp("2024-01-15")  # Monday

    def test_weekend_call_rolls_forward(self):
        cal = self._calendar()
        calls = pd.DataFrame({"call_datetime": [pd.Timestamp("2024-01-13 10:00")]})
        out = assign_event_days(calls, cal, cutoff_hour=16)
        assert out.loc[0, "event_date"] == pd.Timestamp("2024-01-15")


class TestPredictionVariance:
    def test_matches_scalar_market_model_formula(self):
        """The matrix form must reduce to Patell's textbook scalar formula."""
        rng = np.random.default_rng(0)
        L = 200
        rm = rng.normal(0, 0.01, L)
        X_est = np.column_stack([np.ones(L), rm])
        rm_evt = np.array([0.02])
        X_evt = np.column_stack([np.ones(1), rm_evt])
        s2 = 0.0004

        var_ar, _ = _prediction_variance(X_est, X_evt, s2)
        expected = s2 * (1 + 1 / L + (rm_evt[0] - rm.mean()) ** 2 / ((rm - rm.mean()) ** 2).sum())
        assert var_ar[0] == pytest.approx(expected, rel=1e-9)

    def test_car_variance_exceeds_naive_sum(self):
        """Cross terms make Var(CAR) > K * s2; ignoring them overstates t-stats."""
        rng = np.random.default_rng(1)
        L, K = 200, 5
        X_est = np.column_stack([np.ones(L), rng.normal(0, 0.01, L)])
        X_evt = np.column_stack([np.ones(K), rng.normal(0, 0.01, K)])
        _, unit = _prediction_variance(X_est, X_evt, 1.0)
        assert unit > K


class TestEstimation:
    def test_recovers_known_beta(self):
        rng = np.random.default_rng(42)
        L = 250
        rm = rng.normal(0, 0.01, L)
        y = 0.0002 + 1.3 * rm + rng.normal(0, 0.005, L)
        X = np.column_stack([np.ones(L), rm])
        rm_e = rng.normal(0, 0.01, 5)
        Xe = np.column_stack([np.ones(5), rm_e])
        res = estimate_event(y, X, 0.0002 + 1.3 * rm_e, Xe)
        assert res["beta"][1] == pytest.approx(1.3, abs=0.05)
        assert abs(res["ar"]).max() < 0.002


# ---------------------------------------------------------------------------
class TestStatisticalTests:
    def test_t_test_rejects_a_real_mean(self):
        rng = np.random.default_rng(3)
        x = rng.normal(0.01, 0.02, 500)
        r = t_test(x)
        assert r["p"] < 0.001 and r["stat"] > 0

    def test_t_test_size_under_the_null(self):
        """Rejection rate at 5% should be near 5% when the null is true."""
        rng = np.random.default_rng(7)
        rejects = sum(t_test(rng.normal(0, 0.02, 300))["p"] < 0.05 for _ in range(400))
        assert 0.02 < rejects / 400 < 0.09

    def test_bmp_handles_heteroskedastic_events(self):
        rng = np.random.default_rng(11)
        scar = np.concatenate([rng.normal(0, 1, 250), rng.normal(0, 4, 250)])
        r = bmp_test(scar)
        assert r["p"] > 0.05          # no real effect present

    def test_patell_uses_dof_correction(self):
        scar = np.ones(100) * 0.5
        tight = patell_z(scar, np.full(100, 200))
        loose = patell_z(scar, np.full(100, 10))
        assert tight["stat"] > loose["stat"]   # short windows are discounted

    def test_generalized_sign_uses_firm_baseline(self):
        car = np.array([1.0] * 60 + [-1.0] * 40)
        # If firms are positive 60% of the time anyway, 60/100 is not news.
        neutral = generalized_sign_test(car, np.full(100, 0.60))
        surprising = generalized_sign_test(car, np.full(100, 0.30))
        assert neutral["p"] > 0.5
        assert surprising["p"] < 0.001

    def test_corrado_rank_detects_a_shift(self):
        rng = np.random.default_rng(5)
        est = {f"e{i}": rng.normal(0, 0.02, 200) for i in range(150)}
        # Event window returns shifted well into the right tail.
        ev = {f"e{i}": rng.normal(0.05, 0.02, 3) for i in range(150)}
        r = corrado_rank_test(ev, est)
        assert r["p"] < 0.01 and r["stat"] > 0

    def test_corrado_null(self):
        rng = np.random.default_rng(6)
        est = {f"e{i}": rng.normal(0, 0.02, 200) for i in range(150)}
        ev = {f"e{i}": rng.normal(0, 0.02, 3) for i in range(150)}
        assert corrado_rank_test(ev, est)["p"] > 0.05

    def test_newey_west_widens_se_under_autocorrelation(self):
        rng = np.random.default_rng(9)
        e = rng.normal(0, 1, 600)
        ar1 = np.zeros(600)
        for i in range(1, 600):
            ar1[i] = 0.7 * ar1[i - 1] + e[i]
        plain = np.std(ar1, ddof=1) / np.sqrt(600)
        nw = newey_west_mean(ar1, lags=10)
        assert nw["se"] > plain


class TestClusteredOLS:
    def test_recovers_coefficients(self):
        rng = np.random.default_rng(13)
        n = 1200
        x = rng.normal(0, 1, n)
        X = np.column_stack([np.ones(n), x])
        y = 0.5 + 0.8 * x + rng.normal(0, 1, n)
        r = two_way_cluster_ols(y, X, rng.integers(0, 40, n), rng.integers(0, 30, n))
        assert r["beta"][1] == pytest.approx(0.8, abs=0.1)

    def test_clustered_se_exceeds_ols_when_errors_are_correlated(self):
        """Within-cluster correlated errors must inflate the standard error."""
        rng = np.random.default_rng(17)
        n_g, per = 40, 30
        g = np.repeat(np.arange(n_g), per)
        shock = rng.normal(0, 1, n_g)[g]
        n = n_g * per
        x = rng.normal(0, 1, n)
        y = 0.3 * x + shock + rng.normal(0, 0.5, n)
        X = np.column_stack([np.ones(n), x])
        r = two_way_cluster_ols(y, X, g, rng.integers(0, 25, n))
        resid = y - X @ r["beta"]
        s2 = resid @ resid / (n - 2)
        ols_se = np.sqrt(s2 * np.linalg.pinv(X.T @ X)[0, 0])
        assert r["se"][0] > ols_se      # intercept absorbs the cluster shock

    def test_psd_repair_keeps_se_finite(self):
        rng = np.random.default_rng(19)
        n = 80
        X = np.column_stack([np.ones(n), rng.normal(0, 1, n)])
        y = rng.normal(0, 1, n)
        r = two_way_cluster_ols(y, X, rng.integers(0, 4, n), rng.integers(0, 3, n))
        assert np.all(np.isfinite(r["se"]))


# ---------------------------------------------------------------------------
class TestRecovery:
    """End-to-end: inject a known tone -> drift relation and recover it."""

    @staticmethod
    def _synthetic(seed: int = 0, n_tickers: int = 40, n_events: int = 400,
                   effect: float = 0.02):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2019-01-01", "2023-12-31")
        tickers = [f"T{i:03d}" for i in range(n_tickers)]

        mkt = rng.normal(0.0003, 0.01, len(dates))
        rows = []
        betas = {t: rng.uniform(0.6, 1.6) for t in tickers}
        idio = {t: rng.uniform(0.008, 0.02) for t in tickers}
        for t in tickers:
            r = 0.0001 + betas[t] * mkt + rng.normal(0, idio[t], len(dates))
            rows.append(pd.DataFrame({"date": dates, "ticker": t, "ret": r,
                                      "close": 100.0, "volume": 1e6}))
        prices = pd.concat(rows, ignore_index=True)

        market = pd.DataFrame({"date": dates, "mkt_ret": mkt})
        factors = pd.DataFrame({"date": dates, "mkt_rf": mkt - 0.00002,
                                "smb": rng.normal(0, 0.004, len(dates)),
                                "hml": rng.normal(0, 0.004, len(dates)),
                                "rmw": rng.normal(0, 0.003, len(dates)),
                                "cma": rng.normal(0, 0.003, len(dates)),
                                "mom": rng.normal(0, 0.005, len(dates)),
                                "rf": 0.00002})

        # Events safely inside the calendar so estimation windows exist.
        valid = dates[260:-40]
        ev_dates = rng.choice(valid, n_events, replace=True)
        ev_tickers = rng.choice(tickers, n_events, replace=True)
        tone = rng.normal(0, 1, n_events)

        events = pd.DataFrame({
            "call_id": [f"C{i:04d}" for i in range(n_events)],
            "ticker": ev_tickers,
            "event_date": pd.DatetimeIndex(ev_dates),
            "tone": tone,
        })

        # Inject the effect: tone shifts returns on days +1..+5 by
        # effect * tone / 5 per day, i.e. CAR[1,5] = effect * tone.
        pos = {t: {d: i for i, d in enumerate(dates)} for t in tickers}
        prices = prices.set_index(["ticker", "date"]).sort_index()
        for _, e in events.iterrows():
            i0 = pos[e["ticker"]][e["event_date"]]
            for k in range(1, 6):
                if i0 + k < len(dates):
                    prices.loc[(e["ticker"], dates[i0 + k]), "ret"] += effect * e["tone"] / 5
        prices = prices.reset_index()
        return prices, market, factors, events

    def test_recovers_injected_drift(self):
        effect = 0.02
        prices, market, factors, events = self._synthetic(effect=effect)
        panel = build_return_panel(prices, market, factors)
        es = EventStudy(panel, model="market_model", estimation_start=-252,
                        estimation_end=-31, min_estimation_obs=120)
        cars, _ = es.run(events, [(1, 5), (0, 0)])
        merged = cars.merge(events[["call_id", "tone"]], on="call_id")

        assert len(merged) > 300
        slope = np.polyfit(merged["tone"], merged["car_1_5"], 1)[0]
        # Recovered slope should be within 15% of the injected effect.
        assert slope == pytest.approx(effect, rel=0.15)

        # And there must be no effect on the announcement day itself.
        slope0 = np.polyfit(merged["tone"], merged["car_0_0"], 1)[0]
        assert abs(slope0) < effect / 4

    def test_no_effect_when_none_injected(self):
        prices, market, factors, events = self._synthetic(effect=0.0, seed=2)
        panel = build_return_panel(prices, market, factors)
        es = EventStudy(panel, model="ff3")
        cars, _ = es.run(events, [(1, 5)])
        merged = cars.merge(events[["call_id", "tone"]], on="call_id")
        r = t_test(merged["car_1_5"].to_numpy())
        assert r["p"] > 0.01
        slope = np.polyfit(merged["tone"], merged["car_1_5"], 1)[0]
        assert abs(slope) < 0.004
