"""Drift tests: PSI, thresholds and snapshots built from the fixture Silver data (no Cosmos)."""

import numpy as np
import pandas as pd
import pytest

from pipeline import drift
from pipeline.bronze import make_bronze
from pipeline.silver import make_silver

RUN_1 = ("20261201T100000Z", "2026-12-01T10:00:00+00:00")
RUN_2 = ("20261202T100000Z", "2026-12-02T10:00:00+00:00")
RUN_3 = ("20261203T100000Z", "2026-12-03T10:00:00+00:00")


class ZeroModel:
    """Predicts 0 for every row, so its MAE is the mean of the real sales."""

    def predict(self, features):
        """Return one zero per row."""
        return np.zeros(len(features))


@pytest.fixture
def data(sources):
    """The fixture Silver table: stores 1 and 2, 5 families, 1 Mar -> 15 Aug 2017."""
    silver, _ = make_silver(make_bronze(sources, "batch", "2017-08-16T00:00:00+00:00"))
    table = pd.DataFrame(silver)
    table["date"] = pd.to_datetime(table["date"])
    return table


def snapshot(data, snapshots, run):
    """Build the drift snapshot of one run."""
    return drift.make_drift_snapshot(data, ZeroModel(), snapshots, *run)


def changed(data, sales_factor=1.5, more_promotions=True):
    """A copy of the data as in the README drift test: more sales, more promotions."""
    copy = data.copy()
    copy["sales"] = copy["sales"] * sales_factor
    if more_promotions:
        copy["onpromotion"] = copy["onpromotion"] * 2 + 3
    return copy


# --- Building blocks ---


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (None, drift.NOT_ENOUGH_DATA),
        (-0.5, drift.OK),
        (0.0999, drift.OK),
        (0.10, drift.WARNING),
        (0.2499, drift.WARNING),
        (0.25, drift.DRIFT),
        (3.0, drift.DRIFT),
    ],
)
def test_status_thresholds(change, expected):
    assert drift.status(change, drift.PSI_LIMITS) == expected
    assert drift.status(change, drift.MAE_LIMITS) == expected


def test_psi_is_zero_for_the_same_distribution_and_grows_with_the_shift():
    # Arrange
    values = np.arange(1000, dtype=float)
    reference = drift.profile(values)

    # Act
    same = drift.psi(reference["shares"], drift.bin_shares(values, reference["edges"]))
    small = drift.psi(reference["shares"], drift.bin_shares(values * 1.05, reference["edges"]))
    large = drift.psi(reference["shares"], drift.bin_shares(values * 1.5, reference["edges"]))

    # Assert
    assert same == pytest.approx(0.0)
    assert 0 < small < large
    assert large >= drift.PSI_LIMITS[1]


def test_profile_of_many_zeros_merges_bins_and_shares_sum_to_one():
    # Arrange: mostly no promotions, like onpromotion
    values = np.array([0.0] * 90 + [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 89.0])

    # Act
    result = drift.profile(values)

    # Assert
    assert len(result["edges"]) == len(set(result["edges"]))
    assert len(result["shares"]) == len(result["edges"]) + 1
    assert sum(result["shares"]) == pytest.approx(1.0)


def test_profile_of_no_values_has_no_mean():
    assert drift.profile(np.array([])) == {"mean": None, "edges": [], "shares": []}


def test_transactions_are_counted_once_per_store_and_day(data):
    # Act
    values = drift.feature_values(data, "transactions")

    # Assert: the 5 family rows of a store-day share one transactions value
    store_days = data.drop_duplicates(["date", "store_nbr"])
    assert len(values) == store_days["transactions"].notna().sum()


def test_weekly_mae_covers_the_test_weeks_and_skips_rows_without_sales(data):
    # Arrange: one test row without real sales
    test_rows = data.index[data["date"] == pd.Timestamp("2017-08-01")]
    data.loc[test_rows[0], "sales"] = np.nan

    # Act
    weeks = drift.weekly_mae(data, ZeroModel())

    # Assert: 31 Jul -> 15 Aug is weeks of 7, 7 and 2 days; 2 stores x 5 families per day
    assert [(w["week"], w["start"], w["end"]) for w in weeks] == [
        (1, "2017-07-31", "2017-08-06"),
        (2, "2017-08-07", "2017-08-13"),
        (3, "2017-08-14", "2017-08-15"),
    ]
    assert [w["rows"] for w in weeks] == [69, 70, 20]
    week_1 = data[data["date"].between("2017-07-31", "2017-08-06")]["sales"].dropna()
    assert weeks[0]["mae"] == pytest.approx(week_1.mean())


def test_weekly_mae_is_empty_without_test_rows(data):
    # Arrange: only training dates
    early = data[data["date"] < pd.Timestamp("2017-06-01")]

    # Act / Assert
    assert drift.weekly_mae(early, ZeroModel()) == []
    assert drift.overall_mae([]) is None


# --- Snapshots: first run, unchanged run, changed run ---


def test_first_run_has_not_enough_data_yet(data):
    # Act
    result = snapshot(data, [], RUN_1)

    # Assert
    assert result["id"] == f"drift_{RUN_1[0]}"
    assert result["record_type"] == "drift_snapshot"
    assert result["reference_batch_id"] == RUN_1[0]
    assert {r["status"] for r in result["data_drift"].values()} == {drift.NOT_ENOUGH_DATA}
    assert all(r["psi"] is None for r in result["data_drift"].values())
    assert result["model_drift"]["status"] == drift.NOT_ENOUGH_DATA
    assert {w["status"] for w in result["model_drift"]["weeks"]} == {drift.NOT_ENOUGH_DATA}
    assert set(result["profiles"]) == set(drift.FEATURES)
    assert result["test_mae"] > 0


def test_a_rerun_of_the_same_snapshot_is_not_its_own_reference(data):
    # Arrange: the run's own snapshot is already in Cosmos (pipeline re-run with the same id)
    first = snapshot(data, [], RUN_1)

    # Act
    result = snapshot(data, [first], RUN_1)

    # Assert
    assert result["model_drift"]["status"] == drift.NOT_ENOUGH_DATA


def test_same_data_again_is_ok(data):
    # Arrange
    first = snapshot(data, [], RUN_1)

    # Act
    result = snapshot(data, [first], RUN_2)

    # Assert
    assert result["reference_batch_id"] == RUN_1[0]
    for feature, values in result["data_drift"].items():
        assert values["status"] == drift.OK, feature
        assert values["psi"] == pytest.approx(0.0)
    assert result["model_drift"]["change"] == pytest.approx(0.0)
    assert result["model_drift"]["status"] == drift.OK


def test_more_sales_and_promotions_is_drift(data):
    # Arrange
    first = snapshot(data, [], RUN_1)

    # Act
    result = snapshot(changed(data), [first], RUN_2)

    # Assert: sales and promotions moved, transactions did not
    statuses = {f: r["status"] for f, r in result["data_drift"].items()}
    assert statuses == {"sales": drift.DRIFT, "onpromotion": drift.DRIFT, "transactions": drift.OK}
    assert result["data_drift"]["sales"]["mean_change"] == pytest.approx(0.5)
    model = result["model_drift"]
    assert model["change"] == pytest.approx(0.5)
    assert model["status"] == drift.DRIFT
    assert {w["status"] for w in model["weeks"]} == {drift.DRIFT}


def test_a_small_mae_increase_is_a_warning(data):
    # Arrange
    first = snapshot(data, [], RUN_1)

    # Act: 15% more sales -> the zero model's MAE grows by 15%
    result = snapshot(changed(data, sales_factor=1.15, more_promotions=False), [first], RUN_2)

    # Assert
    assert result["model_drift"]["change"] == pytest.approx(0.15)
    assert result["model_drift"]["status"] == drift.WARNING


def test_the_reference_is_always_the_first_run(data):
    # Arrange: run 1 original, run 2 changed
    first = snapshot(data, [], RUN_1)
    second = snapshot(changed(data), [first], RUN_2)

    # Act: run 3 is still the changed data
    result = snapshot(changed(data), [second, first], RUN_3)

    # Assert: compared with run 1, not with the identical run 2
    assert result["reference_batch_id"] == RUN_1[0]
    assert result["data_drift"]["sales"]["status"] == drift.DRIFT