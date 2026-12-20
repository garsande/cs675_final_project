import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from extensions.src import P3_finding_groups_of_stocks as p3

evaluate_grouping = p3.evaluate_grouping
generate_simulated_returns = p3.generate_simulated_returns


def test_simulated_category_tickers_are_unique_and_groupable():
    returns, categories = generate_simulated_returns(n_stocks=30, n_days=20)

    assert returns.columns.is_unique
    assert categories["CST_00"] == "Consumer_Staples"
    assert categories["CDI_00"] == "Consumer_Disc"
    assert {"TEC_00", "ENE_00", "HEA_01", "UTI_01", "FIN_02", "IND_02"} <= set(
        returns.columns
    )

    groups = pd.Series("all", index=returns.columns)
    result = evaluate_grouping(groups, categories, returns)

    assert result["n_cross_category_pairs"] == 405


def test_loads_repository_csv_as_complete_aligned_returns_with_asset_types():
    returns, categories = p3.load_data()
    raw = pd.read_csv(p3.PRICE_CSV_PATH, usecols=["symbol", "asset_type"])
    expected_categories = raw.groupby("symbol")["asset_type"].first()
    expected_categories = expected_categories.reindex(returns.columns).rename("category")

    assert returns.shape == (p3.TOTAL_DAYS, len(returns.columns))
    assert len(returns.columns) >= 2
    assert returns.notna().all().all()
    assert returns.index.is_monotonic_increasing
    pd.testing.assert_series_equal(categories, expected_categories)


def test_load_data_falls_back_to_simulation_only_when_csv_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(p3, "PRICE_CSV_PATH", tmp_path / "missing.csv")

    returns, categories = p3.load_data()

    assert returns.shape == (p3.TOTAL_DAYS, p3.N_STOCKS)
    assert categories.name == "category"
    assert categories.nunique() == 10


def test_load_data_does_not_fall_back_for_malformed_csv(tmp_path):
    malformed_csv = tmp_path / "malformed.csv"
    pd.DataFrame({"date": ["2025-01-01"], "close": [10], "symbol": ["A"]}).to_csv(
        malformed_csv, index=False
    )

    with pytest.raises(ValueError, match="missing required columns"):
        p3.load_data(malformed_csv)


def test_results_directory_is_resolved_from_repository_root():
    assert p3.RESULTS_DIR == Path(p3.__file__).resolve().parents[2] / "results_p3"


def test_save_p3_artifacts_writes_tables_json_and_loss_plot():
    output_dir = Path(__file__).resolve().parent / f".p3_artifact_test_{os.getpid()}"
    assert not output_dir.exists()
    sweep = pd.DataFrame([{"k": 2, "n_occupied": 2, "avg_test_corr": 0.3}])
    comparison = pd.DataFrame([{"Method": "Autoencoder", "Occupied Groups": 2}])
    category_mix = pd.DataFrame({"Tech": [2], "Energy": [1]}, index=pd.Index(["00"], name="group"))
    pairs = pd.DataFrame(columns=[
        "instrument_1",
        "category_1",
        "instrument_2",
        "category_2",
        "group",
        "test_corr",
    ])
    losses = [0.8, 0.4]

    try:
        saved_dir = p3.save_p3_artifacts(
            sweep, comparison, category_mix, pairs, losses, output_dir=output_dir
        )
        loss_fig = p3.plot_training_losses(losses, output_dir=output_dir)
        p3.plt.close(loss_fig)

        expected_files = {
            "p3_baseline_sweep.csv",
            "p3_ae_hierarchy_comparison.csv",
            "p3_category_mix.csv",
            "p3_top_cross_category_pairs.csv",
            "p3_training_losses.csv",
            "p3_results.json",
            "p3_ae_loss.png",
        }
        assert saved_dir == output_dir
        assert expected_files <= {path.name for path in output_dir.iterdir()}

        result = json.loads((output_dir / "p3_results.json").read_text())
        assert result["baseline_sweep"][0]["k"] == 2
        assert result["category_mix"][0] == {"group": "00", "Tech": 2, "Energy": 1}
        assert result["training_losses"] == losses
        saved_losses = pd.read_csv(output_dir / "p3_training_losses.csv")
        assert saved_losses["epoch"].tolist() == [1, 2]
        assert saved_losses["mse_loss"].tolist() == losses
    finally:
        if output_dir.exists():
            shutil.rmtree(output_dir)


def test_plot_surprising_pair_skips_output_when_no_pair_is_eligible():
    output_dir = Path(__file__).resolve().parent / f".p3_empty_pairs_test_{os.getpid()}"
    assert not output_dir.exists()
    dates = pd.date_range("2025-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.03]}, index=dates)
    no_pairs = pd.DataFrame(columns=["instrument_1", "category_1", "instrument_2", "category_2"])

    result = p3.plot_surprising_pair(returns, returns, no_pairs, output_dir=output_dir)

    assert result is None
    assert not output_dir.exists()


def test_plot_surprising_pair_saves_inside_requested_results_directory():
    output_dir = Path(__file__).resolve().parent / f".p3_pair_plot_test_{os.getpid()}"
    assert not output_dir.exists()
    dates = pd.date_range("2025-01-01", periods=3)
    train = pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.02, 0.01, 0.04]}, index=dates)
    test = train * 2
    pairs = pd.DataFrame([{
        "instrument_1": "A",
        "category_1": "Tech",
        "instrument_2": "B",
        "category_2": "Energy",
    }])

    try:
        fig = p3.plot_surprising_pair(train, test, pairs, output_dir=output_dir)
        p3.plt.close(fig)

        assert (output_dir / "p3_surprising_pair.png").is_file()
    finally:
        if output_dir.exists():
            shutil.rmtree(output_dir)
