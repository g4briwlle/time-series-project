"""Testes da separação temporal; executáveis com a biblioteca padrão."""
import importlib.util
from datetime import date, timedelta
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "part3/src/temporal_selection.py"
SPEC = importlib.util.spec_from_file_location("temporal_selection", PATH)
selection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selection)


class TemporalSelectionTests(unittest.TestCase):
    def test_windows_end_within_cutoff(self):
        end = date(2016, 3, 27)
        origins = selection.origins_before(end)
        self.assertEqual(origins[-1] + timedelta(days=28), end)
        self.assertTrue(all(origin + timedelta(days=28) <= end for origin in origins))
        self.assertEqual(len(set(origins)), 3)

    def test_nested_selection_never_reads_official_validation(self):
        calls = []
        def evaluate(config, origin):
            calls.append(origin)
            return config["loss"]
        configs = [{"loss": 2}, {"loss": 1}]
        best, report = selection.nested_forecast_cv(configs, "2016-03-27", evaluate)
        self.assertEqual(best, {"loss": 1})
        self.assertEqual(len(report["outer"]), 2)
        self.assertEqual(len(report["ranking"]), 2)
        self.assertTrue(all(origin + timedelta(days=28) <= date(2016, 3, 27) for origin in calls))
        for fold in report["outer"]:
            origin = date.fromisoformat(fold["origin"])
            self.assertTrue(all(inner + timedelta(days=28) <= origin
                                for inner in selection.origins_before(origin)))

    def test_strategy_and_params_are_selected_together(self):
        configs = [{"strategy": strategy, "trees": trees}
                   for strategy in ("direta", "recursiva") for trees in (200, 400)]
        best, _ = selection.search(configs, "2016-03-27",
                                   lambda config, origin: int(config != configs[-1]))
        self.assertEqual(best, configs[-1])

    def test_ties_are_deterministic(self):
        best, _ = selection.search([{"x": 1}, {"x": 2}], "2016-03-27", lambda *args: 1)
        self.assertEqual(best, {"x": 1})

    def test_invalid_scores_and_empty_grid(self):
        for score in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                selection.search([{}], "2016-03-27", lambda *args: score)
        with self.assertRaises(ValueError):
            selection.expand_grid({"trees": []})
        with self.assertRaises(ValueError):
            selection.search([], "2016-03-27", lambda *args: 0)


if __name__ == "__main__":
    unittest.main()
