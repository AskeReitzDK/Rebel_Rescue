"""Small format and API tests for the rebel_decode package."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import rebel_decode as rd
from rebel_decode.diagnostics import (
    find_data_dir,
    make_loc_predictions,
    run_loc_baseline_validation,
)
from rebel_decode.diagnostics.nea_smoother import (
    collect_nearby_nea_anchors,
    collect_nea_region_samples,
    compare_nearby_models,
    evaluate_nea_regions,
    fit_star_id_proximity,
    predict_nearby_nea_regions,
    predict_nea_regions,
)
from rebel_decode.diagnostics.score_analysis import (
    analyze_development_world,
    choose_training_uncertainties,
    compare_development_smoothers,
    compare_prediction_rows,
    summarize_anchor_provenance,
    summarize_score_comparison,
)
from rebel_decode.diagnostics.frozen_evaluation import evaluate_frozen_worlds
from rebel_decode.predictors import CotLocInterpolation, CotLocNearest, CotLocNearbyNea, CotLocNeaRegions


class LineParserTests(unittest.TestCase):
    def test_public_and_answer_lines(self):
        self.assertEqual(
            rd.parse_public("t=12, LOC, Rolf, (1.0, 2.0, 3.0)"),
            (12, "LOC", "Rolf", "(1.0, 2.0, 3.0)"),
        )
        self.assertEqual(
            rd.parse_answer("12 Rolf 1.0 2.0 3.0 5.0"),
            (12, "Rolf", 1.0, 2.0, 3.0, 5.0),
        )

    def test_truth_lines(self):
        self.assertEqual(
            rd.parse_starsystem(
                "StarSystem{loc=(1.0, 2.0, 3.0), nNeigh=4, name='StarID_00001'}"
            ),
            (1.0, 2.0, 3.0, 4, "StarID_00001"),
        )
        self.assertEqual(
            rd.parse_rebel("RebelID_00001, Rolf     , RebelType, ShipID_00001"),
            ("Rolf", "ShipID_00001"),
        )
        self.assertEqual(
            rd.parse_msg(
                "MSG 12 RebelID_00001(Rolf) ShipID_00001 "
                "loc=(1.0, 2.0, 3.0) MSG(LOC)"
            ),
            (12, "RebelID_00001", "Rolf", "ShipID_00001", 1.0, 2.0, 3.0, "LOC"),
        )
        self.assertEqual(
            rd.parse_movement("MOVE 12 ShipID_00001 (1.0, 2.0, 3.0) True"),
            (12, 1.0, 2.0, 3.0, "ShipID_00001", "True"),
        )

    def test_malformed_line_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Invalid public message"):
            rd.parse_public("not a public message")


class FileReaderTests(unittest.TestCase):
    def test_find_data_dir_from_workspace(self):
        self.assertTrue((find_data_dir() / "assignment_public.txt").is_file())

    def test_public_reader_groups_messages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, Rolf, Mira\n"
                "t=2, LOC, Mira, (1.0, 2.0, 3.0)\n",
                encoding="utf-8",
            )

            public = rd.parse_public_data(public_path)

        self.assertEqual(len(public.get_cot()), 1)
        self.assertEqual(len(public.get_loc()), 1)
        self.assertEqual(public.get_flavour_dict(), {"Rolf": "COT", "Mira": "LOC"})
        self.assertEqual(list(public.get_rebs()), ["Rolf", "Mira"])

    def test_truth_reader_builds_ship_relationships(self):
        truth_text = "\n".join(
            [
                "StarSystem{loc=(1.0, 2.0, 3.0), nNeigh=4, name='StarID_00001'}",
                "RebelID_00001, Rolf     , RebelType, ShipID_00001",
                "MOVE 1 ShipID_00001 (1.0, 2.0, 3.0) True",
                "MSG 1 RebelID_00001(Rolf) ShipID_00001 "
                "loc=(1.0, 2.0, 3.0) MSG(LOC)",
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            truth_path = Path(temporary_directory) / "truth.txt"
            truth_path.write_text(truth_text, encoding="utf-8")

            truth = rd.parse_truth_data(truth_path)

        self.assertEqual(truth.get_rebels(), {"Rolf": "ShipID_00001"})
        self.assertEqual(truth.get_ships(), {"ShipID_00001": ["Rolf"]})
        self.assertEqual(truth.get_max_time(), 1)
        self.assertEqual(len(truth.get_messages()), 1)
        message = truth.get_messages().iloc[0]
        self.assertEqual(message["msg"], "LOC")
        self.assertEqual(message["shipid"], "ShipID_00001")


class ScoringTests(unittest.TestCase):
    def test_score_attribution_rejects_reserved_worlds(self):
        with self.assertRaisesRegex(ValueError, "Only development"):
            analyze_development_world(Path("unused"), "0008")

    def test_anchor_provenance_groups_reused_source_times(self):
        from rebel_decode.models import TruthInfo

        truth = TruthInfo(
            stars=pd.DataFrame(), moves=pd.DataFrame(), messages=pd.DataFrame(),
            ships={"S": ["A"]}, rebels={"A": "S"},
        )
        regions = pd.DataFrame([
            {"messenger": "A", "t": 10, "component_id": 0, "anchor_component_id": 0,
             "anchor_t": 20, "loc_t": 21, "anchor_star": "StarID_00001", "weight": 0.4},
            {"messenger": "A", "t": 10, "component_id": 0, "anchor_component_id": 0,
             "anchor_t": 20, "loc_t": 21, "anchor_star": "StarID_00001", "weight": 0.6},
        ])
        result = summarize_anchor_provenance(regions, truth).iloc[0]
        self.assertEqual(result["anchor_rows"], 2)
        self.assertEqual(result["same_component_anchor_rows"], 2)
        self.assertEqual(result["distinct_source_nea"], 1)
        self.assertEqual(result["distinct_source_loc"], 1)
        self.assertEqual(result["min_source_nea_time"], 20)

    def test_training_uncertainty_selects_only_supplied_errors(self):
        settings = choose_training_uncertainties([(np.array([2.0, 2.0]), 1)], (0.5, 1.0, 2.0))
        self.assertEqual(settings["score_tuned"], 1.0)
        self.assertGreater(settings["radial_68"], 0)
        self.assertEqual(settings["fixed_0.5"], 0.5)

    def test_smoother_uncertainty_folds_exclude_target_world(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for world, truth_x in (("0001", 1), ("0002", 4)):
                (directory / f"{world}_public.txt").write_text(
                    "t=1, LOC, Rebel, (0, 0, 0)\n", encoding="utf-8"
                )
                (directory / f"{world}_truth.txt").write_text(
                    f"StarSystem{{loc=({truth_x}.0, 0.0, 0.0), nNeigh=1, name='StarID_00001'}}\n"
                    f"StarSystem{{loc=({truth_x + 10}.0, 0.0, 0.0), nNeigh=1, name='StarID_00002'}}\n"
                    "RebelID_00001, Rebel, RebelType, ShipID_00001\n"
                    f"MOVE 1 ShipID_00001 ({truth_x}.0, 0.0, 0.0) True\n"
                    f"MOVE 2 ShipID_00001 ({truth_x}.0, 0.0, 0.0) True\n",
                    encoding="utf-8",
                )
            with patch(
                "rebel_decode.diagnostics.nea_smoother.fit_star_id_proximity",
                wraps=fit_star_id_proximity,
            ) as fit:
                results = compare_development_smoothers(
                    directory, worlds=("0001", "0002"), max_time=2, uncertainty_grid=(1, 2, 4)
                )

        selected = results.loc[
            (results["smoother"] == "interpolation") & (results["uncertainty_method"] == "score_tuned")
        ].set_index("world")
        self.assertEqual(selected.loc["0001", "uncertainty"], 2.0)
        self.assertEqual(selected.loc["0002", "uncertainty"], 1.0)
        self.assertEqual(selected.loc["0001", "mean_position_error"], 1.0)
        expected = 2000 * np.exp(-1 / 8) / ((2 * np.pi) ** 1.5 * 2 ** 3)
        self.assertAlmostEqual(selected.loc["0001", "score"], expected)
        self.assertIn("radial_95_coverage", results.columns)
        nearby = results.loc[
            (results["smoother"] == "nearby_nea") & (results["uncertainty_method"] == "score_tuned")
        ].set_index("world")
        self.assertEqual(nearby.loc["0001", "uncertainty_source"], "interpolation")
        self.assertEqual(nearby.loc["0001", "uncertainty"], selected.loc["0001", "uncertainty"])
        self.assertEqual(nearby.loc["0001", "score"], selected.loc["0001", "score"])
        self.assertEqual(fit.call_args_list[0].args[0][0]["x"].iloc[0], 4.0)
        self.assertEqual(fit.call_args_list[1].args[0][0]["x"].iloc[0], 1.0)
        with self.assertRaisesRegex(ValueError, "Only development"):
            compare_development_smoothers(Path("unused"), worlds=("0001", "0008"))

    def test_row_score_attribution_matches_assignment_scorer(self):
        truth_text = "\n".join([
            "RebelID_00001, Rolf, RebelType, ShipID_00001",
            "RebelID_00002, Mira, RebelType, ShipID_00001",
            "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True",
            "MOVE 2 ShipID_00001 (0.0, 0.0, 0.0) True",
        ])
        with tempfile.TemporaryDirectory() as temporary_directory:
            truth_path = Path(temporary_directory) / "truth.txt"
            truth_path.write_text(truth_text, encoding="utf-8")
            truth = rd.parse_truth_data(truth_path)
        baseline = pd.DataFrame([
            {"t": 1, "name": "Rolf", "x": 2.0, "y": 0.0, "z": 0.0},
            {"t": 2, "name": "Rolf", "x": 2.0, "y": 0.0, "z": 0.0},
        ])
        candidate = pd.DataFrame([
            {"t": 1, "name": "Rolf", "x": 0.0, "y": 0.0, "z": 0.0},
            {"t": 1, "name": "Mira", "x": 5.0, "y": 0.0, "z": 0.0},
        ])
        rows = compare_prediction_rows(truth, baseline, candidate)
        expected = (
            rd.score_predictions(truth, candidate.assign(uncertainty=0.5)).overall_score
            - rd.score_predictions(truth, baseline.assign(uncertainty=0.5)).overall_score
        )
        self.assertAlmostEqual(rows["score_delta"].sum(), expected)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows["changed"].sum(), 3)
        self.assertEqual(rows.loc[rows["name"] == "Mira", "score_baseline"].iloc[0], 0.0)
        summary, events = summarize_score_comparison(rows)
        self.assertAlmostEqual(summary["score_delta"], expected)
        self.assertEqual(summary["changed_ship_times"], 2)
        self.assertEqual(summary["new_rows"], 1)
        self.assertEqual(summary["removed_rows"], 1)
        self.assertEqual(len(events), 2)
        malformed = candidate.copy()
        malformed.loc[0, "x"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            compare_prediction_rows(truth, baseline, malformed)

    def test_scorer_returns_structured_result(self):
        truth_text = "\n".join(
            [
                "RebelID_00001, Rolf     , RebelType, ShipID_00001",
                "MOVE 1 ShipID_00001 (1.0, 2.0, 3.0) True",
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            truth_path = Path(temporary_directory) / "truth.txt"
            answer_path = Path(temporary_directory) / "answer.txt"
            truth_path.write_text(truth_text, encoding="utf-8")
            answer_path.write_text("1 Rolf 1.0 2.0 3.0 1.0\n", encoding="utf-8")

            result = rd.score_assignment(truth_path, answer_path)
            truth = rd.parse_truth_data(truth_path)
            in_memory_result = rd.score_predictions(
                truth,
                pd.DataFrame(
                    [
                        {
                            "t": 1,
                            "name": "Rolf",
                            "x": 1.0,
                            "y": 2.0,
                            "z": 3.0,
                            "uncertainty": 1.0,
                        }
                    ]
                ),
            )

        self.assertEqual(result.prediction_count, 1)
        self.assertEqual(result.rebel_count, 1)
        self.assertEqual(result.overall_score, result.scores_by_rebel["Rolf"])
        self.assertGreater(result.overall_score, 0)
        self.assertEqual(in_memory_result.overall_score, result.overall_score)
        self.assertAlmostEqual(result.overall_score, 1000 / (2 * np.pi) ** 1.5)


class MovementTests(unittest.TestCase):
    def test_short_destination_is_reached_exactly(self):
        destination = np.array([3.0, 4.0, 0.0])
        result = rd.step_toward_destination([0.0, 0.0, 0.0], destination)
        np.testing.assert_array_equal(result, destination)

    def test_destination_at_speed_limit_is_reached_exactly(self):
        destination = np.array([60.0, 80.0, 0.0])
        result = rd.step_toward_destination([0.0, 0.0, 0.0], destination)
        np.testing.assert_array_equal(result, destination)

    def test_far_destination_limits_step_to_max_speed(self):
        result = rd.step_toward_destination(
            [0.0, 0.0, 0.0], [300.0, 400.0, 0.0]
        )
        self.assertAlmostEqual(float(np.linalg.norm(result)), 100.0)
        self.assertAlmostEqual(float(np.linalg.norm([300.0, 400.0, 0.0] - result)), 400.0)

    def test_invalid_speed_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_speed"):
            rd.step_toward_destination([0, 0, 0], [1, 0, 0], max_speed=0)


class ValidationTests(unittest.TestCase):
    def test_frozen_evaluation_builds_all_predictions_before_holdout_truth(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for world in ("0001", "0002", "0008", "0009"):
                (directory / f"{world}_truth.txt").write_text(
                    "StarSystem{loc=(0.0, 0.0, 0.0), nNeigh=1, name='StarID_00001'}\n"
                    "StarSystem{loc=(10.0, 0.0, 0.0), nNeigh=1, name='StarID_00002'}\n"
                    "RebelID_00001, Rebel, RebelType, ShipID_00001\n"
                    "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                    "MOVE 2 ShipID_00001 (0.0, 0.0, 0.0) True\n",
                    encoding="utf-8",
                )
            for world in ("0008", "0009"):
                (directory / f"{world}_public.txt").write_text(
                    "t=1, LOC, Rebel, (0, 0, 0)\n", encoding="utf-8"
                )
            reads = []

            def read_truth(path):
                reads.append(path.name)
                return rd.parse_truth_data(path)

            def read_public(path):
                reads.append(path.name)
                return rd.parse_public_data(path)

            with (
                patch("rebel_decode.diagnostics.frozen_evaluation.DEVELOPMENT_WORLDS", ("0001", "0002")),
                patch("rebel_decode.diagnostics.frozen_evaluation.EVALUATION_WORLDS", ("0008", "0009")),
                patch("rebel_decode.diagnostics.frozen_evaluation.FROZEN_MAX_TIME", 2),
                patch("rebel_decode.diagnostics.frozen_evaluation.parse_truth_data", side_effect=read_truth),
                patch("rebel_decode.diagnostics.frozen_evaluation.parse_public_data", side_effect=read_public),
                patch("rebel_decode.diagnostics.frozen_evaluation.CotLocNearbyNea", wraps=CotLocNearbyNea) as predictor,
            ):
                results = evaluate_frozen_worlds(directory)

        self.assertEqual(reads, [
            "0001_truth.txt", "0002_truth.txt", "0008_public.txt", "0009_public.txt",
            "0008_truth.txt", "0009_truth.txt",
        ])
        self.assertEqual(predictor.call_args.kwargs["loc_method"], "cot_group_carry_forward")
        self.assertEqual(predictor.call_args.kwargs["max_time_gap"], 3)
        self.assertEqual(predictor.call_args.kwargs["nea_fraction"], 0.25)
        self.assertEqual(results["world"].tolist(), ["0008", "0009"])
        self.assertTrue(np.allclose(results["coverage"], 1.0))
        self.assertTrue(np.allclose(results["mean_position_error"], 0.0))
        self.assertTrue(np.allclose(results["score"], 2 * 1000 / ((2 * np.pi) ** 1.5 * 0.5 ** 3)))

    def test_nearby_nea_can_use_carry_forward_without_changing_default(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=2, LOC, B, (0, 0, 0)\n"
                "t=4, LOC, B, (20, 0, 0)\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        prior = (1.0, 0.5)
        carry = CotLocNearbyNea(prior, loc_method="cot_group_carry_forward").predict(public, max_time=5)
        default = CotLocNearbyNea(prior).predict(public, max_time=5)
        self.assertEqual(carry.loc[carry["name"] == "A", "t"].tolist(), [2, 3, 4, 5])
        self.assertEqual(carry.loc[(carry["name"] == "A") & (carry["t"] == 3), "x"].iloc[0], 0)
        self.assertEqual(default.loc[(default["name"] == "A") & (default["t"] == 3), "x"].iloc[0], 10)
        with self.assertRaisesRegex(ValueError, "COT-group"):
            CotLocNearbyNea(prior, loc_method="loc_carry_forward").predict(public, max_time=5)

    def test_nearest_cot_loc_uses_nearest_report_and_later_tie(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=2, LOC, B, (0, 0, 0)\n"
                "t=4, LOC, B, (20, 0, 0)\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        result = CotLocNearest().predict(public, max_time=5)
        self.assertEqual(result.loc[result["name"] == "A", "x"].tolist(), [0, 0, 20, 20, 20])
        self.assertTrue(result["uncertainty"].isna().all())

    def test_nearby_comparison_counts_changed_nea_events(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for world in ("0001", "0002"):
                (directory / f"{world}_public.txt").write_text(
                    "t=1, COT, A, B\n"
                    "t=1, COT, A, C\n"
                    "t=1, LOC, B, (0, 0, 0)\n"
                    "t=3, LOC, B, (50, 0, 0)\n"
                    "t=2, NEA, C, StarID_00100\n"
                    "t=3, NEA, C, StarID_00101\n",
                    encoding="utf-8",
                )
                (directory / f"{world}_truth.txt").write_text(
                    "StarSystem{loc=(0.0, 0.0, 0.0), nNeigh=1, name='StarID_00100'}\n"
                    "StarSystem{loc=(10.0, 0.0, 0.0), nNeigh=1, name='StarID_00101'}\n"
                    "RebelID_00001, A, RebelType, ShipID_00001\n"
                    "RebelID_00002, B, RebelType, ShipID_00001\n"
                    "RebelID_00003, C, RebelType, ShipID_00001\n"
                    "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                    "MOVE 2 ShipID_00001 (25.0, 0.0, 0.0) True\n"
                    "MOVE 3 ShipID_00001 (50.0, 0.0, 0.0) True\n",
                    encoding="utf-8",
                )
            results = compare_nearby_models(directory, worlds=("0001", "0002"), max_time=3)

        nearby = results.loc[results["model"] == "nearby_nea"]
        self.assertEqual(nearby["nea_events"].tolist(), [2, 2])
        self.assertEqual(nearby["nea_events_changed_or_added"].tolist(), [2, 2])

    def test_nearby_comparison_fits_only_other_development_worlds(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for world, offset in (("0001", 0), ("0002", 100)):
                (directory / f"{world}_public.txt").write_text(
                    f"t=1, LOC, Rebel, ({offset}, 0, 0)\n", encoding="utf-8"
                )
                (directory / f"{world}_truth.txt").write_text(
                    f"StarSystem{{loc=({offset}.0, 0.0, 0.0), nNeigh=1, name='StarID_00001'}}\n"
                    f"StarSystem{{loc=({offset + 1}.0, 0.0, 0.0), nNeigh=1, name='StarID_00002'}}\n"
                    "RebelID_00001, Rebel, RebelType, ShipID_00001\n"
                    f"MOVE 1 ShipID_00001 ({offset}.0, 0.0, 0.0) True\n",
                    encoding="utf-8",
                )
            with patch(
                "rebel_decode.diagnostics.nea_smoother.fit_star_id_proximity",
                wraps=fit_star_id_proximity,
            ) as fit:
                results = compare_nearby_models(directory, worlds=("0001", "0002"), max_time=1)

        self.assertEqual(len(results), 6)
        self.assertTrue((results["nea_events"] == 0).all())
        self.assertTrue((results["nea_events_changed_or_added"] == 0).all())
        self.assertEqual(fit.call_count, 2)
        self.assertEqual(fit.call_args_list[0].args[0][0]["x"].iloc[0], 100.0)
        self.assertEqual(fit.call_args_list[1].args[0][0]["x"].iloc[0], 0.0)
        with self.assertRaisesRegex(ValueError, "Only development"):
            compare_nearby_models(Path("unused"), worlds=("0001", "0008"))

    def test_nearby_nea_predictor_uses_fitted_prior_and_blends_group(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, COT, A, C\n"
                "t=1, LOC, B, (0, 0, 0)\n"
                "t=2, NEA, C, StarID_00100\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        regions = pd.DataFrame([{
            "component_id": 0, "messenger": "C", "t": 2,
            "closestStar": "StarID_00100", "x": 40.0, "y": 0.0,
            "z": 0.0, "weight": 1.0,
        }])
        with patch("rebel_decode.predictors.predict_nearby_nea_regions", return_value=regions) as predict:
            result = CotLocNearbyNea((1.0, 0.5)).predict(public, max_time=3)
        predict.assert_called_once_with(public, (1.0, 0.5), max_time=3, max_time_gap=3)
        for name in ("A", "B", "C"):
            self.assertEqual(result.loc[(result["name"] == name) & (result["t"] == 2), "x"].iloc[0], 10.0)
        self.assertTrue(result["uncertainty"].isna().all())

    def test_nearby_nea_regions_use_other_same_group_events_not_target(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, COT, A, C\n"
                "t=4, LOC, B, (40, 0, 0)\n"
                "t=5, NEA, C, StarID_00100\n"
                "t=10, NEA, C, StarID_00101\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        regions = predict_nearby_nea_regions(
            public, (1.0, 0.5), max_time=10, max_time_gap=1
        )
        self.assertEqual(regions["t"].tolist(), [10])
        self.assertEqual(regions["anchor_t"].tolist(), [5])
        self.assertEqual(regions["loc_t"].tolist(), [4])
        self.assertEqual(regions["time_gap"].tolist(), [1])
        self.assertEqual(regions["id_gap"].tolist(), [1])
        self.assertEqual(regions["weight"].tolist(), [1.0])

    def test_nearby_nea_excludes_target_time_loc_as_same_group_anchor(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, COT, A, C\n"
                "t=5, LOC, B, (40, 0, 0)\n"
                "t=4, NEA, C, StarID_00100\n"
                "t=5, NEA, C, StarID_00101\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        regions = predict_nearby_nea_regions(
            public, (1.0, 0.5), max_time=5, max_time_gap=1
        )
        self.assertNotIn(5, regions["t"].tolist())

    def test_star_id_proximity_learns_only_relative_separation(self):
        catalog = pd.DataFrame([
            {"id": "StarID_00001", "x": 0.0, "y": 0.0, "z": 0.0},
            {"id": "StarID_00002", "x": 10.0, "y": 0.0, "z": 0.0},
            {"id": "StarID_00003", "x": 200.0, "y": 0.0, "z": 0.0},
        ])
        prior = fit_star_id_proximity([catalog], max_id_gap=2, near_distance=50)
        shifted = catalog.assign(x=catalog["x"] + 1000)
        self.assertEqual(prior, fit_star_id_proximity([shifted], max_id_gap=2, near_distance=50))
        self.assertEqual(prior[0], 1.0)
        self.assertEqual(prior[1], 0.5)
        self.assertAlmostEqual(prior[2], 1 / 3)

    def test_nearby_nea_anchors_use_nearest_loc_from_same_cot_group(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, COT, A, C\n"
                "t=4, LOC, B, (40, 0, 0)\n"
                "t=6, LOC, B, (60, 0, 0)\n"
                "t=5, NEA, C, StarID_00100\n"
                "t=10, NEA, C, StarID_00101\n"
                "t=5, LOC, D, (999, 0, 0)\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        anchors = collect_nearby_nea_anchors(public, max_time=10, max_time_gap=1)
        self.assertEqual(len(anchors), 1)
        self.assertEqual(anchors.iloc[0]["t"], 5)
        self.assertEqual(anchors.iloc[0]["loc_t"], 4)
        self.assertEqual(anchors.iloc[0]["time_gap"], 1)
        self.assertEqual(anchors.iloc[0]["x"], 40.0)

    def test_predictors_apply_nea_only_at_supported_group_events(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, COT, A, C\n"
                "t=1, LOC, B, (0, 0, 0)\n"
                "t=2, NEA, C, StarID_00100\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        region = pd.DataFrame([{
            "component_id": 0, "messenger": "C", "t": 2,
            "closestStar": "StarID_00100", "x": 40.0, "y": 0.0,
            "z": 0.0, "weight": 1.0,
        }])
        baseline = CotLocInterpolation().predict(public, max_time=3)
        with patch("rebel_decode.predictors.predict_nea_regions", return_value=region):
            combined = CotLocNeaRegions().predict(public, max_time=3)

        self.assertEqual(baseline.loc[baseline["name"] == "B", "x"].tolist(), [0.0] * 3)
        for name in ("A", "B", "C"):
            track = combined.loc[combined["name"] == name].sort_values("t")
            self.assertEqual(track["x"].tolist(), [0.0, 10.0, 0.0])
            self.assertTrue(track["uncertainty"].isna().all())

    def test_nea_predictor_falls_back_when_regions_absent(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text("t=1, LOC, B, (0, 0, 0)\n", encoding="utf-8")
            public = rd.parse_public_data(public_path)
        pd.testing.assert_frame_equal(
            CotLocNeaRegions().predict(public, max_time=2),
            CotLocInterpolation().predict(public, max_time=2),
        )

    def test_nea_predictor_does_not_fill_unsupported_times(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=2, NEA, B, StarID_00100\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
        region = pd.DataFrame([{
            "component_id": 0, "messenger": "B", "t": 2,
            "closestStar": "StarID_00100", "x": 40.0, "y": 0.0,
            "z": 0.0, "weight": 1.0,
        }])
        with patch("rebel_decode.predictors.predict_nea_regions", return_value=region):
            predictions = CotLocNeaRegions().predict(public, max_time=3)
        self.assertEqual(set(predictions["name"]), {"A", "B"})
        self.assertEqual(predictions["t"].tolist(), [2, 2])
        self.assertTrue(predictions["uncertainty"].isna().all())

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_nearby_prior_excludes_world_0001(self):
        from rebel_decode.plotting import main

        with (
            patch("sys.argv", ["plotting", "--compare-nearby"]),
            patch("rebel_decode.plotting.find_data_dir", return_value=Path("fixture")),
            patch("rebel_decode.plotting.parse_truth_data", side_effect=lambda path: SimpleNamespace(stars=path.name)),
            patch("rebel_decode.plotting.parse_public_data", return_value=object()),
            patch("rebel_decode.plotting.fit_star_id_proximity", return_value=(1.0, 0.5)) as fit,
            patch("rebel_decode.plotting.plot_world", return_value=MagicMock()) as plot,
            patch.object(Path, "mkdir"),
        ):
            main()

        fit.assert_called_once_with([f"{world:04d}_truth.txt" for world in range(2, 8)])
        nearby = plot.call_args.args[2]["LOC + COT + nearby NEA (experimental)"]
        self.assertEqual(nearby.id_proximity, (1.0, 0.5))

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_stars_includes_entire_truth_catalog(self):
        from rebel_decode.plotting import plot_stars

        with tempfile.TemporaryDirectory() as temporary_directory:
            truth_path = Path(temporary_directory) / "truth.txt"
            truth_path.write_text(
                "StarSystem{loc=(1.0, 2.0, 3.0), nNeigh=4, name='StarID_00001'}\n"
                "StarSystem{loc=(4.0, 5.0, 6.0), nNeigh=0, name='StarID_00002'}\n",
                encoding="utf-8",
            )
            truth = rd.parse_truth_data(truth_path)

        figure = plot_stars(truth)
        self.assertEqual(len(figure.data), 1)
        self.assertEqual(list(figure.data[0].x), [1.0, 4.0])
        self.assertEqual(list(figure.data[0].customdata[:, 0]), ["StarID_00001", "StarID_00002"])
        self.assertIn("2 stars", figure.layout.title.text)

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_world_uses_public_predictors_and_shows_truth(self):
        from rebel_decode.plotting import plot_world

        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            truth_path = Path(temporary_directory) / "truth.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, LOC, B, (0, 0, 0)\n",
                encoding="utf-8",
            )
            truth_path.write_text(
                "RebelID_00001, A, RebelType, ShipID_00001\n"
                "RebelID_00002, B, RebelType, ShipID_00001\n"
                "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                "MOVE 2 ShipID_00001 (10.0, 0.0, 0.0) True\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
            truth = rd.parse_truth_data(truth_path)
        predictor = CotLocInterpolation()
        with patch.object(CotLocInterpolation, "predict", wraps=predictor.predict) as predict:
            figure = plot_world(public, truth, {"baseline": predictor}, max_time=2)
        predict.assert_called_once_with(public, max_time=2)
        self.assertEqual(len(figure.data), 2)
        self.assertIn("truth", figure.data[0].name)
        self.assertIn("baseline", figure.data[1].name)
        self.assertEqual(list(figure.data[0].x), [0.0, 10.0])
        self.assertEqual(list(figure.data[1].x), [0.0, 0.0])

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_world_selector_shows_one_ship_at_a_time(self):
        from rebel_decode.plotting import plot_world

        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            truth_path = Path(temporary_directory) / "truth.txt"
            public_path.write_text(
                "t=1, LOC, A, (0, 0, 0)\n"
                "t=1, LOC, B, (10, 0, 0)\n",
                encoding="utf-8",
            )
            truth_path.write_text(
                "StarSystem{loc=(1.0, 2.0, 3.0), nNeigh=4, name='StarID_00001'}\n"
                "RebelID_00001, A, RebelType, ShipID_00001\n"
                "RebelID_00002, B, RebelType, ShipID_00002\n"
                "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                "MOVE 1 ShipID_00002 (10.0, 0.0, 0.0) True\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
            truth = rd.parse_truth_data(truth_path)

        figure = plot_world(public, truth, {"baseline": CotLocInterpolation()}, max_time=1)
        buttons = figure.layout.updatemenus[0].buttons
        self.assertEqual([button.label for button in buttons], ["ShipID_00001", "ShipID_00002"])
        for ship_id, button in zip(("ShipID_00001", "ShipID_00002"), buttons):
            visible = button.args[0]["visible"]
            self.assertEqual(len(visible), len(figure.data))
            self.assertEqual(visible[-1], "legendonly")
            for trace, is_visible in zip(figure.data, visible):
                if is_visible is True:
                    self.assertIn(ship_id, trace.name)
        self.assertEqual([trace.visible for trace in figure.data], list(buttons[0].args[0]["visible"]))

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_world_time_slider_limits_and_restores_tracks(self):
        from rebel_decode.plotting import plot_world

        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            truth_path = Path(temporary_directory) / "truth.txt"
            public_path.write_text("t=1, LOC, A, (0, 0, 0)\n", encoding="utf-8")
            truth_path.write_text(
                "RebelID_00001, A, RebelType, ShipID_00001\n"
                "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                "MOVE 101 ShipID_00001 (10.0, 0.0, 0.0) True\n"
                "MOVE 201 ShipID_00001 (20.0, 0.0, 0.0) True\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
            truth = rd.parse_truth_data(truth_path)

        figure = plot_world(public, truth, {"baseline": CotLocInterpolation()}, max_time=201)
        steps = figure.layout.sliders[0].steps
        self.assertEqual([step.label for step in steps], ["1-100", "101-200", "201-201", "All"])
        self.assertEqual(list(figure.data[0].customdata), [1])
        self.assertEqual(list(steps[1].args[0]["customdata"][0]), [101])
        self.assertEqual(list(steps[-1].args[0]["customdata"][0]), [1, 101, 201])
        self.assertEqual(list(steps[1].args[1]), [0, 1])

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_nea_anchors_follow_target_ship_and_time(self):
        from rebel_decode.plotting import plot_world

        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            truth_path = Path(temporary_directory) / "truth.txt"
            public_path.write_text(
                "t=1, COT, B, A\n"
                "t=101, NEA, A, StarID_00100\n"
                "t=1, NEA, Z, StarID_00200\n",
                encoding="utf-8",
            )
            truth_path.write_text(
                "RebelID_00001, A, RebelType, ShipID_00001\n"
                "RebelID_00002, B, RebelType, ShipID_00001\n"
                "RebelID_00003, Z, RebelType, ShipID_00002\n"
                "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                "MOVE 101 ShipID_00001 (1.0, 0.0, 0.0) True\n"
                "MOVE 1 ShipID_00002 (10.0, 0.0, 0.0) True\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
            truth = rd.parse_truth_data(truth_path)
        anchors = pd.DataFrame([
            {"component_id": 0, "messenger": "A", "t": 101, "closestStar": "StarID_00100",
             "anchor_component_id": 1, "anchor_star": "StarID_00101", "id_gap": 1,
             "x": 42.0, "y": 1.0, "z": 2.0, "weight": 1.0},
            {"component_id": 1, "messenger": "Z", "t": 1, "closestStar": "StarID_00200",
             "anchor_component_id": 0, "anchor_star": "StarID_00201", "id_gap": 1,
             "x": 84.0, "y": 1.0, "z": 2.0, "weight": 1.0},
        ])
        with patch("rebel_decode.plotting.predict_nea_regions", return_value=anchors), \
             patch("rebel_decode.predictors.predict_nea_regions", return_value=anchors.copy()):
            figure = plot_world(public, truth, {"NEA": CotLocNeaRegions()}, max_time=101)

        anchor_indices = [index for index, trace in enumerate(figure.data)
                          if trace.name == "NEA anchors (LOC-derived)"]
        self.assertEqual(len(anchor_indices), 2)
        first, second = anchor_indices
        self.assertTrue(figure.layout.updatemenus[0].buttons[0].args[0]["visible"][first])
        self.assertFalse(figure.layout.updatemenus[0].buttons[0].args[0]["visible"][second])
        self.assertEqual(len(figure.data[first].x), 0)
        step = figure.layout.sliders[0].steps[1]
        self.assertEqual(list(step.args[0]["x"][list(step.args[1]).index(first)]), [42.0])
        self.assertIn("not star coordinate", figure.data[first].hovertemplate)

    @unittest.skipUnless(find_spec("plotly"), "plotly extra is not installed")
    def test_plot_nearby_anchors_are_optional_and_time_filtered(self):
        from rebel_decode.plotting import plot_world

        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            truth_path = Path(temporary_directory) / "truth.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=101, NEA, B, StarID_00100\n"
                "t=1, LOC, Z, (10, 0, 0)\n",
                encoding="utf-8",
            )
            truth_path.write_text(
                "RebelID_00001, A, RebelType, ShipID_00001\n"
                "RebelID_00002, B, RebelType, ShipID_00001\n"
                "RebelID_00003, Z, RebelType, ShipID_00002\n"
                "MOVE 1 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                "MOVE 101 ShipID_00001 (1.0, 0.0, 0.0) True\n"
                "MOVE 1 ShipID_00002 (10.0, 0.0, 0.0) True\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)
            truth = rd.parse_truth_data(truth_path)
        anchors = pd.DataFrame([{
            "component_id": 0, "messenger": "B", "t": 101, "closestStar": "StarID_00100",
            "anchor_component_id": 1, "anchor_t": 10, "loc_t": 11, "time_gap": 1,
            "anchor_star": "StarID_00101", "id_gap": 1,
            "x": 42.0, "y": 1.0, "z": 2.0, "weight": 1.0,
        }])
        with (
            patch("rebel_decode.plotting.predict_nearby_nea_regions", return_value=anchors),
            patch("rebel_decode.predictors.predict_nearby_nea_regions", return_value=anchors),
        ):
            figure = plot_world(public, truth, {"nearby": CotLocNearbyNea((1.0, 0.5))}, max_time=101)

        index = next(index for index, trace in enumerate(figure.data)
                     if trace.name == "Nearby NEA anchors (optional)")
        self.assertEqual(figure.data[index].visible, "legendonly")
        self.assertFalse(figure.layout.updatemenus[0].buttons[1].args[0]["visible"][index])
        step = figure.layout.sliders[0].steps[1]
        self.assertEqual(list(step.args[0]["x"][list(step.args[1]).index(index)]), [42.0])
        self.assertIn("Source LOC t=", figure.data[index].hovertemplate)

    def test_loc_baselines_have_defined_edge_behavior(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=2, LOC, Rolf, (0.0, 0.0, 0.0)\n"
                "t=4, LOC, Rolf, (20.0, 0.0, 0.0)\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)

        carry_forward = make_loc_predictions(public, "carry_forward", max_time=5)
        interpolation = make_loc_predictions(public, "linear_interpolation", max_time=5)

        self.assertEqual(carry_forward["t"].tolist(), [2, 3, 4, 5])
        self.assertEqual(interpolation["t"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(interpolation.loc[interpolation["t"] == 3, "x"].iloc[0], 10.0)
        self.assertEqual(interpolation.loc[interpolation["t"] == 1, "x"].iloc[0], 0.0)
        self.assertTrue(interpolation["uncertainty"].isna().all())

    def test_cot_group_transfers_loc_track_to_linked_passenger(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, Rolf, Mira\n"
                "t=2, LOC, Mira, (0.0, 0.0, 0.0)\n"
                "t=4, LOC, Mira, (20.0, 0.0, 0.0)\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)

        individual = make_loc_predictions(public, "loc_carry_forward", max_time=4)
        grouped = make_loc_predictions(public, "cot_group_carry_forward", max_time=4)

        self.assertEqual(set(individual["name"]), {"Mira"})
        self.assertEqual(set(grouped["name"]), {"Mira", "Rolf"})
        self.assertEqual(
            grouped.loc[(grouped["name"] == "Rolf") & (grouped["t"] == 3), "x"].iloc[0],
            0.0,
        )

    def test_cot_group_interpolation_smooths_with_full_timeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, Rolf, Mira\n"
                "t=2, LOC, Mira, (0.0, 0.0, 0.0)\n"
                "t=4, LOC, Mira, (20.0, 0.0, 0.0)\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)

        predictions = make_loc_predictions(
            public,
            "cot_group_linear_interpolation",
            max_time=5,
        )
        rolf = predictions.loc[predictions["name"] == "Rolf"].set_index("t")

        self.assertEqual(rolf.index.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(rolf.loc[1, "x"], 0.0)
        self.assertEqual(rolf.loc[3, "x"], 10.0)
        self.assertEqual(rolf.loc[5, "x"], 20.0)

    def test_nea_region_sample_uses_cot_group_loc_position(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, Rolf, Mira\n"
                "t=1, COT, Rolf, Nia\n"
                "t=2, LOC, Mira, (0.0, 0.0, 0.0)\n"
                "t=4, LOC, Mira, (20.0, 0.0, 0.0)\n"
                "t=3, NEA, Nia, StarID_00001\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)

        samples = collect_nea_region_samples(public, max_time=5)

        self.assertEqual(len(samples), 1)
        sample = samples.iloc[0]
        self.assertEqual(sample["closestStar"], "StarID_00001")
        self.assertEqual(sample["component_members"], "Mira, Nia, Rolf")
        self.assertEqual(sample["x"], 10.0)
        self.assertTrue(sample["has_loc_track"])
        self.assertFalse(sample["has_same_time_loc"])

    def test_nea_region_weights_exclude_own_component_and_decay_with_gap(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=2, LOC, B, (999, 0, 0)\n"
                "t=2, NEA, C, StarID_00100\n"
                "t=1, COT, A, C\n"
                "t=1, COT, D, E\n"
                "t=2, LOC, E, (10, 0, 0)\n"
                "t=1, COT, D, F\n"
                "t=2, NEA, F, StarID_00101\n"
                "t=1, COT, G, H\n"
                "t=2, LOC, H, (20, 0, 0)\n"
                "t=1, COT, G, I\n"
                "t=2, NEA, I, StarID_00103\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)

        regions = predict_nea_regions(public, max_time=2)
        target = regions.loc[regions["messenger"] == "C"].sort_values("id_gap")
        self.assertEqual(target["id_gap"].tolist(), [1, 3])
        self.assertEqual(target["x"].tolist(), [10.0, 20.0])
        self.assertGreater(target["weight"].iloc[0], target["weight"].iloc[1])
        self.assertAlmostEqual(target["weight"].sum(), 1.0)
        self.assertTrue((target["component_id"] != target["anchor_component_id"]).all())

    def test_nea_region_rejects_nonfinite_scale(self):
        with self.assertRaisesRegex(ValueError, "id_scale"):
            predict_nea_regions(None, id_scale=float("inf"))

    def test_nea_region_small_scale_and_time_bounds(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text(
                "t=1, COT, C, B\n"
                "t=1, COT, C, A\n"
                "t=1, LOC, B, (10, 0, 0)\n"
                "t=1, NEA, A, StarID_00101\n"
                "t=1, NEA, Z, StarID_00100\n"
                "t=2, NEA, Z, StarID_00100\n",
                encoding="utf-8",
            )
            public = rd.parse_public_data(public_path)

        regions = predict_nea_regions(public, max_time=1, id_scale=0.001)
        self.assertEqual(regions["t"].tolist(), [1])
        self.assertTrue(np.isfinite(regions["weight"]).all())
        self.assertEqual(regions["weight"].iloc[0], 1.0)

    def test_nea_regions_without_anchors_are_empty(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            public_path.write_text("t=1, NEA, Nia, StarID_00100\n", encoding="utf-8")
            public = rd.parse_public_data(public_path)
        self.assertTrue(predict_nea_regions(public, max_time=1).empty)

    def test_nea_region_evaluation_compares_same_event_to_truth(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            public_path = Path(temporary_directory) / "public.txt"
            truth_path = Path(temporary_directory) / "truth.txt"
            public_path.write_text(
                "t=1, COT, A, B\n"
                "t=1, COT, A, C\n"
                "t=2, LOC, B, (100, 0, 0)\n"
                "t=2, NEA, C, StarID_00100\n"
                "t=1, COT, D, E\n"
                "t=1, COT, D, F\n"
                "t=2, LOC, E, (10, 0, 0)\n"
                "t=2, NEA, F, StarID_00101\n",
                encoding="utf-8",
            )
            truth_path.write_text(
                "RebelID_00001, C, RebelType, ShipID_00001\n"
                "RebelID_00002, F, RebelType, ShipID_00002\n"
                "MOVE 2 ShipID_00001 (0.0, 0.0, 0.0) True\n"
                "MOVE 2 ShipID_00002 (10.0, 0.0, 0.0) True\n",
                encoding="utf-8",
            )
            result = evaluate_nea_regions(
                rd.parse_public_data(public_path), rd.parse_truth_data(truth_path), max_time=2
            )

        self.assertEqual(result["covered_events"], 2)
        self.assertEqual(result["paired_events"], 2)
        self.assertEqual(result["region_mean_error"], 50.0)
        self.assertEqual(result["paired_loc_mean_error"], 50.0)
        self.assertEqual(result["paired_region_win_fraction"], 0.5)

    def test_validation_does_not_read_held_out_worlds_by_default(self):
        fake_row = {
            "world": "0001",
            "baseline": "loc_carry_forward",
            "uncertainty": 1.0,
            "score": 1.0,
            "score_per_prediction": 1.0,
            "predictions": 1,
            "expected_rows": 1,
            "coverage": 1.0,
            "predicted_rebels": 1,
            "truth_rebels": 1,
            "mean_position_error": 0.0,
            "rmse_position_error": 0.0,
            "mean_squared_standardized_error": 0.0,
            "coverage_68_3d": 1.0,
            "coverage_95_3d": 1.0,
        }
        with patch(
            "rebel_decode.diagnostics.validation._evaluate_world",
            return_value=[fake_row],
        ) as evaluate_world:
            results = run_loc_baseline_validation(
                Path("unused"),
                development_worlds=("0001",),
                uncertainty_grid=(1.0,),
            )

        evaluate_world.assert_called_once_with(Path("unused"), "0001", (1.0,))
        self.assertTrue(results["held_out_scores"].empty)
        self.assertIn("rmse_position_error", results["development_scores"])

    def test_development_and_holdout_worlds_cannot_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_loc_baseline_validation(
                Path("unused"),
                development_worlds=("0001",),
                held_out_worlds=("0001",),
            )

if __name__ == "__main__":
    unittest.main()