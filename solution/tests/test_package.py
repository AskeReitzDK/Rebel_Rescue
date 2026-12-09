"""Small format and API tests for the rebel_decode package."""

import tempfile
import unittest
from pathlib import Path

import rebel_decode as rd
from rebel_decode.diagnostics import find_data_dir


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

        self.assertEqual(result.prediction_count, 1)
        self.assertEqual(result.rebel_count, 1)
        self.assertEqual(result.overall_score, result.scores_by_rebel["Rolf"])
        self.assertGreater(result.overall_score, 0)


if __name__ == "__main__":
    unittest.main()