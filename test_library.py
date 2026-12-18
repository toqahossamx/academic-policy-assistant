import unittest
import tempfile
from unittest.mock import patch
from knowledge.api import Library


class TestLibrary(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            lib = Library(folder)
            with self.assertRaises(ValueError):
                lib.change("Deadline", "Exams", " ")
            lib.change("Deadline", "Exams", "Report missed exams within 3 days.")
            pid = lib.policies()[0]["policy_id"]
            with patch.object(lib.index, "put", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    lib.change("Deadline", "Exams", "5 days", pid, 1)
            self.assertIn("3 days", lib.search("missed exams")[0]["text"])
            lib.change(
                "Deadline", "Exams", "Report missed exams within 5 days.", pid, 1
            )
            with self.assertRaises(ValueError):
                lib.change("Deadline", "Exams", "6 days", pid, 1)
            hits = lib.search("missed exams")
            self.assertEqual(len(hits), 1)
            self.assertIn("5 days", hits[0]["text"])
            lib.change("", "", "", pid, 2, True)
            self.assertEqual(lib.search("missed exams"), [])
            lib.db.close()


if __name__ == "__main__":
    unittest.main()
