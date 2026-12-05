import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduce import verify_files
from reproduction.verify_missing import binomial_scan, table_one


class ReproductionTests(unittest.TestCase):
    def test_table_one_recomputes_all_three_published_rows(self):
        actual = [row["rounded"] for row in table_one()]
        self.assertEqual(actual, [
            [0.531250, 0.625000, 0.625000, 0.625000],
            [0.529157, 0.625000, 0.640625, 0.687500],
            [0.524887, 0.625000, 0.657726, 0.775888],
        ])

    def test_binomial_scan_reproduces_optimized_receiver_minima(self):
        result = binomial_scan(0.6355959794361886)
        self.assertEqual([row["first_n"] for row in result], [49_487, 106_566])
        self.assertEqual([row["critical"] for row in result], [31_317, 67_532])
        self.assertTrue(all(row["power"] >= 0.9 for row in result))

    def test_scan_reports_unreached_power_at_small_limit(self):
        self.assertEqual([row["first_n"] for row in binomial_scan(0.6355959794361886, 1)],
                         [None, None])

    def test_scan_rejects_invalid_probability_or_limit(self):
        for success, limit in [(0.626305, 100), (1.01, 100), (float("nan"), 100), (.64, 0)]:
            with self.subTest(success=success, limit=limit), self.assertRaises(ValueError):
                binomial_scan(success, limit)

    def test_changed_or_missing_frozen_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reproduction").mkdir()
            data = root / "sample.bin"
            data.write_bytes(b"published bytes")
            manifest = {"sample.bin": hashlib.sha256(data.read_bytes()).hexdigest()}
            (root / "reproduction/checksums.json").write_text(json.dumps(manifest))
            self.assertEqual(verify_files(root), 1)
            data.write_bytes(b"changed bytes")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch: sample.bin"):
                verify_files(root)
            data.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_files(root)


if __name__ == "__main__":
    unittest.main()
