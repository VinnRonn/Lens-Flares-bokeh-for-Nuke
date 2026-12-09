import unittest
from unittest.mock import Mock

import numpy as np

from validate_parity import ParityCase, check_case


class ParityValidationTests(unittest.TestCase):
    def run_fixture(self, *, change=0.0, incorrect=0.0, extra_read=False):
        source = np.full((2, 3, 3), 4, dtype=np.float32)
        renderer = Mock()
        calls = 0

        def gpu():
            nonlocal calls
            renderer.check("EnqueueWriteBuffer", None, None, None, None, source.nbytes)
            renderer.check("EnqueueReadBuffer", None, None, None, None, source.nbytes)
            if extra_read:
                renderer.check("EnqueueReadBuffer", None, None, None, None, source.nbytes)
            value = source + incorrect + change * calls
            calls += 1
            return value

        case = ParityCase("fixture", source.copy, gpu, (source.nbytes,))
        return check_case(renderer, case)[0]

    def test_correct_deterministic_chain_records_transfer_sizes(self):
        result = self.run_fixture()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["uploads_bytes"], [72])
        self.assertEqual(result["downloads_bytes"], [72])
        self.assertEqual(result["outputs"][0]["max_absolute_error"], 0)

    def test_numerical_mismatch_fails_validation(self):
        with self.assertRaises(AssertionError):
            self.run_fixture(incorrect=0.1)

    def test_nondeterministic_output_fails_validation(self):
        with self.assertRaises(AssertionError):
            self.run_fixture(change=0.1)

    def test_intermediate_readback_fails_validation(self):
        with self.assertRaises(AssertionError):
            self.run_fixture(extra_read=True)


if __name__ == "__main__":
    unittest.main()
