import unittest

from fundkit.lot_accounting import fifo_redeem


class TestFifoLotAccounting(unittest.TestCase):
    def test_partial_redemption_uses_oldest_lot_first(self):
        lots = [(10., 100.), (10., 300.)]
        remaining = fifo_redeem(lots, 5.)
        self.assertEqual(remaining, [(5., 50.), (10., 300.)])

    def test_redemption_crosses_into_next_lot(self):
        lots = [(10., 100.), (10., 300.)]
        remaining = fifo_redeem(lots, 12.)
        self.assertEqual(remaining, [(8., 240.)])

    def test_list_state_type_is_preserved(self):
        lots = [[10., 100.], [10., 300.]]
        remaining = fifo_redeem(lots, 5.)
        self.assertEqual(remaining, [[5., 50.], [10., 300.]])
        self.assertTrue(all(isinstance(x, list) for x in remaining))

    def test_non_finite_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            fifo_redeem([(10., 100.)], float("nan"))
        with self.assertRaises(ValueError):
            fifo_redeem([(float("nan"), 100.)], 1.)

    def test_over_redemption_fails_closed(self):
        with self.assertRaises(ValueError):
            fifo_redeem([(10., 100.)], 10.1)


if __name__ == "__main__":
    unittest.main()
