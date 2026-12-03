import unittest

from src.task.gathering import receipts


class TestGatheringReceipts(unittest.TestCase):
    def test_counts_explicit_chinese_receipts_with_ocr_spacing(self):
        self.assertEqual(5, receipts.count_scarletthorn([
            '红针晶簇×1', ' 红针晶簇 x1 ', '红 针 晶 簇 × 3',
            '紫晶簇×8', '植珀 x2', '红针晶簇',
        ]))

    def test_rejects_malformed_quantities_and_other_item_names(self):
        for text in ('红针晶簇×0', '红针晶簇×-1', '红针晶簇×1.5',
                     '红针晶簇×1O', '高级红针晶簇×1', '红针晶簇×1个'):
            with self.subTest(text=text):
                self.assertEqual(0, receipts.count_scarletthorn([text]))

    def test_accepts_one_ocr_text_or_multiple_lines(self):
        self.assertEqual(2, receipts.count_scarletthorn('红针晶簇 × 2'))
        self.assertEqual(3, receipts.count_scarletthorn('红针晶簇×1\n红针晶簇x2'))

    def test_persistent_toasts_only_contribute_highest_simultaneous_count(self):
        counter = receipts.ScarletthornReceipts()
        counter.start_window([])
        # Captured OCR sequence in logs/mining-red-node/texts.json.
        frames = [[], [], ['红针晶簇×1', '红针晶簇×1']]
        for frame in frames + frames[2:] * 3 + [['红针晶簇×1'], []]:
            counter.observe(frame)
        self.assertEqual(2, counter.finish_window())
        self.assertEqual(2, counter.total)

    def test_next_window_requires_current_old_toasts_to_be_clear(self):
        counter = receipts.ScarletthornReceipts()
        counter.start_window([])
        counter.observe(['红针晶簇×1', '红针晶簇×1'])
        counter.finish_window()
        with self.assertRaises(RuntimeError):
            counter.start_window(['红针晶簇×1'])
        self.assertEqual(2, counter.total)
        counter.start_window(['紫晶簇×1'])
        counter.observe(['红针晶簇×1'])
        self.assertEqual(1, counter.finish_window())
        self.assertEqual(3, counter.total)

    def test_clear_then_new_toast_in_same_window_is_not_added_twice(self):
        counter = receipts.ScarletthornReceipts()
        counter.start_window([])
        for frame in (['红针晶簇×1'], [], ['红针晶簇×1']):
            self.assertEqual(1, counter.observe(frame))
        self.assertEqual(1, counter.finish_window())

    def test_unreadable_old_quantity_cannot_confirm_toasts_are_clear(self):
        for text in ('红针晶簇', '红针晶簇×?', '红 针 晶 簇'):
            counter = receipts.ScarletthornReceipts()
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                counter.start_window([text])
        counter = receipts.ScarletthornReceipts()
        counter.start_window([])
        self.assertEqual(0, counter.finish_window())

    def test_window_boundaries_cannot_recount_or_discard_an_open_window(self):
        counter = receipts.ScarletthornReceipts()
        with self.assertRaises(RuntimeError):
            counter.observe(['红针晶簇×1'])
        with self.assertRaises(RuntimeError):
            counter.finish_window()
        counter.start_window([])
        counter.observe(['红针晶簇×1'])
        with self.assertRaises(RuntimeError):
            counter.start_window([])
        self.assertEqual(1, counter.finish_window())
        with self.assertRaises(RuntimeError):
            counter.finish_window()
        self.assertEqual(1, counter.total)

    def test_empty_window_finishes_with_zero_receipts(self):
        counter = receipts.ScarletthornReceipts()
        counter.start_window([])
        counter.observe(['紫晶簇×1'])
        self.assertEqual(0, counter.finish_window())
        self.assertEqual(0, counter.total)


if __name__ == '__main__':
    unittest.main()
