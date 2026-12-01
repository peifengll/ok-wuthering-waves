"""Count visible Scarletthorn loot receipts without recounting persistent toasts.

Pass OCR strings from the loot toast area, not inventory or quest text. A
window covers one mining attempt: its count is the maximum quantity visible
in one frame, so separate toasts that never overlap can be undercounted.
"""

from collections.abc import Iterable
import re


_RECEIPT = re.compile(r'红针晶簇[×xX]([1-9][0-9]*)')


def count_scarletthorn(texts: Iterable[str] | str) -> int:
    """Sum explicit Chinese item receipts in one OCR frame; ignore other text."""
    if isinstance(texts, str):
        texts = [texts]
    quantity = 0
    for text in texts:
        for line in text.splitlines():
            match = _RECEIPT.fullmatch(''.join(line.split()))
            if match:
                quantity += int(match.group(1))
    return quantity


class ScarletthornReceipts:
    """One active mining window, with an explicit clear-toast check to start."""

    def __init__(self):
        self._active = False
        self._peak = 0
        self._total = 0

    @property
    def total(self) -> int:
        """Confirmed receipts in finished windows only."""
        return self._total

    def start_window(self, clear_texts: Iterable[str] | str) -> None:
        """Start only after a fresh OCR frame shows no old Scarletthorn toast."""
        if self._active:
            raise RuntimeError('Finish the current mining window before starting another')
        if isinstance(clear_texts, str):
            clear_texts = [clear_texts]
        if any('红针晶簇' in ''.join(text.split()) for text in clear_texts):
            raise RuntimeError('Wait for old Scarletthorn toasts to clear')
        self._peak = 0
        self._active = True

    def observe(self, texts: Iterable[str] | str) -> int:
        """Return the active window's highest simultaneous receipt quantity."""
        if not self._active:
            raise RuntimeError('Start a mining window before observing receipts')
        self._peak = max(self._peak, count_scarletthorn(texts))
        return self._peak

    def finish_window(self) -> int:
        """Add this window once to total and return its confirmed quantity."""
        if not self._active:
            raise RuntimeError('No active mining window to finish')
        self._active = False
        self._total += self._peak
        return self._peak
