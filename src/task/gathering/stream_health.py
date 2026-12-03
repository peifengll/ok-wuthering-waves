"""Reject a stopped WebRTC frame cache before gathering actions."""

import asyncio
from math import ceil, isfinite
from time import monotonic

from ok import TaskDisabledException
from ok.device.interaction_methods.browser import BrowserInteraction


_FRAME_METADATA = """() => {
  const t = window.__okWebRtcTap;
  return t ? {source:t.source?.id, state:t.source?.readyState,
              muted:t.source?.muted, ended:t.ended,
              timestamp:t.latest?.timestamp} : null;
}"""


def ensure_cloud_frames_advance(task, timeout=3.5) -> bool:
    """Require one advancing pair, allowing low-FPS static inventory screens.

    The deadline is shared across reads, waits and source changes. A dynamic
    stream still returns after its first 0.1-second advancing observation.
    """
    interaction = task.executor.interaction
    if (not isinstance(interaction, BrowserInteraction) or not task.is_browser()
            or interaction.capture.capture_mode != 'webrtc'):
        return False
    if not isinstance(timeout, (int, float)) or not isfinite(timeout) or not 0 < timeout <= 5:
        raise ValueError('Frame freshness timeout must be greater than zero and at most 5 seconds')
    capture = interaction.capture
    previous = None
    attempts = ceil(timeout / 0.1) + 1
    deadline = monotonic() + timeout
    for index in range(attempts):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        async def read_metadata():
            try:
                return await asyncio.wait_for(capture.page.evaluate(_FRAME_METADATA), remaining)
            except Exception as error:
                return error

        operation = read_metadata()
        try:
            sample = capture.run_in_loop(operation)
        except TaskDisabledException:
            raise
        except Exception as error:
            raise RuntimeError('Could not read cloud frame metadata') from error
        finally:
            operation.close()
        if isinstance(sample, TaskDisabledException):
            raise sample
        if isinstance(sample, Exception):
            raise RuntimeError('Could not read cloud frame metadata') from sample
        if monotonic() >= deadline:
            raise RuntimeError('Cloud frame freshness check exceeded its time budget')
        if (not isinstance(sample, dict) or not sample.get('source')
                or sample.get('state') != 'live' or sample.get('ended') is not False
                or sample.get('muted') is not False):
            raise RuntimeError('Cloud video source is missing or inactive')
        timestamp = sample.get('timestamp')
        if not isinstance(timestamp, (int, float)) or not isfinite(timestamp):
            raise RuntimeError('Cloud video has no valid decoded frame timestamp')
        if previous is not None and previous['source'] == sample['source']:
            if timestamp > previous['timestamp']:
                return True
            if timestamp < previous['timestamp']:
                raise RuntimeError('Cloud frame timestamp moved backwards')
        previous = sample
        if index + 1 < attempts:
            task.sleep(min(0.1, max(0, deadline - monotonic())))
    raise RuntimeError('Cloud video frames did not advance; gathering stopped')
