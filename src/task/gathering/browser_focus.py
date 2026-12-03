"""Prepare keyboard input for a cloud gathering task without clicking the game."""

from ok.device.interaction_methods.browser import BrowserInteraction


def focus_cloud_game_video(task) -> bool:
    """Focus the visible game video after the caller has verified the world HUD.

    Return False for other devices/backends. Cloud input must have an explicit
    focus confirmation, since BrowserCaptureMethod can swallow async failures.
    Call before holding input keys: refreshing focus releases the SDK's held keys.
    """
    interaction = task.executor.interaction
    if not isinstance(interaction, BrowserInteraction) or not task.is_browser():
        return False

    capture = interaction.capture
    width, height = capture.width, capture.height

    async def focus_video():
        try:
            video, largest_area = None, 0
            for candidate in await capture.page.query_selector_all('video'):
                if not await candidate.is_visible():
                    continue
                box = await candidate.bounding_box()
                if box is None:
                    continue
                visible_width = max(0, min(width, box['x'] + box['width']) - max(0, box['x']))
                visible_height = max(0, min(height, box['y'] + box['height']) - max(0, box['y']))
                area = visible_width * visible_height
                if area > largest_area:
                    video, largest_area = candidate, area
            if video is None:
                raise RuntimeError('No visible cloud game video in the captured viewport')
            # Mouseleave disables SDK input even while the video stays active.
            await video.evaluate('(video) => video.blur()')
            await video.focus()
            if not await video.evaluate('(video) => document.activeElement === video'):
                raise RuntimeError('The cloud game video did not receive keyboard focus')
            return True
        except Exception as error:
            # Return errors across run_in_loop instead of letting it discard them.
            return error

    operation = focus_video()
    try:
        result = capture.run_in_loop(operation)
    except Exception as error:
        raise RuntimeError(f'Could not focus the cloud game video: {error}') from error
    finally:
        # A stopped capture loop returns None without consuming the coroutine.
        operation.close()
    if isinstance(result, Exception):
        raise RuntimeError(f'Could not focus the cloud game video: {result}') from result
    if result is not True:
        raise RuntimeError('Could not confirm cloud game video focus; inspect the Playwright log')
    return True
