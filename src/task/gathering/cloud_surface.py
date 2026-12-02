"""Select and focus the visible official cloud-game surface without clicking."""

import asyncio
from math import isfinite

from ok.device.interaction_methods.browser import BrowserInteraction


async def get_game_surface(page):
    """Return one visible game ElementHandle whose center is not obscured.

    A visible video takes precedence. Canvas is accepted only when no video is
    visible, and only through the official sr-canvas.gmsdk-video-player selector.
    No focus, pointer movement or page activation is performed here.
    """
    visible = []
    for candidate in await page.query_selector_all('video'):
        if await candidate.is_visible():
            visible.append(candidate)
    if len(visible) > 1:
        raise RuntimeError('存在多个可见云游戏视频，无法唯一确认输入画面。')
    if not visible:
        for candidate in await page.query_selector_all('canvas#sr-canvas.gmsdk-video-player'):
            if await candidate.is_visible():
                visible.append(candidate)
    if len(visible) != 1:
        raise RuntimeError('未找到唯一可见的官方云游戏画面。')
    surface = visible[0]
    bounds = await surface.bounding_box()
    viewport = await page.evaluate('() => ({width: innerWidth, height: innerHeight})')
    if not isinstance(bounds, dict) or not isinstance(viewport, dict):
        raise RuntimeError('无法确认云游戏画面与窗口的几何范围。')
    values = [bounds.get(key) for key in ('x', 'y', 'width', 'height')]
    values += [viewport.get(key) for key in ('width', 'height')]
    if any(not isinstance(value, (int, float)) or not isfinite(value) for value in values):
        raise RuntimeError('云游戏画面的几何范围无效。')
    x, y, width, height, view_width, view_height = values
    if min(width, height, view_width, view_height) <= 0:
        raise RuntimeError('云游戏画面的几何范围无效。')
    visible_width = max(0, min(view_width, x + width) - max(0, x))
    visible_height = max(0, min(view_height, y + height) - max(0, y))
    if visible_width * visible_height < view_width * view_height * .9:
        raise RuntimeError('可见云游戏画面未覆盖窗口，已停止，避免聚焦其他视频。')
    if await surface.evaluate(
            '(surface) => document.elementFromPoint(innerWidth / 2, innerHeight / 2) === surface') is not True:
        raise RuntimeError('云游戏画面中心被其他界面遮挡，无法确认输入目标。')
    return surface


async def _focus_surface(page):
    surface = await get_game_surface(page)
    kind = await surface.evaluate('(surface) => surface.tagName')
    if kind not in ('VIDEO', 'CANVAS'):
        raise RuntimeError('云游戏画面类型无法确认。')
    # Refresh the SDK mouseleave gate even when the element is already active.
    await surface.evaluate('(surface) => surface.blur()')
    first_error = None
    try:
        await surface.focus()
    except Exception as error:
        if kind != 'CANVAS':
            raise
        first_error = error
    focused = await surface.evaluate('(surface) => document.activeElement === surface')
    if focused is not True and kind == 'CANVAS':
        # Canvas is not focusable by default. Only add a public tabindex when
        # normal focus failed, preserving an explicit author-supplied value.
        if not await surface.evaluate('(surface) => surface.hasAttribute("tabindex")'):
            await surface.evaluate('(surface) => surface.setAttribute("tabindex", "-1")')
        await surface.evaluate('(surface) => surface.blur()')
        await surface.focus()
        focused = await surface.evaluate('(surface) => document.activeElement === surface')
    if focused is not True:
        raise RuntimeError('未能确认云游戏画面获得输入焦点。') from first_error
    # Recheck hit testing after the asynchronous focus operations as well.
    if await surface.evaluate(
            '(surface) => document.elementFromPoint(innerWidth / 2, innerHeight / 2) === surface') is not True:
        raise RuntimeError('聚焦后云游戏画面中心被遮挡，已停止输入。')
    return True


def focus_game_surface(task) -> bool:
    """Prepare browser input at an action boundary, with no held keys.

    Non-browser devices return False without touching a page. Confirmation
    crosses run_in_loop explicitly because that API can swallow async errors.
    """
    interaction = task.executor.interaction
    if not isinstance(interaction, BrowserInteraction) or not task.is_browser():
        return False
    capture = interaction.capture

    async def focus():
        try:
            return await asyncio.wait_for(_focus_surface(capture.page), timeout=1)
        except Exception as error:
            return error

    operation = focus()
    try:
        result = capture.run_in_loop(operation)
    except Exception as error:
        raise RuntimeError('无法聚焦云游戏画面。') from error
    finally:
        operation.close()
    if isinstance(result, Exception):
        raise RuntimeError(f'无法聚焦云游戏画面：{result}') from result
    if result is not True:
        raise RuntimeError('未能取得云游戏画面的明确焦点确认。')
    return True
