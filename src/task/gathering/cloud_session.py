"""Reject cloud service UI even when its last decoded game frame stays cached."""

import asyncio

from ok.device.interaction_methods.browser import BrowserInteraction


def ensure_cloud_session_connected(task) -> bool:
    """Read visible DOM state without input, recovery, or exposing account text."""
    interaction = task.executor.interaction
    if not isinstance(interaction, BrowserInteraction) or not task.is_browser():
        return False
    capture = interaction.capture

    async def read_state():
        try:
            text = await asyncio.wait_for(capture.page.locator('body').inner_text(), 1.0)
            if not isinstance(text, str) or not text.strip():
                return 'unconfirmed'
            text = ''.join(text.split())
            if any(message in text for message in (
                    '云服务错误', '服务器断开', '长时间未进行操作')):
                return 'disconnected'
            if '进入游戏' in text and ('充值' in text or '首页' in text):
                return 'homepage'
            if any(message in text for message in (
                    '正在连接', '连接中', '正在加载', '加载中', '正在排队',
                    '排队中', '正在重连', '重连中', '正在启动游戏')):
                return 'not_ready'
            return 'connected'
        except Exception as error:
            # run_in_loop can otherwise swallow asynchronous exceptions.
            return error

    operation = read_state()
    try:
        state = capture.run_in_loop(operation)
    except Exception:
        raise RuntimeError('Could not verify cloud session DOM') from None
    finally:
        # Stopped capture loops can return without consuming the coroutine.
        operation.close()
    if isinstance(state, Exception):
        # Browser errors may contain page/account data; do not echo them.
        raise RuntimeError('Could not verify cloud session DOM') from None
    if state == 'disconnected':
        raise RuntimeError('Cloud session disconnected; gathering stopped')
    if state == 'homepage':
        raise RuntimeError('Cloud session is on the homepage; gathering stopped')
    if state == 'not_ready':
        raise RuntimeError('Cloud session is not ready; gathering stopped')
    if state != 'connected':
        raise RuntimeError('Could not verify a connected cloud session')
    return True
