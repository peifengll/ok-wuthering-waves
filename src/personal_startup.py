"""Apply the personal fork's update policy before creating the application."""

import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile


def configure_personal_updates(repo_root, pyappify_module=None) -> None:
    """Use PyAppify's public preferences API; preserve existing launcher fields.

    Source launches get a local preference file before its watcher is configured.
    Errors propagate so a failed policy write cannot silently start auto-updating.
    """
    if pyappify_module is None:
        import pyappify as pyappify_module

    if not pyappify_module.get_app_json_path():
        path = Path(repo_root).resolve() / 'configs' / 'shisui' / 'launcher.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open('x', encoding='utf-8') as stream:
                json.dump({'auto_start': False, 'update_method': 'MANUAL_UPDATE'},
                          stream, indent=2)
                stream.write('\n')
        except FileExistsError:
            # Reuse local preferences without replacing unrelated fields.
            pass
        pyappify_module.configure_app_json(str(path))

    pyappify_module.set_update_method('MANUAL_UPDATE')


def finish_personal_startup(repo_root) -> None:
    """Restore the desktop ID after framework startup, without creating a GUI."""
    if sys.platform != 'win32':
        return
    app_id = 'Shisui.Desktop'
    shell32 = ctypes.windll.shell32
    setter = shell32.SetCurrentProcessExplicitAppUserModelID
    setter.argtypes, setter.restype = [ctypes.c_wchar_p], ctypes.c_long

    def set_identity():
        if setter(app_id) != 0:
            raise OSError('Could not set the Shisui desktop application ID')

    def record_identity():
        getter = shell32.GetCurrentProcessExplicitAppUserModelID
        getter.argtypes = [ctypes.POINTER(ctypes.c_wchar_p)]
        getter.restype = ctypes.c_long
        value = ctypes.c_wchar_p()
        if getter(ctypes.byref(value)) != 0:
            raise OSError('Could not read the desktop application ID')
        try:
            actual_id = value.value
        finally:
            free = ctypes.windll.ole32.CoTaskMemFree
            free.argtypes, free.restype = [ctypes.c_void_p], None
            if value:
                free(ctypes.cast(value, ctypes.c_void_p))
        if actual_id != app_id:
            raise OSError('The Shisui desktop application ID was not confirmed')
        image = ctypes.create_unicode_buffer(32768)
        get_image = ctypes.windll.kernel32.GetModuleFileNameW
        get_image.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_image.restype = ctypes.c_uint32
        length = get_image(None, image, len(image))
        if not 0 < length < len(image):
            raise OSError('Could not read the native process image')
        document = {'pid': os.getpid(), 'nativeimage': image.value,
                    'app_id': actual_id, 'cwd': os.getcwd()}
        report = Path(repo_root).resolve() / 'logs' / 'shisui-startup.json'
        report.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                            dir=report.parent, prefix='.shisui-startup-',
                                            suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(document, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, report)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    set_identity()
    try:
        from PySide6.QtCore import QCoreApplication, QTimer
    except ImportError:
        record_identity()
        return
    if QCoreApplication.instance() is None:
        record_identity()
        return

    def after_gui_startup():
        try:
            set_identity()
            record_identity()
        except OSError:
            # The optional verification file must never claim an unverified ID.
            return

    QTimer.singleShot(0, after_gui_startup)
