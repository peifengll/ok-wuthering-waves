import ctypes
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.personal_startup import configure_personal_updates, finish_personal_startup


class FakePyAppify:
    """The public preference API, backed by a temporary app.json."""

    def __init__(self, path=None):
        self.path = str(path) if path else None
        self.events = []
        self.error = None

    def get_app_json_path(self):
        return self.path

    def configure_app_json(self, path):
        # The real API synchronously reads this file before starting its watcher.
        self.assert_document = json.loads(Path(path).read_text(encoding='utf-8'))
        self.path = str(path)
        self.events.append('configure')
        return self.path

    def set_update_method(self, method):
        if self.error:
            raise self.error
        path = Path(self.path)
        document = json.loads(path.read_text(encoding='utf-8'))
        document['update_method'] = method
        path.write_text(json.dumps(document), encoding='utf-8')
        self.events.append(('set_update_method', method))
        return method


class TestPersonalStartup(unittest.TestCase):
    def windows_api(self, app_id='Shisui.Desktop'):
        buffer = ctypes.create_unicode_buffer(app_id)
        def read_id(pointer):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.cast(buffer, ctypes.c_void_p).value
            return 0
        def read_image(module, output, size):
            output.value = 'D:\\Shisui\\shisui.exe'
            return len(output.value)
        api = SimpleNamespace(
            shell32=SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=Mock(return_value=0),
                                    GetCurrentProcessExplicitAppUserModelID=Mock(side_effect=read_id)),
            kernel32=SimpleNamespace(GetModuleFileNameW=Mock(side_effect=read_image)),
            ole32=SimpleNamespace(CoTaskMemFree=Mock()))
        api.buffer = buffer
        return api

    def qt_api(self, application):
        callbacks = []
        qt = SimpleNamespace(QCoreApplication=SimpleNamespace(instance=lambda: application),
                             QTimer=SimpleNamespace(singleShot=lambda delay, fn: callbacks.append((delay, fn))))
        return qt, callbacks

    def test_desktop_identity_is_set_immediately_and_after_gui_initialization(self):
        api = self.windows_api()
        qt, callbacks = self.qt_api(object())
        with tempfile.TemporaryDirectory() as directory, \
                patch('src.personal_startup.sys.platform', 'win32'), \
                patch('src.personal_startup.ctypes.windll', api, create=True), \
                patch.dict('sys.modules', {'PySide6.QtCore': qt}):
            finish_personal_startup(directory)
            setter = api.shell32.SetCurrentProcessExplicitAppUserModelID
            setter.assert_called_once_with('Shisui.Desktop')
            report = Path(directory) / 'logs/shisui-startup.json'
            self.assertFalse(report.exists())
            self.assertEqual(0, callbacks[0][0])
            callbacks[0][1]()
            self.assertEqual(2, setter.call_count)
            self.assertTrue(all(call.args == ('Shisui.Desktop',) for call in setter.call_args_list))
            self.assertEqual({'pid': os.getpid(), 'nativeimage': 'D:\\Shisui\\shisui.exe',
                              'app_id': 'Shisui.Desktop', 'cwd': os.getcwd()},
                             json.loads(report.read_text(encoding='utf-8')))
            self.assertEqual(['shisui-startup.json'], [p.name for p in report.parent.iterdir()])

    def test_headless_identity_is_recorded_without_creating_a_qt_application(self):
        api = self.windows_api()
        qt, callbacks = self.qt_api(None)
        with tempfile.TemporaryDirectory() as directory, \
                patch('src.personal_startup.sys.platform', 'win32'), \
                patch('src.personal_startup.ctypes.windll', api, create=True), \
                patch.dict('sys.modules', {'PySide6.QtCore': qt}):
            finish_personal_startup(directory)
            self.assertEqual([], callbacks)
            report = Path(directory) / 'logs/shisui-startup.json'
            self.assertTrue(report.is_file())
            api.ole32.CoTaskMemFree.assert_called_once()

    def test_failed_os_identity_write_does_not_claim_success(self):
        api = self.windows_api()
        api.shell32.SetCurrentProcessExplicitAppUserModelID.return_value = -1
        with tempfile.TemporaryDirectory() as directory, \
                patch('src.personal_startup.sys.platform', 'win32'), \
                patch('src.personal_startup.ctypes.windll', api, create=True):
            with self.assertRaises(OSError):
                finish_personal_startup(directory)
            self.assertFalse((Path(directory) / 'logs/shisui-startup.json').exists())

    def test_failed_delayed_os_read_does_not_write_a_success_report(self):
        api = self.windows_api()
        api.shell32.GetCurrentProcessExplicitAppUserModelID.side_effect = None
        api.shell32.GetCurrentProcessExplicitAppUserModelID.return_value = -1
        qt, callbacks = self.qt_api(object())
        with tempfile.TemporaryDirectory() as directory, \
                patch('src.personal_startup.sys.platform', 'win32'), \
                patch('src.personal_startup.ctypes.windll', api, create=True), \
                patch.dict('sys.modules', {'PySide6.QtCore': qt}):
            finish_personal_startup(directory)
            self.assertEqual(1, len(callbacks))
            callbacks[0][1]()
            self.assertFalse((Path(directory) / 'logs/shisui-startup.json').exists())

    def test_non_windows_identity_is_a_no_op(self):
        api = self.windows_api()
        with tempfile.TemporaryDirectory() as directory, \
                patch('src.personal_startup.sys.platform', 'linux'), \
                patch('src.personal_startup.ctypes.windll', api, create=True):
            finish_personal_startup(directory)
            api.shell32.SetCurrentProcessExplicitAppUserModelID.assert_not_called()
            self.assertEqual([], list(Path(directory).iterdir()))

    def test_launcher_preferences_keep_all_fields_except_update_method(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / 'app.json'
            original = {'auto_start': True, 'update_method': 'AUTO_UPDATE',
                        'profile': 'Personal', 'custom': {'keep': [1, 2]}}
            launcher.write_text(json.dumps(original), encoding='utf-8')
            api = FakePyAppify(launcher)

            configure_personal_updates(root / 'working', api)

            self.assertEqual({**original, 'update_method': 'MANUAL_UPDATE'},
                             json.loads(launcher.read_text(encoding='utf-8')))
            self.assertEqual([('set_update_method', 'MANUAL_UPDATE')], api.events)
            self.assertFalse((root / 'working').exists())

    def test_source_preferences_exist_and_are_manual_before_watcher_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            api = FakePyAppify()

            configure_personal_updates(root, api)

            expected = {'auto_start': False, 'update_method': 'MANUAL_UPDATE'}
            self.assertIsNotNone(api.path)
            self.assertEqual(root / 'configs/shisui/launcher.json', Path(api.path))
            self.assertEqual(expected, api.assert_document)
            self.assertEqual(expected, json.loads(Path(api.path).read_text(encoding='utf-8')))
            self.assertEqual(['configure', ('set_update_method', 'MANUAL_UPDATE')], api.events)

    def test_existing_source_preferences_are_not_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'configs/shisui/launcher.json'
            path.parent.mkdir(parents=True)
            original = {'auto_start': True, 'update_method': 'AUTO_UPDATE_PRE_RELEASE',
                        'custom': 'preserve'}
            path.write_text(json.dumps(original), encoding='utf-8')
            api = FakePyAppify()

            configure_personal_updates(root, api)
            configure_personal_updates(root, api)

            self.assertEqual({**original, 'update_method': 'MANUAL_UPDATE'},
                             json.loads(path.read_text(encoding='utf-8')))
            self.assertEqual(1, api.events.count('configure'))

    def test_write_failure_propagates_before_any_runtime_can_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'app.json'
            original = {'auto_start': False, 'update_method': 'AUTO_UPDATE'}
            path.write_text(json.dumps(original), encoding='utf-8')
            api = FakePyAppify(path)
            api.error = PermissionError('preferences are read-only')

            with self.assertRaises(PermissionError):
                configure_personal_updates(root, api)

            self.assertEqual(original, json.loads(path.read_text(encoding='utf-8')))


if __name__ == '__main__':
    unittest.main()
