import ast
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from config import config
from ok.util.config import Config


ROOT = Path(__file__).resolve().parents[1]
FORK = 'https://github.com/peifengll/ok-wuthering-waves'
UPSTREAM = 'https://github.com/ok-oldking/ok-wuthering-waves'


class TestAppIdentity(unittest.TestCase):
    def test_application_defaults_use_the_fork_identity(self):
        self.assertEqual('鸣潮拾穗', config['gui_title'])
        self.assertEqual('shisui', config['app_id'])
        self.assertEqual(Path('configs/shisui'), Path(config['config_folder']))
        for key in ('log_file', 'error_log_file', 'launcher_log_file', 'launcher_error_log_file'):
            with self.subTest(key=key):
                self.assertTrue(Path(config[key]).name.startswith('shisui'))

    def test_new_settings_do_not_read_or_overwrite_original_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'configs' / 'AutoPickTask.json'
            original.parent.mkdir()
            original.write_text('{"_enabled": true}', encoding='utf-8')
            with patch.object(Config, 'config_folder', str(root / config['config_folder'])):
                settings = Config('AutoPickTask', {'_enabled': False})
                self.assertFalse(settings['_enabled'])
                self.assertNotEqual(original, Path(settings.config_file))
                self.assertTrue(Path(settings.config_file).is_file())
            self.assertEqual('{"_enabled": true}', original.read_text(encoding='utf-8'))

    def test_support_links_stay_with_the_fork(self):
        for locale, links in config['links'].items():
            with self.subTest(locale=locale):
                self.assertEqual(FORK, links['github'])
                self.assertEqual(FORK + '/tree/HEAD/docs', links['faq'])
                self.assertNotIn('discord', links)
                self.assertTrue(all(url.startswith(FORK) for url in links.values()))

    def test_about_declares_the_personal_fork_and_keeps_original_credit(self):
        about = config['about']
        self.assertIn('鸣潮拾穗', about)
        self.assertIn('自用分支', about)
        self.assertIn('并非原项目官方版本', about)
        self.assertIn(UPSTREAM, about)
        self.assertIn('ok-oldking', about)
        self.assertIn(FORK, about)

    def test_upstream_launcher_replacement_is_not_configured(self):
        self.assertNotIn('update_pyappify', config)

    def test_both_build_metadata_sources_install_as_shisui(self):
        with (ROOT / 'pyproject.toml').open('rb') as stream:
            project = tomllib.load(stream)['project']
        # Read declared package metadata without requiring build-only dependencies.
        recipe = ast.parse((ROOT / 'setup.py').read_text(encoding='utf-8'))
        calls = [node for node in ast.walk(recipe) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'setup']
        self.assertEqual(1, len(calls))
        metadata = {keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in calls[0].keywords if keyword.arg in ('name', 'url', 'author')}
        self.assertEqual('shisui', project['name'])
        self.assertEqual(project['name'], metadata['name'])
        self.assertEqual(FORK, metadata['url'])
        self.assertEqual('ok-oldking', metadata['author'])
        self.assertEqual(FORK, project['urls']['Homepage'])
        self.assertEqual(FORK + '/tree/HEAD/docs', project['urls']['Documentation'])


if __name__ == '__main__':
    unittest.main()
