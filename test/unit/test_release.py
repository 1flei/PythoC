"""Exercise the release checks against small source and wheel archives."""

from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from test.verify_dist import verify_dist


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name)
        self.dist = self.source / 'dist'
        self.dist.mkdir()
        self.module = self.source / 'pythoc/_version.py'
        self.module.parent.mkdir()
        self.module.write_text('__version__ = "1.2.3"\n', encoding='utf-8')
        self.metadata = 'Name: pythoc\nVersion: 1.2.3\n'
        info = self.source / 'PKG-INFO'
        info.write_text(self.metadata, encoding='utf-8')
        with tarfile.open(self.dist / 'pythoc-1.2.3.tar.gz', 'w:gz') as archive:
            archive.add(info, 'pythoc-1.2.3/PKG-INFO')
            archive.add(self.module, 'pythoc-1.2.3/pythoc/_version.py')

    def write_wheel(self, metadata, *, include_module=True):
        with zipfile.ZipFile(self.dist / 'pythoc-1.2.3-py3-none-any.whl', 'w') as wheel:
            wheel.writestr('pythoc-1.2.3.dist-info/METADATA', metadata)
            if include_module:
                wheel.write(self.module, 'pythoc/_version.py')

    def test_manual_check_and_matching_release(self):
        self.write_wheel(self.metadata)
        verify_dist(self.dist, self.source, '')
        verify_dist(self.dist, self.source, 'v1.2.3')

    def test_mismatched_tag(self):
        self.write_wheel(self.metadata)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            verify_dist(self.dist, self.source, 'v1.2.4')

    def test_incorrect_metadata(self):
        self.write_wheel('Name: pythoc\nVersion: 1.2.2\n')
        with self.assertRaisesRegex(ValueError, 'Incorrect package metadata'):
            verify_dist(self.dist, self.source, 'v1.2.3')

    def test_missing_module(self):
        self.write_wheel(self.metadata, include_module=False)
        with self.assertRaisesRegex(ValueError, 'Missing from .*whl'):
            verify_dist(self.dist, self.source, 'v1.2.3')

    def test_unexpected_upload(self):
        self.write_wheel(self.metadata)
        (self.dist / 'stale.whl').touch()
        with self.assertRaisesRegex(ValueError, 'Expected exactly'):
            verify_dist(self.dist, self.source, 'v1.2.3')
