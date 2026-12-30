"""Check both distributions before handing them to the release jobs."""

from email.parser import BytesParser
import os
from pathlib import Path
import runpy
import sys
import tarfile
import zipfile


def verify_dist(dist, source, tag):
    version = runpy.run_path(str(source / 'pythoc/_version.py'))['__version__']
    if tag and tag != f'v{version}':
        raise ValueError(f'Release tag {tag!r} does not match version {version}')

    prefix = f'pythoc-{version}'
    wheel = dist / f'{prefix}-py3-none-any.whl'
    archive = dist / f'{prefix}.tar.gz'
    if set(dist.iterdir()) != {wheel, archive}:
        raise ValueError(f'Expected exactly {wheel.name} and {archive.name}')

    modules = {
        path.relative_to(source).as_posix()
        for path in (source / 'pythoc').rglob('*.py')
    }

    def check(path, metadata, files):
        info = BytesParser().parsebytes(metadata, headersonly=True)
        if info['Name'] != 'pythoc' or info['Version'] != version:
            raise ValueError(f'Incorrect package metadata in {path.name}')
        missing = modules.difference(files)
        if missing:
            raise ValueError(f'Missing from {path.name}: {sorted(missing)}')

    with tarfile.open(archive) as package:
        metadata = package.extractfile(f'{prefix}/PKG-INFO').read()
        files = (
            item.name.removeprefix(prefix + '/')
            for item in package if item.isfile()
        )
        check(archive, metadata, files)
    with zipfile.ZipFile(wheel) as package:
        metadata = package.read(f'{prefix}.dist-info/METADATA')
        check(wheel, metadata, package.namelist())


if __name__ == '__main__':
    verify_dist(Path(sys.argv[1]), Path(__file__).resolve().parents[1],
                os.environ.get('PYTHOC_RELEASE_TAG'))
