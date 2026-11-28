"""Record the tested Windows CPU dependency closure and official wheel hashes.

Run deliberately when updating the reference environment; normal startup never
regenerates this lock or installs the unrelated research packages.
"""
from collections import deque
from html.parser import HTMLParser
from importlib import metadata
import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.markers import default_environment
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [(3, 12), (3, 13), (3, 14)]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.urls.extend(value for key, value in attrs if key == 'href')


def get(url):
    with urlopen(url, timeout=45) as response:
        return response.read()


def dependency_closure():
    queue = deque(line.strip() for line in (ROOT/'requirements.txt').read_text(encoding='utf-8').splitlines()
                  if line.strip() and not line.startswith('#'))
    found = {}
    while queue:
        name = queue.popleft()
        key = canonicalize_name(name)
        if key in found:
            continue
        distribution = metadata.distribution(name)
        found[key] = distribution
        for raw in distribution.requires or []:
            requirement = Requirement(raw)
            environments = [dict(default_environment(), extra='', python_version=f'{major}.{minor}',
                                 python_full_version=f'{major}.{minor}.2') for major, minor in TARGETS]
            if requirement.marker is None or any(requirement.marker.evaluate(env) for env in environments):
                queue.append(requirement.name)
    return found


def main():
    parser = Links()
    parser.feed(get('https://download.pytorch.org/whl/cpu/torch/').decode())
    tags = {target: set(cpython_tags(target, abis=[f'cp{target[0]}{target[1]}'],
                                   platforms=['win_amd64'])) |
                    set(compatible_tags(target, interpreter=f'cp{target[0]}{target[1]}',
                                        platforms=['win_amd64'])) for target in TARGETS}
    records = []
    for key, distribution in sorted(dependency_closure().items()):
        version = distribution.version
        if key == 'torch':
            files = []
            for url in parser.urls:
                filename = unquote(urlsplit(url).path.rsplit('/', 1)[-1])
                if not filename.endswith('.whl'):
                    continue
                name, wheel_version, _, _ = parse_wheel_filename(filename)
                if name == 'torch' and wheel_version == Version(version):
                    hashes = parse_qs(urlsplit(url).fragment)
                    files.append(dict(filename=filename, url=url,
                                      sha256=hashes.get('sha256', [None])[0]))
            source = 'https://download.pytorch.org/whl/cpu/torch/'
        else:
            source = f'https://pypi.org/pypi/{key}/{version}/json'
            remote = json.loads(get(source))
            files = [dict(filename=row['filename'], url=row['url'], sha256=row['digests']['sha256'])
                     for row in remote['urls'] if row['packagetype'] == 'bdist_wheel']
        selected = {}
        for target in TARGETS:
            matched = [row for row in files if parse_wheel_filename(row['filename'])[3] & tags[target]]
            if not matched or any(not row['sha256'] for row in matched):
                raise RuntimeError(f'No hash-verified Windows wheel for {key} {version} on {target}')
            selected['.'.join(map(str, target))] = matched
        records.append(dict(name=key, version=version, source=source, wheels=selected))
        print(key, version, 'Windows wheels verified', flush=True)
    lines = ['# Tested Windows AMD64 CPU runtime; standard CPython 3.12, 3.13, 3.14.',
             '# Generated from the runtime dependency closure, not a full research pip freeze.',
             '--extra-index-url https://download.pytorch.org/whl/cpu', '--only-binary=:all:',
             '--require-hashes', '']
    for row in records:
        hashes = sorted({wheel['sha256'] for wheels in row['wheels'].values() for wheel in wheels})
        lines.append(f"{row['name']}=={row['version']} \\")
        lines.extend(f'    --hash=sha256:{value}' + (' \\' if i < len(hashes)-1 else '')
                     for i, value in enumerate(hashes))
    (ROOT/'requirements-cpu.lock.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    report = ROOT/'models/experiments/runtime_wheel_manifest_20261128.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
