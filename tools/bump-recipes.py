#!/usr/bin/env python3
# Numetron — Compile-time and runtime arbitrary-precision arithmetic
# (c) Alexander Pototskiy
# Licensed under the MIT License. See LICENSE file for details.

# Moves the otok recipes of numetron (recipe/<target>/recipe.toml) to a new commit of this repository, for
# .github/workflows/publish.yml.
#
# The version: VERSION at the repository's root holds MAJOR.MINOR; the recipes' [recipe] version is MAJOR.MINOR.PATCH.
# When the recipes' MAJOR.MINOR is VERSION's, PATCH is raised by one; when VERSION changed, the new version is
# VERSION.0. The revision is 1 with every new version (a revision is a recipe changed for the same code; raise it by
# hand for that and publish with workflow_dispatch).
#
#   bump-recipes.py plan  --recipes DIR --version-file FILE --commit SHA
#       prints version=<new version> and bump=true|false (also into $GITHUB_OUTPUT when set); bump=false when every
#       recipe is at SHA already (a workflow run again): version is then the recipes' own
#   bump-recipes.py apply --recipes DIR --version VERSION --commit SHA
#       writes [recipe] version, revision = 1 and [source] commit into every DIR/*/recipe.toml
#
# The recipes are edited as text: the lines `version = "…"` and `revision = N` of [recipe], `commit = "…"` of [source];
# everything else, comments included, is kept as it is.
import argparse
import os
import re
import sys
from pathlib import Path

SECTION = re.compile(r'^\s*\[([^\[\]]+)\]\s*(#.*)?$')
FIELDS = {
    ('recipe', 'version'): re.compile(r'^(\s*version\s*=\s*)"([^"]*)"(.*)$'),
    ('recipe', 'revision'): re.compile(r'^(\s*revision\s*=\s*)(\d+)(.*)$'),
    ('source', 'commit'): re.compile(r'^(\s*commit\s*=\s*)"([^"]*)"(.*)$'),
}
SEMVER = re.compile(r'^(\d+)\.(\d+)\.(\d+)$')
BASE = re.compile(r'^(\d+)\.(\d+)$')
SHA = re.compile(r'^[0-9a-f]{40}$')


def fail(message):
    print(f'bump-recipes.py: {message}', file=sys.stderr)
    sys.exit(1)


def recipe_files(recipes):
    files = sorted(Path(recipes).glob('*/recipe.toml'))
    if not files:
        fail(f"no */recipe.toml in '{recipes}'")
    return files


def read_fields(path):
    """The fields of FIELDS in the file, each found exactly once."""
    found = {}
    section = None
    for line in path.read_text(encoding='utf-8').splitlines():
        if m := SECTION.match(line):
            section = m.group(1).strip()
            continue
        for (sec, key), pattern in FIELDS.items():
            if sec == section and (m := pattern.match(line)):
                if (sec, key) in found:
                    fail(f"{path}: '{key}' twice in [{sec}]")
                found[(sec, key)] = m.group(2)
    for sec, key in FIELDS:
        if (sec, key) not in found:
            fail(f"{path}: no '{key}' in [{sec}]")
    return found


def write_fields(path, values):
    text = path.read_text(encoding='utf-8')
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(newline)
    section = None
    for i, line in enumerate(lines):
        if m := SECTION.match(line):
            section = m.group(1).strip()
            continue
        for (sec, key), pattern in FIELDS.items():
            if sec == section and (m := pattern.match(line)):
                value = values[(sec, key)]
                quoted = value if key == 'revision' else f'"{value}"'
                lines[i] = f'{m.group(1)}{quoted}{m.group(3)}'
    path.write_text(newline.join(lines), encoding='utf-8', newline='')


def output(**values):
    text = ''.join(f'{k}={v}\n' for k, v in values.items())
    sys.stdout.write(text)
    if out := os.environ.get('GITHUB_OUTPUT'):
        with open(out, 'a', encoding='utf-8') as f:
            f.write(text)


def plan(args):
    base = Path(args.version_file).read_text(encoding='utf-8').strip()
    b = BASE.match(base)
    if not b:
        fail(f"{args.version_file} holds '{base}', not MAJOR.MINOR")
    base_key = (int(b.group(1)), int(b.group(2)))

    versions = {}
    commits = set()
    for path in recipe_files(args.recipes):
        fields = read_fields(path)
        version = fields[('recipe', 'version')]
        if not SEMVER.match(version):
            fail(f"{path}: version '{version}' is not MAJOR.MINOR.PATCH")
        versions[path] = version
        commits.add(fields[('source', 'commit')])

    key = lambda v: tuple(int(x) for x in SEMVER.match(v).groups())
    current = max(versions.values(), key=key)
    if commits == {args.commit}:
        if len(set(versions.values())) != 1:
            fail('the recipes are at ' + args.commit + ' with different versions: ' +
                 ', '.join(f'{p.parent.name} {v}' for p, v in versions.items()))
        output(version=current, bump='false')
        return

    major, minor, patch = key(current)
    if base_key == (major, minor):
        new = f'{major}.{minor}.{patch + 1}'
    elif base_key > (major, minor):
        new = f'{base_key[0]}.{base_key[1]}.0'
    else:
        fail(f'{args.version_file} holds {base}, older than the recipes\' version {current}')
    output(version=new, bump='true')


def apply(args):
    if not SEMVER.match(args.version):
        fail(f"'{args.version}' is not MAJOR.MINOR.PATCH")
    values = {('recipe', 'version'): args.version, ('recipe', 'revision'): '1', ('source', 'commit'): args.commit}
    for path in recipe_files(args.recipes):
        read_fields(path)   # each field there exactly once
        write_fields(path, values)
        print(f'{path}: {args.version}-r1 at {args.commit}')


def main():
    parser = argparse.ArgumentParser(description='Moves the otok recipes of numetron to a new commit.')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--recipes', required=True)
    p.add_argument('--version-file', required=True)
    p.add_argument('--commit', required=True)
    a = sub.add_parser('apply')
    a.add_argument('--recipes', required=True)
    a.add_argument('--version', required=True)
    a.add_argument('--commit', required=True)
    args = parser.parse_args()
    if not SHA.match(args.commit):
        fail(f"'{args.commit}' is not a full commit hash")
    plan(args) if args.command == 'plan' else apply(args)


if __name__ == '__main__':
    main()
