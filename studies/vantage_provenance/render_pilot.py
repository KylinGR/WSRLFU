"""Compile and raycast the predeclared homes with the unchanged upstream renderer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from compare_names import load_module


def require_source_files(path, **_):
    missing = [node.get('file') for node in ET.parse(path).iter()
               if node.get('file') and not (path.parent / node.get('file')).is_file()]
    if missing:
        raise FileNotFoundError(f'{path.name}: {missing[:3]} ({len(missing)} missing)')


def run_scene(scene, repo, assets, work, arms):
    import mujoco
    renderer = load_module(repo / 'scripts/prepare_procthor/render_prepared_scenes.py', 'author_renderer')
    output = {}
    for name, categories in arms.items():
        opts = SimpleNamespace(output_dir=work / name, split='test', assets=assets,
                               mark_zero_vocabulary_ineligible=True, controlled_only=True, width=320, height=240)
        output[name] = renderer.render_scene(opts, scene, categories, require_source_files, mujoco)
    print('completed', scene['scene_id'], flush=True)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('repo','manifest','assets','original','adapted','work'):
        p.add_argument(key, type=Path)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    arms = {}
    for tag, path in [('original',args.original),('adapted',args.adapted)]:
        payload = json.loads(path.read_bytes())
        assert [r['scene_id'] for r in payload['scenes']] == [r['scene_id'] for r in manifest['splits']['train']]
        assert len(payload['vocabulary']) == 24
        arms[tag] = payload['vocabulary']
    scenes = manifest['splits']['test'][:8]
    run = partial(run_scene, repo=args.repo, assets=args.assets, work=args.work, arms=arms)
    with ProcessPoolExecutor(args.workers) as executor:
        list(executor.map(run, scenes))
