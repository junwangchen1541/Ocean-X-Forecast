"""Model registration for development runs. Archived score manifests stay fixed."""
import json
from pathlib import Path


def registry():
    folder = Path(__file__).resolve().parents[1] / 'models'
    entries = json.loads((folder / 'registry.json').read_text(encoding='utf8'))
    extra = folder / 'local.json'
    if extra.exists():
        for key, spec in json.loads(extra.read_text(encoding='utf8')).items():
            if not key.isidentifier() or key in entries:
                raise ValueError(f'Expected a new model identifier, got {key}')
            if spec['family'] not in ('neural', 'diffusion', 'statistical', 'ensemble'):
                raise ValueError(f'Unknown family for {key}')
            if spec['seeds'] not in ([], [41, 73, 101]) or not isinstance(spec['members'], int) or spec['members'] < 1:
                raise ValueError(f'Invalid seeds or member count for {key}')
            entries[key] = spec
    return entries


MODELS = registry()
