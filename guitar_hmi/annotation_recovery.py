"""Separate per-window drafts; never consumed as verified benchmark labels."""
from datetime import datetime
import json
import logging
from pathlib import Path
import uuid

from .annotations import FORMAT, validate_labels
from .file_io import atomic_write_json

RECOVERY_FORMAT = 'guitar-label-recovery-v1'


class RecoveryDraft:
    def __init__(self, audio_path, identity, base_revision):
        self.identity = identity
        self.base_revision = base_revision
        self.directory = Path(audio_path).parent / '.label_drafts'
        self.path = self.directory / (uuid.uuid4().hex + '.json')

    def save(self, state):
        payload = dict(format=RECOVERY_FORMAT, **self.identity, base_revision=self.base_revision,
                       saved_at=datetime.now().astimezone().isoformat(), state=state)
        atomic_write_json(self.path, payload)

    def discard(self):
        self.path.unlink(missing_ok=True)

    def available(self):
        drafts = []
        for path in self.directory.glob('*.json'):
            if path == self.path:
                continue
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
                if payload.get('format') != RECOVERY_FORMAT:
                    continue
                if any(payload.get(k) != v for k, v in self.identity.items()):
                    continue
                state = payload['state']
                if not isinstance(payload.get('saved_at'), str):
                    continue
                validate_labels(dict(format=FORMAT, **self.identity, status='draft',
                    events=state['events'], no_notes=state['no_notes'],
                    partition=state['partition']), self.identity)
                if not isinstance(state.get('suggestion_runs'), list):
                    continue
                drafts.append((path, payload))
            except (OSError, ValueError, TypeError, KeyError):
                logging.getLogger(__name__).warning('Ignored invalid recovery draft %s', path.name)
        return sorted(drafts, key=lambda item: item[1]['saved_at'], reverse=True)
