"""Human-verified, audio-bound labels and pitch-independent timing matching."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import soundfile as sf
from .records import AudioIdentity, PluckLabel
from .file_io import atomic_write_bytes, file_hash, file_lock, json_bytes

FORMAT = "guitar-attacks-v1"
UNGUARDED = object()


class LabelConflictError(RuntimeError):
    """An editor is attempting to replace a newer label revision."""


def label_revision(payload):
    return hashlib.sha256(json_bytes(payload)).hexdigest()


def audio_identity(path: str | Path) -> AudioIdentity:
    path = Path(path)
    info = sf.info(path)
    if info.channels != 1 or info.frames <= 0:
        raise ValueError("Label a nonempty mono review recording")
    return dict(sample_rate=info.samplerate, samples=info.frames,
                waveform_sha256=file_hash(path))


def validate_labels(payload: dict[str, Any], identity: AudioIdentity,
                    require_verified: bool = False) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("Unrecognized attack-label format")
    if any(payload.get(key) != value for key, value in identity.items()):
        raise ValueError("Attack labels do not match this WAV; its audio or sample rate changed")
    if payload.get("status") not in ("draft", "verified"):
        raise ValueError("Labels must be draft or verified")
    if payload.get("partition", "development") not in ("development", "holdout"):
        raise ValueError("Choose development or holdout labels")
    if (payload.get('partition') == 'holdout' and
            isinstance(payload.get('trim_source'), dict) and payload['trim_source'].get('development_used')):
        raise ValueError('This trim comes from an analyzed take; keep it in the development set')
    events = payload.get("events")
    if not isinstance(events, list):
        raise ValueError("Attack labels must contain an events list")
    previous = -1
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Invalid attack label")
        sample, string, fret = (event.get(k) for k in ("sample", "string", "fret"))
        if type(sample) is not int or not previous < sample < identity["samples"]:
            raise ValueError("Choose distinct attack times inside the recording, in increasing order")
        if type(event.get("uncertain")) is not bool:
            raise ValueError("Every label needs an uncertainty flag")
        incomplete_draft = payload["status"] == "draft" and event["uncertain"]
        for value, minimum, maximum in ((string, 1, 6), (fret, 0, 19)):
            if value is None and incomplete_draft:
                continue
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("Choose string 1–6 and fret 0–19 before confirming a pluck")
        previous = sample
    if events and payload.get("no_notes"):
        raise ValueError("A no-note recording cannot contain pluck labels")
    if payload["status"] == "verified":
        if payload.get("reviewed_all") is not True:
            raise ValueError("Confirm that you checked the whole recording")
        if any(e["uncertain"] for e in events):
            raise ValueError("Resolve uncertain labels before marking the recording verified")
        if not events and payload.get("no_notes") is not True:
            raise ValueError("For an empty label list, explicitly confirm that no notes were played")
    elif require_verified:
        raise ValueError("This recording still has draft labels")
    return payload


def load_labels(audio_path: str | Path, require_verified: bool = False) -> dict[str, Any] | None:
    return load_labels_with_revision(audio_path, require_verified)[0]


def load_labels_with_revision(audio_path, require_verified=False):
    """Validate and fingerprint the same snapshot, even if a writer replaces it."""
    path = Path(audio_path).parent / "annotations.json"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, None
    payload = json.loads(data)
    if isinstance(payload, dict) and payload.get("partition") == "holdout" and (path.parent/"analysis.json").exists():
        raise ValueError("This take already informed development; it cannot be an untouched holdout")
    return (validate_labels(payload, audio_identity(audio_path), require_verified),
            hashlib.sha256(data).hexdigest())


def saved_trim_source(audio_path, identity):
    """Keep crop lineage even when labels are resaved outside the editor."""
    for filename in ('review.json', 'annotations.json'):
        sidecar = Path(audio_path).with_name(filename)
        if sidecar.exists():
            payload = json.loads(sidecar.read_text(encoding='utf-8'))
            if (isinstance(payload, dict) and payload.get('waveform_sha256') == identity['waveform_sha256']
                    and isinstance(payload.get('trim_source'), dict)):
                return payload['trim_source']
    return None


def save_labels(audio_path: str | Path, events: list[PluckLabel], verified=False,
                no_notes=False, expected_hash=None,
                partition="development", suggestion_runs=None, trim_source=None,
                *, expected_revision=UNGUARDED) -> dict[str, Any]:
    identity = audio_identity(audio_path)
    if expected_hash and identity["waveform_sha256"] != expected_hash:
        raise ValueError("The WAV changed while you were labeling it; reopen the recording")
    if partition == "holdout" and (Path(audio_path).parent / "analysis.json").exists():
        raise ValueError("This take already informed development; keep it in the development set")
    if trim_source is None:
        trim_source = saved_trim_source(audio_path, identity)
    payload = dict(format=FORMAT, **identity, status="verified" if verified else "draft",
                   partition=partition,
                   reviewed_all=bool(verified), no_notes=bool(no_notes),
                   annotation_method=("model_assisted_waveform_and_listening" if suggestion_runs
                       or any(e.get("suggestion") for e in events) else "manual_waveform_and_listening"),
                   purpose="development_evaluation_not_automatic_training",
                   saved_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                   events=sorted([dict(e) for e in events], key=lambda e: e["sample"]))
    if suggestion_runs:
        payload["suggestion_runs"] = list(suggestion_runs)
    if trim_source is not None:
        payload['trim_source'] = dict(trim_source)
    validate_labels(payload, identity)
    path = Path(audio_path).parent / "annotations.json"
    with file_lock(path.with_name('.annotations.lock')):
        revision = file_hash(path) if path.exists() else None
        if expected_revision is not UNGUARDED and expected_revision != revision:
            raise LabelConflictError('These labels were saved by another window. Your edits are kept in a '
                                     'recovery draft. Reopen the recording to review the latest saved labels.')
        # Check audio again under the save lock, after waiting for another writer.
        if file_hash(audio_path) != identity['waveform_sha256']:
            raise ValueError('The WAV changed while saving; reopen the recording.')
        atomic_write_bytes(path, json_bytes(payload))
    return payload


def match_times(expected: list[float], found: list[float], tolerance_s: float = .05
                ) -> tuple[list[tuple[int, int | None]], list[int]]:
    """Maximize ordered matches within tolerance, then minimize timing error.

    Pitch and string never influence pairing. Returns expected/found index pairs
    (None for a missed attack) and unmatched prediction indices.
    """
    if not 0 < tolerance_s <= .25:
        raise ValueError("Choose a timing tolerance above zero and at most 250 ms")
    if any(b < a for seq in (expected, found) for a, b in zip(seq, seq[1:])):
        raise ValueError("Attack times must be sorted")
    n, m = len(expected), len(found)
    trace = [bytearray(m + 1) for _ in range(n + 1)]
    previous = [(0, 0.)] * (m + 1)
    for i in range(1, n + 1):
        row = [(0, 0.)] * (m + 1)
        trace[i][0] = 1
        for j in range(1, m + 1):
            options = [(previous[j], 1), (row[j - 1], 2)]
            gap = abs(expected[i - 1] - found[j - 1])
            if gap <= tolerance_s + 1e-12:
                count, error = previous[j - 1]
                options.append(((count - 1, error + gap), 3))
            row[j], trace[i][j] = min(options, key=lambda item: (item[0], -item[1]))
        previous = row
    pairs, used, i, j = [], set(), n, m
    while i:
        action = trace[i][j]
        if action == 3:
            pairs.append((i - 1, j - 1))
            used.add(j - 1)
            i, j = i - 1, j - 1
        elif action == 2:
            j -= 1
        else:
            pairs.append((i - 1, None))
            i -= 1
    return pairs[::-1], [k for k in range(m) if k not in used]
