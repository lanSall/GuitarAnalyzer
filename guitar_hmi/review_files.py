"""Lossless review recordings; resaving unchanged audio updates its metadata."""
import hashlib
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

REVIEW_DIR = Path(__file__).resolve().parents[1] / "review_recordings"
MAX_SECONDS = 600


def read_audio(path, target_sr):
    path = Path(path).resolve()
    info = sf.info(path)
    if info.frames <= 0 or info.duration > MAX_SECONDS:
        raise ValueError("Choose a nonempty recording no longer than 10 minutes")
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    # Match the old file monitor: use the first audio channel, independent of live input.
    mono = np.ascontiguousarray(audio[:, 0])
    if not np.isfinite(mono).all():
        raise ValueError("The recording contains invalid audio samples")
    if sr != target_sr:
        import soxr
        mono = soxr.resample(mono, sr, target_sr).astype(np.float32)
    origin = dict(kind="file", path=str(path), original_sample_rate=sr,
                  original_channels=info.channels, selected_channel=1,
                  resampled_to=target_sr if sr != target_sr else None,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    previous = None
    sidecar = path.parent / "review.json"
    if sidecar.exists():
        try:
            saved = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("waveform_sha256") == origin["sha256"]:
                previous = saved
        except (OSError, ValueError):
            pass  # The audio remains usable even without a valid matching sidecar.
    return mono, origin, previous


def _file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def trash_recording(path, directory=REVIEW_DIR):
    """Move one owned review folder to the OS trash; never permanently delete it."""
    candidate = Path(path).resolve(strict=True)
    root = Path(directory).resolve(strict=True)
    folder = candidate.parent
    if candidate.name != 'audio.wav' or folder.parent != root:
        raise ValueError('Only a recording folder directly inside review_recordings can be deleted')
    metadata = json.loads(candidate.with_name('review.json').read_text(encoding='utf-8'))
    if (not isinstance(metadata, dict) or metadata.get('format') != 'guitar-review-v1' or
            metadata.get('waveform_sha256') != _file_hash(candidate)):
        raise ValueError('The saved recording changed on disk; reopen it before deleting')
    from PySide6.QtCore import QFile
    saved_folder = QFile(str(folder))
    if not saved_folder.moveToTrash():
        raise OSError('Could not move the recording to the Recycle Bin: ' + saved_folder.errorString())
    return folder


def _matches_samples(path, audio, sr):
    with sf.SoundFile(path) as stream:
        if stream.samplerate != sr or stream.channels != 1 or len(stream) != len(audio):
            return False
        offset = 0
        for block in stream.blocks(blocksize=65536, dtype='float32'):
            if not np.array_equal(block, audio[offset:offset+len(block)]):
                return False
            offset += len(block)
        return True


def _write_metadata(folder, payload):
    pending = folder / ('review.' + uuid.uuid4().hex + '.tmp')
    try:
        pending.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        pending.replace(folder / 'review.json')
    finally:
        pending.unlink(missing_ok=True)


def save_snapshot(audio, sr, metadata, directory=REVIEW_DIR, name="", *, existing_path=None):
    audio = np.asarray(audio, np.float32)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("There is no valid mono audio to save")
    previous = {}
    destination = None
    if existing_path is not None:
        candidate = Path(existing_path).resolve()
        if candidate.name != 'audio.wav' or not candidate.is_relative_to(Path(directory).resolve()):
            raise ValueError('Only an existing saved review recording can be updated')
        previous = json.loads(candidate.with_name('review.json').read_text(encoding='utf-8'))
        if (not isinstance(previous, dict) or previous.get('format') != 'guitar-review-v1' or
                previous.get('waveform_sha256') != _file_hash(candidate)):
            raise ValueError('The saved recording changed on disk; reopen it before saving')
        if _matches_samples(candidate, audio, sr):
            destination = candidate
        else:
            # Changed audio is a new recording; old annotations stay with their WAV.
            previous = {}
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    if destination is None:
        slug = re.sub(r"[^\w-]+", "_", name.strip(), flags=re.UNICODE).strip("_")[:60]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = Path(directory) / (stamp + ("_" + slug if slug else "") + "_" + uuid.uuid4().hex[:8])
        folder.mkdir(parents=True, exist_ok=False)
        temporary = folder / "audio.partial.wav"
        sf.write(temporary, audio, sr, subtype="FLOAT")
        destination = folder / 'audio.wav'
        temporary.replace(destination)
    folder = destination.parent
    payload = dict(previous, **metadata)
    payload.update(format="guitar-review-v1", name=name.strip(),
                   created_at=previous.get('created_at', previous.get('saved_at', now)), saved_at=now,
                   audio_file="audio.wav", sample_rate=sr, channels=1, samples=len(audio),
                   duration_s=len(audio)/sr, subtype="FLOAT",
                   waveform_sha256=_file_hash(destination),
                   peak=float(np.max(np.abs(audio))),
                   sample_encoding="mono samples submitted to analyzer, before model normalization",
                   purpose="manual_model_review_not_training_or_ground_truth")
    _write_metadata(folder, payload)
    return destination
