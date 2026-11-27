"""Lossless review-audio snapshots stored separately from all training datasets."""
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


def save_snapshot(audio, sr, metadata, directory=REVIEW_DIR, name=""):
    audio = np.asarray(audio, np.float32)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("There is no valid mono audio to save")
    slug = re.sub(r"[^\w-]+", "_", name.strip(), flags=re.UNICODE).strip("_")[:60]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = Path(directory) / (stamp + ("_" + slug if slug else "") + "_" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    temporary = folder / "audio.partial.wav"
    sf.write(temporary, audio, sr, subtype="FLOAT")
    payload = dict(metadata, format="guitar-review-v1", name=name.strip(),
                   saved_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                   audio_file="audio.wav", sample_rate=sr, channels=1, samples=len(audio),
                   duration_s=len(audio)/sr, subtype="FLOAT",
                   waveform_sha256=hashlib.sha256(temporary.read_bytes()).hexdigest(),
                   peak=float(np.max(np.abs(audio))),
                   sample_encoding="mono samples submitted to analyzer, before model normalization",
                   purpose="manual_model_review_not_training_or_ground_truth")
    pending = folder / "review.json.tmp"
    pending.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(folder / "audio.wav")
    pending.replace(folder / "review.json")
    return folder / "audio.wav"
