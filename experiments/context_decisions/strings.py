"""A second timbre view for uncertain same-pitch string choices."""
import torch

from guitar_hmi.inference_features import new_energy_spectrogram
from Training.features import standardized_harmonics


def attack_string_review(predictor, clip, midi, minimum_score=.8):
    """Change a weak raw choice only when the background-suppressed view is strong.

    Both views use the existing trained string head, same predicted pitch and
    allowed-position mask. This cannot create an attack or change its pitch.
    """
    pitch_id = predictor.board.pitch_ids.get(midi)
    if pitch_id is None or int(predictor.board.allowed[pitch_id].sum()) < 2:
        return None
    raw = predictor.string_probs(clip, midi)
    if max(raw.values()) >= minimum_score:
        return None
    audio = torch.as_tensor(clip.copy()).reshape(1, -1)
    audio = audio / audio.abs().max().clamp(min=1e-6)
    with torch.inference_mode():
        embedding = predictor.model.embed(new_energy_spectrogram(audio, predictor.bank, 4800))
        harmonics = standardized_harmonics(audio, torch.tensor([midi]), predictor.stats)
        scores = predictor.model.string_logits(embedding, harmonics)[0]
        probabilities = scores.masked_fill(~predictor.board.allowed[pitch_id], float("-inf")).softmax(0)
    residual = {s:float(probabilities[s-1]) for s in raw}
    string = max(residual, key=residual.get)
    if string == max(raw, key=raw.get) or residual[string] < minimum_score:
        return None
    return dict(string=string, raw=raw, residual=residual)
