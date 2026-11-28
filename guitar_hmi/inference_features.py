"""Shared inference features without evaluation-script imports."""
import torch


def new_energy_spectrogram(audio, bank, pre_samples, subtraction=.8):
    """Suppress steady pre-onset FFT magnitudes; preserve feature dimensions."""
    # Reuse the training transform settings without loading an offline study
    # or a training entry point.
    from Training.features import N_FFT, HOP
    window = torch.hann_window(N_FFT)
    before = torch.stft(audio[:, :pre_samples], N_FFT, HOP, window=window,
                        center=False, return_complex=True).abs().mean(dim=2)
    after = torch.stft(audio[:, pre_samples:], N_FFT, HOP, window=window,
                       center=False, return_complex=True).abs()
    remaining = (after - subtraction * before[:, :, None]).clamp(min=0)
    db = 20 * torch.log10(bank @ remaining + 1e-8)
    db -= db.amax(dim=(1, 2), keepdim=True)
    return (db.clamp(min=-80) / 80 + 1).unsqueeze(1)
