"""Predict stable old partials from pre-attack audio, then subtract their waveform."""
import numpy as np

SR = 48000
PRE_S = .17
PRE = round(PRE_S*SR)
FFT = 65536
MAX_PARTIALS = 24
MAX_FREQUENCY = 7000
PEAK_FLOOR = .01
MIN_FREQUENCY_GAP = 8
FIT_STRIDE = 3
FIT_RCOND = 1e-4
MAX_FREQUENCY_CORRECTION = 3
MAX_DECAY_RATE = 12


def cancel_ringing(audio, onset_s=.2, strength=1.):
    """Fit only the history; post-attack samples never influence the estimate.

    The fitted partials approximate stable ringing, not a physical string
    separation. Callers must retain the raw choice when fit quality is poor.
    The returned waveform is a new inference view; the input is never changed.
    """
    audio = np.asarray(audio,np.float32)
    onset = round(onset_s*SR)
    if audio.ndim != 1 or onset < PRE or len(audio) < onset:
        raise ValueError('Need mono audio with 170 ms of history')
    if not np.isfinite(audio).all() or not 0 <= strength <= 1:
        raise ValueError('Need finite audio and cancellation strength between zero and one')
    before = audio[onset-PRE:onset].astype(np.float64)
    magnitude = abs(np.fft.rfft(before*np.hanning(PRE),FFT))
    bins = np.arange(1,len(magnitude)-1)
    candidates = bins[(magnitude[1:-1] > magnitude[:-2]) & (magnitude[1:-1] >= magnitude[2:]) &
                      (bins*SR/FFT >= 60) & (bins*SR/FFT <= MAX_FREQUENCY)]
    candidates = sorted(candidates,key=lambda i:magnitude[i],reverse=True)
    peaks = []
    for index in candidates:
        if magnitude[index] < max(float(magnitude.max())*PEAK_FLOOR,1e-9):
            break
        values = np.log(magnitude[index-1:index+2]+1e-15)
        denominator = values[0]-2*values[1]+values[2]
        delta = .5*(values[0]-values[2])/denominator if denominator < -1e-12 else 0.
        frequency = (index+np.clip(delta,-.5,.5))*SR/FFT
        if all(abs(frequency-f)>MIN_FREQUENCY_GAP for f in peaks):
            peaks.append(frequency)
        if len(peaks) == MAX_PARTIALS:
            break
    if not peaks:
        return audio.copy(),dict(partials=0,explained_pre_energy=0.)
    frequencies = np.asarray(peaks)
    time = (np.arange(0,PRE,FIT_STRIDE)-PRE)/SR
    observed = before[::FIT_STRIDE]
    halves = [time < -PRE_S/2,time >= -PRE_S/2]

    def fit(freq):
        phase = 2*np.pi*time[:,None]*freq[None,:]
        design = np.c_[np.cos(phase),np.sin(phase)]
        coefficients = [np.linalg.lstsq(design[h],observed[h],rcond=FIT_RCOND)[0] for h in halves]
        n = len(freq)
        return [c[:n]-1j*c[n:] for c in coefficients]

    first,second = fit(frequencies)
    correction = np.angle(second/(first+1e-15))/(2*np.pi*(PRE_S/2))
    frequencies += np.clip(correction,-MAX_FREQUENCY_CORRECTION,MAX_FREQUENCY_CORRECTION)
    first,second = fit(frequencies)
    rate = np.clip(np.log((abs(second)+1e-12)/(abs(first)+1e-12))/(PRE_S/2),-MAX_DECAY_RATE,0)
    coefficients = second*np.exp(rate*PRE_S/4)
    future = np.arange(len(audio)-onset)/SR
    estimate = np.real(np.exp((rate[None,:]+2j*np.pi*frequencies[None,:])*future[:,None]) @ coefficients)
    past = np.real(np.exp((rate[None,:]+2j*np.pi*frequencies[None,:])*time[:,None]) @ coefficients)
    explained = 1-float(np.mean((observed-past)**2)/max(float(np.mean(observed**2)),1e-20))
    result = audio.copy()
    result[onset:] -= (strength*estimate).astype(np.float32)
    return result,dict(partials=len(peaks),frequencies=frequencies.tolist(),explained_pre_energy=explained)
