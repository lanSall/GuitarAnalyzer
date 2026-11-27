"""Offline phase-coherent extrapolation of stable pre-attack partials."""
import numpy as np

SR = 48000
PRE = round(.17*SR)
FFT = 65536


def cancel_ringing(audio, onset_s=.2, strength=.8):
    """Estimate old partials without using post-attack audio to fit them.

    This probe does not assert that every fitted component is a physical string.
    The extrapolation may be poor for noisy/unstable tails; keep the raw view.
    """
    onset = round(onset_s*SR)
    if onset < PRE or len(audio) < onset:
        raise ValueError('Need 170 ms of history')
    before = np.asarray(audio[onset-PRE:onset],np.float64)
    magnitude = abs(np.fft.rfft(before*np.hanning(PRE),FFT))
    bins = np.arange(1,len(magnitude)-1)
    candidates = bins[(magnitude[1:-1] > magnitude[:-2]) & (magnitude[1:-1] >= magnitude[2:]) &
                      (bins*SR/FFT >= 60) & (bins*SR/FFT <= 7000)]
    candidates = sorted(candidates,key=lambda i:magnitude[i],reverse=True)
    peaks = []
    for index in candidates:
        if magnitude[index] < max(float(magnitude.max())*.01,1e-9):
            break
        values = np.log(magnitude[index-1:index+2]+1e-15)
        denominator = values[0]-2*values[1]+values[2]
        delta = .5*(values[0]-values[2])/denominator if denominator < -1e-12 else 0.
        frequency = (index+np.clip(delta,-.5,.5))*SR/FFT
        if all(abs(frequency-f)>8 for f in peaks):
            peaks.append(frequency)
        if len(peaks) == 24:
            break
    if not peaks:
        return np.asarray(audio,np.float32).copy(),dict(partials=0)
    frequencies = np.asarray(peaks)
    # 16 kHz fitting still represents every selected frequency below 7 kHz.
    time = (np.arange(0,PRE,3)-PRE)/SR
    observed = before[::3]
    halves = [time < -.085,time >= -.085]
    def fit(freq):
        phase = 2*np.pi*time[:,None]*freq[None,:]
        design = np.c_[np.cos(phase),np.sin(phase)]
        coefficients = [np.linalg.lstsq(design[h],observed[h],rcond=1e-4)[0] for h in halves]
        n = len(freq)
        return [c[:n]-1j*c[n:] for c in coefficients]
    first,second = fit(frequencies)
    correction = np.angle(second/(first+1e-15))/(2*np.pi*.085)
    frequencies += np.clip(correction,-3,3)
    first,second = fit(frequencies)
    rate = np.clip(np.log((abs(second)+1e-12)/(abs(first)+1e-12))/.085,-12,0)
    future = np.arange(len(audio)-onset)/SR
    coefficients = second*np.exp(rate*.0425)
    estimate = np.real(np.exp((rate[None,:]+2j*np.pi*frequencies[None,:])*future[:,None]) @ coefficients)
    past = np.real(np.exp((rate[None,:]+2j*np.pi*frequencies[None,:])*time[:,None]) @ coefficients)
    explained = 1-float(np.mean((observed-past)**2)/max(float(np.mean(observed**2)),1e-20))
    result = np.asarray(audio,np.float32).copy()
    result[onset:] -= (strength*estimate).astype(np.float32)
    return result,dict(partials=len(peaks),frequencies=frequencies.tolist(),explained_pre_energy=explained)
