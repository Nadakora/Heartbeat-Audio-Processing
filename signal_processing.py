import numpy as np
from scipy.signal import butter, sosfiltfilt


def generate_ppg_signal(duration=15,sampling_rate=100):
    
    t = np.arange(0, duration, 1 / sampling_rate)
    
    heart_rate = 75
    frequency = heart_rate / 60
    
    signal = (
        1.0
        + 0.4 * np.sin(2 * np.pi * frequency * t)
        + 0.08 * np.sin(4 * np.pi * frequency * t)
    )
    
    noise = 0.08 * np.random.normal(size=len(t))
    
    ppg_signal = signal + noise
    
    return t, ppg_signal, sampling_rate


def apply_bandpass_filter(signal, sampling_rate):
    
    low_cutoff = 0.5
    high_cutoff = 4.0
    
    sos = butter(
        4,
        [low_cutoff, high_cutoff],
        btype ="bandpass",
        fs=sampling_rate,
        output="sos"
    )
    
    filtered_signal = sosfiltfilt(sos, signal)
    
    return filtered_signal