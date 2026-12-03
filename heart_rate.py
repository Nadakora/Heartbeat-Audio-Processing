import numpy as np
from scipy.signal import find_peaks

def calculate_heart_rate(signal, sampling_rate):
    
    # Minimum distance between peaks
    min_distance = int(0.4 * sampling_rate)
    
    # Detect peaks
    peaks, properties = find_peaks(
        signal,
        distance=min_distance,
        prominence=0.2
    )
    
    # Calculate time between peaks
    peak_intervals = np.diff(peaks) / sampling_rate
    
    if len(peak_intervals) == 0:
        return 0, peaks
    
    # Calculate BPM
    heart_rate = 60 / np.median(peak_intervals) 
    
    return round(heart_rate, 2), peaks