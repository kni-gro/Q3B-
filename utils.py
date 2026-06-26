# utils.py
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter
import librosa

def find_peaks(Sxx, threshold_percent=93):
    Sxx_log = 10 * np.log10(Sxx + 1e-10)
    neighborhood = np.ones((3, 3))
    local_max = maximum_filter(Sxx_log, footprint=neighborhood) == Sxx_log
    thresh = np.percentile(Sxx_log, threshold_percent)
    peaks = local_max & (Sxx_log > thresh)
    return peaks, Sxx_log

def create_hashes(peaks, t, f, max_delta_t=8, max_hashes=1500):
    hashes = []
    peak_indices = np.argwhere(peaks)
    if len(peak_indices) > 800:
        peak_indices = peak_indices[::(len(peak_indices)//400)]
    for i in range(len(peak_indices)):
        y1, x1 = peak_indices[i]
        f1 = int(round(f[y1]))
        t1 = t[x1]
        for j in range(i+1, min(i+12, len(peak_indices))):
            y2, x2 = peak_indices[j]
            f2 = int(round(f[y2]))
            t2 = t[x2]
            delta_t = int(round((t2 - t1) * 100))
            if 0 < delta_t <= max_delta_t * 100:
                hashes.append((f1, f2, delta_t))
        if len(hashes) > max_hashes:
            break
    return hashes[:max_hashes]

def match_song(y_q, sr_q, database):
    f_q, t_q, Sxx_q = signal.spectrogram(y_q, fs=sr_q, nperseg=1024, noverlap=512, window='hann')
    peaks_q, _ = find_peaks(Sxx_q)
    hashes_q = create_hashes(peaks_q, t_q, f_q)
    
    best_song = "No Match"
    best_score = 0
    for song_name, song_hashes in database.items():
        offsets = [hq[2] - hs[2] for hq in hashes_q for hs in song_hashes 
                   if hq[0] == hs[0] and hq[1] == hs[1]]
        if offsets:
            unique, counts = np.unique(offsets, return_counts=True)
            max_count = counts.max()
            if max_count > best_score:
                best_score = max_count
                best_song = song_name
    return best_song, best_score 
