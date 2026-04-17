import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from scipy.signal import hilbert

# 1. Load and Normalize
fs, audio = wav.read("c 301.wav")

# Convert to float if necessary (scipy reads 16-bit PCM as integers)
if audio.dtype != np.float32:
    audio = audio.astype(np.float32) / 32768.0

# 2. Dynamic Thresholding based on Noise Floor
# We assume the first 100ms is just background noise
noise_sample = audio[:int(fs * 0.4)]
noise_floor = np.max(np.abs(noise_sample))
threshold = noise_floor * 5  # Set trigger to 5x the noise peak

# Find impulse start
try:
    start_idx = np.where(np.abs(audio) > threshold)[0][0]
except IndexError:
    print("Threshold never exceeded. Check your recording or noise floor.")
    start_idx = 0

rir = audio[start_idx:]
rir = rir / np.max(np.abs(rir)) # Re-normalize to 0dB peak

# 3. Smoothing the Signal (Hilbert Transform)
# This creates an envelope rather than raw oscillations
analytic_signal = hilbert(rir)
amplitude_envelope = np.abs(analytic_signal)

# 4. Schroeder Integration
energy = np.flip(np.cumsum(np.flip(amplitude_envelope**2)))
edc_db = 10 * np.log10(energy / np.max(energy) + 1e-10)

# 5. T30 Calculation 
# RE-DEFINE 't' here to ensure it matches the length of edc_db exactly
t = np.arange(len(edc_db)) / fs

# Now find the indices within this specific time/energy range
idx = np.where((edc_db < -5) & (edc_db > -35))[0]

# ... (rest of the code)

if len(idx) > 10:
    # Linear Fit
    p = np.polyfit(t[idx], edc_db[idx], 1)
    # RT60 is the time to drop 60dB. 
    # Since we measured a 30dB drop, the slope handles the extrapolation.
    rt60 = -60 / p[0]
    
    
    print(f"Calculated RT60: {rt60:.2f} seconds")

else:
    print("Could not find a clean 30dB decay. Try a louder clap or quieter room.")


# Window 1: Raw Audio
plt.figure("Untreated Audio Waveform", figsize=(8, 5))
t_full = np.arange(len(audio)) / fs
plt.plot(t_full, audio, color='gray', alpha=0.6, label="Raw Recording")
plt.axvline(start_idx / fs, color='red', linestyle='--', label="Detected Start")
plt.ylabel("Amplitude")
plt.xlim([(start_idx/fs)-0.5,(start_idx/fs)+1])
plt.xlabel("Time (s)")
plt.title("Untreated Audio Waveform (Raw)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

# Window 2: Acoustic Analysis
plt.figure("Decay Analysis", figsize=(8, 5))
t_decay = np.arange(len(edc_db)) / fs
plt.plot(t_decay, edc_db, label="Energy Decay Curve (EDC)", linewidth=2)

if len(idx) > 10:
    fit_line = p[0] * t_decay[idx] + p[1]
    plt.plot(t_decay[idx], fit_line, 'r--', label=f"Linear Fit (RT60={rt60:.2f}s)", linewidth=2)

plt.axhline(-5, color='g', linestyle=':', label="-5dB Start")
plt.axhline(-35, color='orange', linestyle=':', label="-35dB End")
plt.ylim([-70, 5]) 
plt.ylabel("Decay (dB)")
plt.xlabel("Time (s)")
plt.title("Processed Decay Analysis (T30 Method)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)


plt.show()
