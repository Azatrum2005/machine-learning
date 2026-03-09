import numpy as np
import matplotlib.pyplot as plt

# # Create a sample signal
sample_rate = 100  # Hz
duration = 10     # seconds
t = np.linspace(-duration/2, duration/2, int(sample_rate * duration), endpoint=False)

pulse_width = 1     # seconds  (total width of the pulse)
amplitude = 1.0      # height of pulse

# Create square pulse centered at t = 0
signal = amplitude * ((t >= -pulse_width/2) & (t <= pulse_width/2)).astype(float)
# Create a signal with 50Hz and 120Hz components
# signal = 5*np.cos(t)*np.exp(-np.power(t,2)/100) # np.ones(t.shape) 0.7 * np.sin(2 * np.pi * 50 * t) + np.cos(2 * np.pi * 120 * t)

# Perform FFT
fft_result = np.fft.fft(signal)
print(fft_result)
# Get the frequencies corresponding to the FFT result
n = len(signal)
print(n)
freqs = np.fft.fftfreq(n, d=1/sample_rate)
# freqs = np.fft.fftshift(freqs)
# freqs = np.concatenate((freqs[:n//100],freqs[n//2:n//2+n//100]))
print(freqs)
inverse = np.fft.irfft(fft_result, n)

# Plot the results
plt.figure(figsize=(12, 6))
plt.subplot(311)
plt.plot(t, signal)
plt.title('Time Domain Signal')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')

plt.subplot(312)
plt.plot(freqs[:n//2],np.abs(fft_result[:n//2])*2/n)
# plt.stem(freqs[:n//2], np.abs(fft_result[:n//2]) * 2/n, 'b', markerfmt=" ", basefmt="-b")
plt.title('Frequency Domain (FFT)')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Magnitude')

plt.subplot(313)
plt.plot(t, inverse)
plt.title('Time Domain FFT Inverse')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.tight_layout()
plt.show()

# For real-valued input signals, we can use the more efficient rfft
# fs = 1000
# t = np.linspace(0, 1, fs, endpoint=False)
# signal = 0.7 * np.sin(2 * np.pi * 60 * t) + 0.3 * np.cos(2 * np.pi * 150 * t)

# # Compute real FFT (only returns positive frequencies)
# rfft_result = np.fft.rfft(signal)
# freqs = np.fft.rfftfreq(len(signal), d=1/fs)

# # Compute inverse
# reconstructed = np.fft.irfft(rfft_result, n=len(signal))

# # Plot results
# plt.figure(figsize=(12, 8))
# plt.subplot(3, 1, 1)
# plt.plot(t, signal)
# plt.title("Original Signal")

# plt.subplot(3, 1, 2)
# plt.plot(freqs, np.abs(rfft_result))
# plt.title("Real FFT Magnitude Spectrum")

# plt.subplot(3, 1, 3)
# plt.plot(t, reconstructed)
# plt.title("Reconstructed Signal (irfft)")
# plt.tight_layout()
# plt.show()