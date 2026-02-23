import os
import numpy as np
from scipy.io import wavfile
from python_speech_features import mfcc
from pathlib import Path

def compute_nfft(sampling_rate, f_res=1):
    """
    Compute the optimal NFFT value based on the sampling rate and desired frequency resolution.
    
    Parameters:
    fs (float): Sampling rate in Hz.
    f_res (float): Desired frequency resolution in Hz.

    Returns:
    int: Optimal NFFT value (power of 2).
    """
    nfft = 2 ** int(np.ceil(np.log2(sampling_rate / f_res)))
    return nfft

class Config:
    """Container for MFCC extraction parameters used at inference time."""

    def __init__(self, mode='conv', nfilt=40, nfeat=20, nfft=None, rate=None):
        """Initialize audio-feature parameters."""
        self.mode = mode
        self.nfilt = nfilt
        self.nfeat = nfeat
        self.nfft = nfft if nfft else rate // 40
        self.rate = rate

def pad_mfcc(mfcc_features, max_len):
    """Pads MFCC features to the longest found length."""
    pad_width = max_len - mfcc_features.shape[1]
    return np.pad(mfcc_features, ((0, 0), (0, pad_width)), mode='constant')

X_dict = {}
y_dict = {}
config_dict = {}


def extract_mfcc_single(file_path, config, max_mfcc_len, _min, _max):
    """
    Extract MFCC features from a single audio file.

    Args:
        file_path (str): Path to the audio file.
        config (object): Configuration object containing MFCC parameters.
        max_mfcc_len (int): Maximum length of MFCC features from training.
        _min (float): Minimum value used for normalization in training.
        _max (float): Maximum value used for normalization in training.

    Returns:
        np.array: Processed MFCC feature array ready for model prediction.
    """
    if not os.path.exists(file_path) or os.stat(file_path).st_size == 0:
        raise ValueError(f"Invalid file: {file_path}")

    # Read audio file
    rate, wav = wavfile.read(file_path)
    if len(wav) == 0:
        raise ValueError("Empty audio file.")

    # Compute MFCC
    X_mfcc = mfcc(wav, rate, numcep=config.nfeat, nfilt=config.nfilt, nfft=config.nfft).T

    # Pad to match training max length
    X_mfcc = pad_mfcc(X_mfcc, max_mfcc_len)

    # Normalize using training min and max
    X_mfcc = (X_mfcc - _min) / (_max - _min)

    # Reshape for CNN input
    X_mfcc = X_mfcc.reshape(1, X_mfcc.shape[0], X_mfcc.shape[1], 1)

    return X_mfcc


if __name__ == '__main__':
    
    # Example usage for single file
    repo_root = Path(__file__).resolve().parent.parent
    file_path = repo_root / 'dataset' / 'audio' / 'untouched_audio' / '1a_M01T1L1C0D0.wav'
    config = Config(nfilt=40, nfeat=20, nfft=compute_nfft(48000), rate=48000)
    
    X_single = extract_mfcc_single(file_path, config, 233, -127.77810334218239, 82.62392272611731)
    print("X_single Shape:", X_single.shape)
