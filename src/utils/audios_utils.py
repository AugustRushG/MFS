import torchaudio
import torchaudio.transforms as T
import torch
import matplotlib.pyplot as plt
import numpy as np
import subprocess 
import cv2


def compute_log_mel(audio_path, sr=22050, n_fft=2048, hop_length=512, n_mels=128):
    """
    Computes the log-mel spectrogram for a given audio file using torchaudio.
    
    Args:
        audio_path (str): Path to the audio file.
        sr (int): Desired sample rate. If the file's sample rate is different, it will be resampled.
        n_fft (int): FFT window size.
        hop_length (int): Number of samples between successive frames.
        n_mels (int): Number of mel bands.
        
    Returns:
        log_mel_spec (np.ndarray): Log-mel spectrogram (in dB), shape (n_mels, time)
        sr (int): The sample rate used.
    """
    # Load the audio file. waveform shape: (channels, n_samples)
    waveform, orig_sr = torchaudio.load(audio_path)
    
    # If the original sample rate is different from desired, resample.
    if orig_sr != sr:
        resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=sr)
        waveform = resampler(waveform)
    
    # Create a MelSpectrogram transform.
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    
    # Compute the mel spectrogram. Resulting shape: (channels, n_mels, time)
    mel_spec = mel_transform(waveform)
    
    # If the audio has more than one channel, average them to create a mono signal.
    if mel_spec.shape[0] > 1:
        mel_spec = mel_spec.mean(dim=0, keepdim=True)
    
    # Convert the mel spectrogram to a log scale (dB).
    db_transform = torchaudio.transforms.AmplitudeToDB(stype='power')
    log_mel_spec = db_transform(mel_spec)
    
    # Remove the channel dimension (if it's 1) so that output shape is (n_mels, time)
    log_mel_spec = log_mel_spec.squeeze(0)
    
    # Convert to numpy array if needed (for compatibility with other libraries).
    return log_mel_spec.numpy(), sr

def plot_multiple_log_mel(log_mels, sr, n_fft=2048, hop_length=512, n_mels=128,
                          title_prefix="", output_image_path=None):
    """
    Computes and plots a set of log-mel spectrograms (one per audio file) in subplots.
    
    Args:
        log_mels (list): List of audio files.
        sr (int): Sample rate to use (should match what compute_log_mel expects).
        n_fft (int): FFT window size (passed to compute_log_mel).
        hop_length (int): Hop length (passed to compute_log_mel).
        n_mels (int): Number of mel bands.
        title_prefix (str): Prefix to use on each subplot's title.
        output_image_path (str): If provided, save the resulting figure to this path.
    """

    num_plots = len(log_mels)
    if num_plots == 0:
        print("No audio data to plot.")
        return

    # For simplicity, we'll stack them vertically.
    fig, axes = plt.subplots(num_plots, 1, figsize=(10, 3 * num_plots))
    # If there's only one, wrap it in a list.
    if num_plots == 1:
        axes = [axes]

    for i, log_mel in enumerate(log_mels):
        # Compute a time axis.
        t_max = log_mel.shape[1] * hop_length / sr
        extent = [0, t_max, 0, log_mel.shape[0]]
        axes[i].imshow(log_mel, aspect='auto', origin='lower', extent=extent)
        axes[i].set_title(f"{title_prefix} Sample {i}")
        axes[i].set_xlabel("Time (s)")
        axes[i].set_ylabel("Mel Bin")
        plt.colorbar(axes[i].images[0], ax=axes[i], format='%+2.0f dB')
        
    plt.tight_layout()
    
    if output_image_path:
        plt.savefig(output_image_path)
        print(f"Saved combined spectrogram image to {output_image_path}")
    else:
        plt.show()
    plt.close()


def extract_audio_paths(data_list, event_label, max_samples=5):
    audio_paths = []
    for data in data_list:
        if data['event_label'] == event_label:
            # We assume each 'audios' list contains paths for different frames, e.g., choose index 'frame_index'
            audio_paths.append(data['audios'])
            if len(audio_paths) >= max_samples:
                break
    return audio_paths


def combine_wav_files(wav_paths, target_sample_rate=None):
    """
    Combines multiple WAV files (each representing a short audio snippet) into one continuous waveform.
    
    Args:
        wav_paths (list of str): List of paths to WAV files. They should be in sequential order.
        target_sample_rate (int, optional): If provided, each WAV will be resampled to this rate.
        
    Returns:
        combined_waveform (Tensor): A 2D Tensor of shape (channels, total_samples) representing the combined audio.
        sample_rate (int): The common sample rate used.
    """
    combined_waveforms = []
    common_sr = None

    for path in wav_paths:
        try:
            waveform, sr = torchaudio.load(path)
        except Exception as e:
            print(f"Error loading audio from {path}: {e}. Returning mask tensor.")
            waveform, sr = torch.zeros((1, target_sample_rate)), target_sample_rate
        # Set the common sample rate the first time, if not provided.
        if target_sample_rate is None:
            target_sample_rate = sr
        # Check: if the sample rate of the current file is different, resample.
        if sr != target_sample_rate:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sample_rate)
            waveform = resampler(waveform)
        combined_waveforms.append(waveform)
        
    # Optionally, if there are multiple channels and you want mono, you can average over channels:
    combined_waveforms = [w.mean(dim=0, keepdim=True) for w in combined_waveforms]
    
    # Concatenate along the time axis (dim=1)
    combined_waveform = torch.cat(combined_waveforms, dim=1)
    
    return combined_waveform, target_sample_rate



def waveform_to_logmel(waveform, sample_rate, n_fft=2048, hop_length=512, n_mels=128):
    """
    Converts a waveform to a log-mel spectrogram.
    
    Args:
        waveform (Tensor): Audio waveform (shape [channels, total_samples]).
        sample_rate (int): Sample rate of the audio.
        n_fft (int): FFT window size.
        hop_length (int): Number of samples between successive frames.
        n_mels (int): Number of mel frequency bins.
        
    Returns:
        log_mel (Tensor): Log-mel spectrogram of shape (n_mels, time)
    """
    # Create the mel spectrogram transform.
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    # Compute mel spectrogram.
    mel_spec = mel_transform(waveform)
    
    # If multiple channels, average them to get mono.
    if mel_spec.shape[0] > 1:
        mel_spec = mel_spec.mean(dim=0, keepdim=True)
    
    # Convert to log scale (decibels).
    db_transform = torchaudio.transforms.AmplitudeToDB(stype='power')
    log_mel = db_transform(mel_spec)
    
    # Squeeze the channel dimension if it's 1 (resulting shape becomes [n_mels, time])
    log_mel = log_mel.squeeze(0)
    
    return log_mel



def save_waveform(waveform, sample_rate, output_path):
    """
    Saves an audio waveform to a WAV file.
    
    Args:
        waveform (Tensor): A 2D tensor of shape (channels, num_samples) representing the audio.
        sample_rate (int): The sample rate to use (in Hz).
        output_path (str): The file path to save the audio (should end in ".wav").
    """
    # Ensure the waveform is on CPU and is a float tensor.
    if waveform.device.type != 'cpu':
        waveform = waveform.cpu()
    waveform = waveform.type(torch.float32)
    
    # Save the waveform to the specified path.
    torchaudio.save(output_path, waveform, sample_rate)
    print(f"Saved waveform to {output_path}")


def has_audio(filename):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "format=nb_streams", "-of",
                             "default=noprint_wrappers=1:nokey=1", filename],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT)
    return (int(result.stdout) -1)

def print_meta_data(video_path):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
    else:
        # Get basic video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

        # Try to get audio sample rate - note: this property may not always work.
        audio_sample_rate = cap.get(cv2.CAP_PROP_AUDIO_SAMPLES_PER_SECOND)

        print("Video FPS:", fps)
        print("Total frames:", frame_count)
        print("Resolution:", f"{int(width)}x{int(height)}")
        print("Audio sample rate (if available):", audio_sample_rate)

    cap.release()
    return 