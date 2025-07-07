import torch
import torchaudio
import random

class AudioAugmentation:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate

    def time_shift(self, waveform, shift_limit=0.2):
        shift = int(random.uniform(-shift_limit, shift_limit) * waveform.size(1))
        return torch.roll(waveform, shifts=shift, dims=1)

    def add_noise(self, waveform, noise_level=0.005):
        noise = torch.randn_like(waveform) * noise_level
        return waveform + noise

    def change_pitch(self, waveform, n_steps=2):
        return torchaudio.transforms.Resample(
            orig_freq=self.sample_rate,
            new_freq=self.sample_rate * (2 ** (n_steps / 12))
        )(waveform)

    def change_speed(self, waveform, speed_factor=1.2):
        return torchaudio.transforms.Resample(
            orig_freq=self.sample_rate,
            new_freq=int(self.sample_rate * speed_factor)
        )(waveform)

    def apply_augmentations(self, waveform, augmentations):
        for augmentation in augmentations:
            waveform = augmentation(waveform)
        return waveform