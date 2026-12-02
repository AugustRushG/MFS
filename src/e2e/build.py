from .e2e_model import OwnE2EModel
from .uglf_model import UGLFModel
from .io import load_json


MODEL_CHOICES = ['own_e2e', 'uglf']


def build_model(model_choice, config_path, num_classes, clip_len=None,
                device='cuda'):
    """
    Build a model from a JSON config. `num_classes` excludes background.
    `clip_len` overrides the clip length in the config when given.

    Returns the model and the (updated) config.
    """
    config = load_json(config_path)
    if clip_len is not None:
        config['num_frames_clip'] = clip_len

    config['num_classes'] = num_classes + 1
    if model_choice == 'own_e2e':
        return OwnE2EModel(config, device=device), config
    if model_choice == 'uglf':
        return UGLFModel(config, device=device), config
    raise ValueError('Unknown model: {}'.format(model_choice))
