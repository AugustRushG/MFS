import os
import torchvision
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import random
import torchvision.transforms.functional as TF
import torchaudio
import torchaudio.transforms as T
from collections import defaultdict
from PIL import Image

from .audio_transform import AudioAugmentation


def one_hot_encode(labels, num_classes):
    """
    Convert a list of labels into a one-hot encoded tensor.
    
    Args:
        labels (list): A list of labels (either ints or strs).
        num_classes (int): The total number of classes.
    Returns:
        torch.Tensor: A tensor of shape (N, num_classes) with one-hot encoding.
    """
    try:
        int_labels = [int(label) for label in labels]
    except ValueError as e:
        raise ValueError("Labels must be convertible to int or provide a label2idx mapping.") from e
    int_labels = torch.tensor(int_labels, dtype=torch.long)
    return F.one_hot(int_labels, num_classes=num_classes).float()


def one_hot_encode_with_temporal_smoothing(labels, num_classes, adjacent_range=2, smoothing_decay=0.25):
    """
    Convert a list of frame-level labels into a one-hot encoded tensor with temporal smoothing for adjacent frames.
    
    For each frame:
      - If the frame is an event (label != 0), the one-hot encoding remains hard (1 for that class).
      - If the frame is background (label == 0) and an event appears within `adjacent_range` frames,
        then assign a soft label for the event. The probability for the event class is:
            p = max(0, 1 - d * smoothing_decay)
        where d is the minimum distance to an event frame.
        The remaining probability (1 - p) is evenly distributed among the other classes.
    
    Args:
        labels (list or array): A list of integer labels of length N, one per frame.
                                (Assume 0 is background and other integers are event classes.)
        num_classes (int): Total number of classes.
        adjacent_range (int): Number of frames on each side to consider for smoothing.
        smoothing_decay (float): Decay factor per frame away from an event.
                                  For example, 0.2 means 1 frame away gives 0.8 for the event class,
                                  2 frames away gives 0.6, etc.
    
    Returns:
        torch.Tensor: A tensor of shape (N, num_classes) where each row is a (possibly smoothed) one-hot vector.
    """
    N = len(labels)
    # Create a hard one-hot encoding first.
    hard = F.one_hot(torch.tensor(labels, dtype=torch.long), num_classes=num_classes).float()
    # We'll store our smoothed labels in 'out'. Start with the hard labels.
    out = hard.clone()
    
    for t in range(N):
        # If the current frame is already an event, keep it hard.
        if labels[t] != 0:
            continue
        
        # For a background frame, look for any adjacent event within the specified range.
        # We'll take the event that is closest.
        closest_d = None
        closest_event = None
        for d in range(1, adjacent_range + 1):
            # Check left neighbor
            if t - d >= 0 and labels[t - d] != 0:
                closest_d = d
                closest_event = labels[t - d]
                break  # Found the closest neighbor on the left.
            # Check right neighbor
            if t + d < N and labels[t + d] != 0:
                closest_d = d
                closest_event = labels[t + d]
                break  # Found the closest neighbor on the right.
        
        # If an adjacent event is found, update the soft label.
        if closest_event is not None:
            # Compute the probability for the event class at distance d.
            p = max(0, 1 - closest_d * smoothing_decay)
            # Create a new label vector with zeros.
            new_label = torch.zeros(num_classes)
            # Make cloest event to probability 
            new_label[closest_event] = p
            # Set rest of the probability to empty class
            new_label[0] = 1 - p
            out[t] = new_label
            
    return out

class ActionSpottingDataset(Dataset):
    def __init__(self, events_infor, label2idx, default_size=(3, 224, 224), transform=None, 
                 num_samples=None, mixup=True, smooth_labelling=True, eval=True):
        self.events_infor = events_infor
        self.transform = transform
        self.num_classes = len(label2idx)
        self.label2idx = label2idx
        self.default_size = default_size
        self.mixup = mixup
        self.eval = eval
        self.smooth_labelling = smooth_labelling

        if num_samples is not None:
            self.events_infor = self.events_infor[:num_samples]

    def __len__(self):
        return len(self.events_infor)
    
    def __uniform_sampling__(self):
        # randomly select a clip out of the range
        video_meta = random.choice(self.events_infor)
        frames_path = video_meta['frames']
        frame_labels = video_meta['event_labels']
        # Convert labels using label2idx
        frame_labels = [self.label2idx[label] for label in frame_labels]
        if self.smooth_labelling:
            one_hot_labels = one_hot_encode_with_temporal_smoothing(frame_labels, num_classes=self.num_classes)
        else:
            one_hot_labels = one_hot_encode(frame_labels, num_classes=self.num_classes)

        frames = []
        for frame_path in frames_path:
            if os.path.exists(frame_path):
                frame = torchvision.io.read_image(frame_path).float() / 255
            else:
                # create a blank image if the frame does not exist 
                frame = torch.zeros(*self.default_size)
            frames.append(frame)
        if self.transform:
            frames = [self.transform(frame) for frame in frames]
        frames = torch.stack(frames)

        return {'frames': frames, 'labels': one_hot_labels}

    def __mix_up__(self, clipx, clipy):
        """_summary_

        Args:
            clipx (_type_): _description_
            clip_y (_type_): _description_

        Returns:
            _type_: _description_
        """
        clipx_labels = clipx['labels']
        clipy_labels = clipy['labels']
        clipx_frames = clipx['frames']
        clipy_frames = clipy['frames']
        
        l = random.betavariate(0.2, 0.2)
        clipx_labels = clipx_labels * l
        clipy_labels = clipy_labels * (1-l)
        labels = clipx_labels + clipy_labels
        
        vclip = clipx_frames * l + clipy_frames*(1-l)
        return (vclip, labels)

    def __getitem__(self, index):
        if self.eval:
            video_name = self.events_infor[index]['video']
            start_frame = self.events_infor[index]['start_frame']
            end_frame = self.events_infor[index]['end_frame']
        frames_path = self.events_infor[index]['frames']
        frame_labels = self.events_infor[index]['event_labels']
        frame_labels = [self.label2idx[label] for label in frame_labels]

        frames = []
        for frame_path in frames_path:
            if os.path.exists(frame_path):
                frame = torchvision.io.read_image(frame_path).float() / 255
            else:
                # create a blank image if the frame does not exist 
                frame = torch.zeros(*self.default_size)
            frames.append(frame)
        # Apply augmentation
        if self.transform:
            frames = [self.transform(frame) for frame in frames]

        # Stack frames to get a tensor of shape (num_frames, C, H, W)
        frames = torch.stack(frames)
      
        if self.eval or self.smooth_labelling==False:
            one_hot_labels = one_hot_encode(frame_labels, num_classes=self.num_classes)
        else:
            one_hot_labels = one_hot_encode_with_temporal_smoothing(frame_labels, num_classes=self.num_classes)

        data = {'frames': frames, 'labels': one_hot_labels}
        if self.eval==False and self.mixup:
            data2 = self.__uniform_sampling__()
            frames, one_hot_labels = self.__mix_up__(data, data2)
            data = {'frames': frames, 'labels': one_hot_labels}
        elif self.eval:
            data = {'frames': frames, 'labels': one_hot_labels, 'video_name': video_name, 'start_frame': start_frame, 'end_frame': end_frame}
        return data

     
    

class SupervisedContrastiveLearningDataset(Dataset):
    def __init__(self, events_infor, label2idx, audio=False, default_size=(3, 224, 224), supconloss=True, transform=None, num_samples=None, eval=True):
        self.events_infor = events_infor
        self.transform = transform
        self.num_classes = len(label2idx)
        self.label2idx = label2idx
        self.default_size = default_size
        self.audio_default_size = (1, 224, 224)
        self.eval = eval
        self.supconloss = supconloss
        self.audio = audio

        if num_samples is not None:
            self.events_infor = self.events_infor[:num_samples]
        
        self.label2indices = defaultdict(list)
        for idx, info in enumerate(self.events_infor):
            label = self.label2idx[info['event_label'][1]]
            self.label2indices[label].append(idx)

    def __len__(self):
        return len(self.events_infor)
    


    def __get_positive_pair__(self, index):
        base_sample = self.__get_one__(index)
        base_label = base_sample[-1]  # label is last

        candidates = self.label2indices[base_label]
        pos_index = random.choice([i for i in candidates if i != index])
        pos_sample = self.__get_one__(pos_index)
   
        return base_sample, pos_sample, 1

    def __get_negative_pair__(self, index):
        base_sample = self.__get_one__(index)
        base_label = base_sample[-1]

        # Choose a random label that is different
        neg_label = random.choice([lbl for lbl in self.label2indices if lbl != base_label])
        neg_index = random.choice(self.label2indices[neg_label])

        neg_sample = self.__get_one__(neg_index)
        
        return base_sample, neg_sample, 0

    def __get_one__(self, index):
        info = self.events_infor[index]
        if 'empty_frame_paths' in info:
            empty_frame_paths = info['empty_frame_paths']
            frame_path = random.choice(empty_frame_paths)
        else:
            frame_path = self.events_infor[index]['frame']
        sport_label = self.events_infor[index]['event_label'][0]
        frame_label = self.events_infor[index]['event_label'][1]
        frame_label = self.label2idx[frame_label]

        if os.path.exists(frame_path):
            frame = Image.open(frame_path).convert("RGB")
        else:
            # create a blank image if the frame does not exist 
            C, H, W = self.default_size
            frame = Image.new("RGB", (W, H), color=(0, 0, 0))

        augment_frame = frame
        if self.transform:
            frame = self.transform(frame)
            augment_frame = self.transform(augment_frame)
        

        frames = torch.stack([frame, augment_frame], dim=0)
        
        return {'frames': frames, 'sport_label':sport_label, 'label': frame_label}


    def __getitem__(self, index):
        if self.supconloss == True:
            return self.__get_one__(index)
        else:
            if random.random() < 0.5:
                return self.__get_positive_pair__(index)
            else:
                return self.__get_negative_pair__(index)

class TemporalSupervisedContrastiveLearningDataset(Dataset):
    def __init__(self, events_infor, label2idx, default_size=(3, 224, 224), supconloss=True, transform=None, num_samples=None, eval=True):
        self.events_infor = events_infor
        self.transform = transform
        self.num_classes = len(label2idx)
        self.label2idx = label2idx
        self.default_size = default_size
        self.audio_default_size = (1, 224, 224)
        self.eval = eval
        self.supconloss = supconloss

        if num_samples is not None:
            self.events_infor = self.events_infor[:num_samples]
        
        self.label2indices = defaultdict(list)
        for idx, info in enumerate(self.events_infor):
            label = self.label2idx[info['event_label'][1]]
            self.label2indices[label].append(idx)

    def __len__(self):
        return len(self.events_infor)
    
    def __get_positive_pair__(self, index):
        base_sample = self.__get_one__(index)
        base_label = base_sample[-1]  # label is last

        candidates = self.label2indices[base_label]
        pos_index = random.choice([i for i in candidates if i != index])
        pos_sample = self.__get_one__(pos_index)
   
        return base_sample, pos_sample, 1

    def __get_negative_pair__(self, index):
        base_sample = self.__get_one__(index)
        base_label = base_sample[-1]

        # Choose a random label that is different
        neg_label = random.choice([lbl for lbl in self.label2indices if lbl != base_label])
        neg_index = random.choice(self.label2indices[neg_label])

        neg_sample = self.__get_one__(neg_index)
        
        return base_sample, neg_sample, 0

    def __get_one__(self, index):
       
        frame_paths = self.events_infor[index]['frame_paths']
        sport_label = self.events_infor[index]['event_label'][0]
        frame_label = self.events_infor[index]['event_label'][1]
        frame_label = self.label2idx[frame_label]

        frames = []
        for frame_path in frame_paths:
            if os.path.exists(frame_path):
                frame = Image.open(frame_path).convert("RGB")
            else:
                # create a blank image if the frame does not exist 
                C, H, W = self.default_size
                frame = Image.new("RGB", (W, H), color=(0, 0, 0))
            frames.append(frame)

        second_view_frames = frames.copy()
        if self.transform:
            frames = self.transform(frames)
            second_view_frames = self.transform(second_view_frames)
        
        frames = torch.stack(frames, dim=0) # [T, C, H, W]
        second_view_frames = torch.stack(second_view_frames, dim=0) # [T, C, H, W]
        total_frames = torch.stack([frames, second_view_frames], dim=0) #[2, T, C, H, W]
        
        return {'frames': total_frames, 'sport_label':sport_label, 'label': frame_label}


    def __getitem__(self, index):
        if self.supconloss == True:
            return self.__get_one__(index)
        else:
            if random.random() < 0.5:
                return self.__get_positive_pair__(index)
            else:
                return self.__get_negative_pair__(index)



def test_dataset():
    from configs.configs import parse_configs
    from .data_utils import read_datalist_tennis
    configs = parse_configs()
    data_list = read_datalist_tennis(data_path=configs.tennis_dir, dataset_type='train')
    dataset = ActionSpottingDataset(data_list, label2idx=configs.tennis_label2idx, mixup=True, smooth_labelling=False, eval=False)
    print(f"Frame tensor shape: {dataset[0]['frames'].shape}")
    print(f"Label tensor shape: {dataset[0]['labels'].shape}")

if __name__ == "__main__":
    test_dataset()