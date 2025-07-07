import torch
import os
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
from torchvision.transforms import AutoAugment, AutoAugmentPolicy

from .transform import TemporalTransform
from .dataset import ActionSpottingDataset, SupervisedContrastiveLearningDataset, TemporalSupervisedContrastiveLearningDataset
from e2e.dataset import DATASETS, load_classes
from e2e.frame import ActionSpotDataset, ActionSpotVideoDataset
from .e2e_transform import SeedableRandomSquareCrop
from .data_utils import (
    read_datalist_tennis,
    read_datalist_tennis_eval,
    read_datalist_fs,
    read_datalist_fs_eval,
    read_datalist_tta,
    read_contra_tennis,
    read_contra_tt,
    read_contra_soccer,
    read_contra_tta,
    read_contra_fs,
)
from .temporal_data_utils import (
    read_temporal_contra_tennis,
    read_temporal_contra_tt,
    read_temporal_contra_soccer,
    read_temporal_contra_fs,
)
        
def create_train_val_dataloader(configs):
    """Create dataloader for training and validate"""
    train_transform = T.Compose([
        SeedableRandomSquareCrop(224),
        T.RandomApply([T.ColorJitter(hue=0.2)], p=0.25),
        T.RandomApply([T.ColorJitter(saturation=(0.7, 1.2))], p=0.25),
        T.RandomApply([T.ColorJitter(brightness=(0.7, 1.2))], p=0.25),
        T.RandomApply([T.ColorJitter(contrast=(0.7, 1.2))], p=0.25),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.GaussianBlur(kernel_size=5)], p=0.25),
        T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
    )

    # train_transform = TemporalTransform(train_transform)

    if configs.dataset_choice == 'tennis':
        data_path = configs.tennis_dir
        event_dict = configs.tennis_label2idx
        train_data_list = read_datalist_tennis(data_path=data_path, dataset_type='train', num_frames=configs.num_frames_clip)
    elif configs.dataset_choice == 'fs_comp':
        event_dict = configs.fs_label2idx
        train_data_list = read_datalist_fs(split='comp', dataset_type='train', num_frames=configs.num_frames_clip)
    elif configs.dataset_choice == 'fs_perf':
        event_dict = configs.fs_label2idx
        train_data_list = read_datalist_fs(split='perf', dataset_type='train', num_frames=configs.num_frames_clip)
    elif configs.dataset_choice == 'tta':
        event_dict = configs.tta_label2idx
        train_data_list = read_datalist_tta(data_path='../data/tta_event', dataset_type='train', num_frames=configs.num_frames_clip)

    train_dataset = ActionSpottingDataset(train_data_list, label2idx=event_dict, transform=train_transform, 
                                          num_samples=configs.num_samples, mixup=configs.mixup, eval=False, 
                                          smooth_labelling=configs.smooth_labelling)
    train_sampler = None
    if configs.num_samples is not None:
        subset_size = configs.num_samples
        indices = torch.randperm(len(train_dataset))[:subset_size]
        train_dataset = Subset(train_dataset, indices)
    if configs.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, batch_size=configs.batch_size, shuffle=(train_sampler is None),
                                  pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=train_sampler)

    val_dataloader = None
    if not configs.no_val:
        val_transform = T.Compose([
            T.CenterCrop((224, 224)),
            T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
        )
        # val_transform = TemporalTransform(val_transform)

        if configs.dataset_choice == 'tennis':
            val_data_list = read_datalist_tennis_eval(data_path=data_path, dataset_type='val', num_frames=configs.num_frames_clip, overlap_rate=configs.overlap_rate)
        elif configs.dataset_choice == 'fs_comp':
            val_data_list = read_datalist_fs(split='comp', dataset_type='val', num_frames=configs.num_frames_clip)
        elif configs.dataset_choice == 'fs_perf':
            val_data_list = read_datalist_fs(split='perf', dataset_type='val', num_frames=configs.num_frames_clip)
        elif configs.dataset_choice == 'tta':
            val_data_list = read_datalist_tta(data_path='../data/tta_event', dataset_type='val', num_frames=configs.num_frames_clip)

        val_sampler = None
        val_dataset = ActionSpottingDataset(val_data_list, label2idx=event_dict, transform=val_transform, 
                                            mixup=False, smooth_labelling=False, eval=True)
        if configs.num_samples is not None:
            subset_size = configs.num_samples
            indices = torch.randperm(len(val_dataset))[:subset_size]
            val_dataset = Subset(val_dataset, indices)
        if configs.distributed:
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
        val_dataloader = DataLoader(val_dataset, batch_size=configs.batch_size, shuffle=False,
                                    pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=val_sampler)

    return train_dataloader, val_dataloader, train_sampler

def create_test_dataloader(configs):
    if configs.dataset_choice == 'tennis':
        data_path = configs.tennis_dir
        event_dict = configs.tennis_label2idx

    test_transform = T.Compose([
        T.CenterCrop((224, 224)),
        T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
    )

    # test_transform = TemporalTransform(test_transform)

    test_data_list = read_datalist_tennis_eval(data_path=data_path, dataset_type='test', num_frames=configs.num_frames_clip, overlap_rate=configs.overlap_rate)
    test_dataset = ActionSpottingDataset(test_data_list, label2idx=event_dict, transform=test_transform, 
                                         mixup=False, smooth_labelling=False, eval=True)
    test_sampler = None
    if configs.distributed:
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=configs.batch_size, shuffle=False,
                                    pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=test_sampler)
    
    return test_dataloader

def create_train_val_dataloader_contrastive(configs):
    """Create dataloader for training and validate"""

    train_transform = T.Compose([
        T.RandomResizedCrop((224,224), scale=(0.8, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.AutoAugment(AutoAugmentPolicy.IMAGENET),
        T.ToTensor(), 
        T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
    )

    if configs.dataset_choice == 'tennis':
        data_path = configs.tennis_dir
        event_dict = configs.contrastive_label2idx

    num_frames = configs.num_frames
    tennis_list = read_contra_tennis(data_path=data_path, dataset_type='train', num_frame=num_frames)
    fs_comp_list = read_contra_fs(split='comp', dataset_type='train', num_frame=num_frames)
    fs_perf_list = read_contra_fs(split='perf', dataset_type='train', num_frame=num_frames)
    tt_list = read_contra_tt(game_list=configs.tt_train_game_list, data_path='../data/tt', dataset_type='training', num_frame=num_frames)
    soccer_ball_list = read_contra_soccer(data_path='../data/soccernet_ball/spotting-ball-2023', dataset_type='train', num_frame=num_frames)

    tt_train_list, tt_val_list = train_test_split(tt_list, test_size=0.2, random_state=configs.seed)
    
    train_data_list = tennis_list + tt_train_list + soccer_ball_list + fs_comp_list + fs_perf_list

    train_dataset = SupervisedContrastiveLearningDataset(train_data_list, label2idx=event_dict, transform=train_transform, num_samples=configs.num_samples, eval=False, audio=configs.audio)
    train_sampler = None
    if configs.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, batch_size=configs.batch_size, shuffle=(train_sampler is None),
                                  pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=train_sampler)

    val_dataloader = None
    if not configs.no_val:
        val_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(), 
            T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
        )
        
        soccer_ball_val_list = read_contra_soccer(data_path='../data/soccernet_ball/spotting-ball-2023', dataset_type='valid', num_frame=num_frames)
        tennis_val_list = read_contra_tennis(data_path=data_path, dataset_type='val', num_frame=num_frames)
        fs_val_comp_list = read_contra_fs(split='comp', dataset_type='val', num_frame=num_frames)
        fs_val_perf_list = read_contra_fs(split='perf', dataset_type='val', num_frame=num_frames)

        val_data_list = tennis_val_list + tt_val_list + soccer_ball_val_list + fs_val_comp_list + fs_val_perf_list

        val_sampler = None
        val_dataset = SupervisedContrastiveLearningDataset(val_data_list, label2idx=event_dict, transform=val_transform, eval=True, audio=configs.audio)
        if configs.distributed:
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
        val_dataloader = DataLoader(val_dataset, batch_size=configs.batch_size, shuffle=False,
                                    pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=val_sampler)

    return train_dataloader, val_dataloader, train_sampler

def create_test_dataloader_contrastive(configs):
    if configs.dataset_choice == 'tennis':
        data_path = configs.tennis_dir
        event_dict = configs.contrastive_label2idx

    test_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(), 
        T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
    )
    test_data_list = read_contra_tennis(data_path=data_path, dataset_type='test')
    test_dataset = SupervisedContrastiveLearningDataset(test_data_list, label2idx=event_dict, transform=test_transform, eval=True)
    test_sampler = None
    if configs.distributed:
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=configs.batch_size, shuffle=False,
                                    pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=test_sampler)
    
    return test_dataloader


def create_train_val_dataloader_temporal_contrastive(configs):
    """Create dataloader for training and validate"""

    train_transform = T.Compose([
        T.RandomResizedCrop((224,224), scale=(0.8, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.AutoAugment(AutoAugmentPolicy.IMAGENET),
        T.ToTensor(), 
        T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
    )

    train_temporal_transform = TemporalTransform(train_transform)


    if configs.dataset_choice == 'tennis':
        data_path = configs.tennis_dir
        event_dict = configs.contrastive_label2idx

    num_frames = configs.num_frames
    tennis_list = read_temporal_contra_tennis(data_path=data_path, dataset_type='train', num_frame=num_frames)
    fs_comp_list = read_temporal_contra_fs(split='comp', dataset_type='train', num_frame=num_frames)
    fs_perf_list = read_temporal_contra_fs(split='perf', dataset_type='train', num_frame=num_frames)
    tt_list = read_temporal_contra_tt(game_list=configs.tt_train_game_list, data_path='../data/tt', dataset_type='training', num_frame=num_frames)
    soccer_ball_list = read_temporal_contra_soccer(data_path='../data/soccernet_ball/spotting-ball-2023', dataset_type='train', num_frame=num_frames)

    tt_train_list, tt_val_list = train_test_split(tt_list, test_size=0.2, random_state=configs.seed)
    
    train_data_list = tennis_list + tt_train_list + soccer_ball_list + fs_comp_list + fs_perf_list

    train_dataset = TemporalSupervisedContrastiveLearningDataset(train_data_list, label2idx=event_dict, transform=train_temporal_transform, num_samples=configs.num_samples, eval=False)
    train_sampler = None
    if configs.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, batch_size=configs.batch_size, shuffle=(train_sampler is None),
                                  pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=train_sampler)

    val_dataloader = None
    if not configs.no_val:
        val_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(), 
            T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
        )

        val_temporal_transform = TemporalTransform(val_transform)
        
        soccer_ball_val_list = read_temporal_contra_soccer(data_path='../data/soccernet_ball/spotting-ball-2023', dataset_type='valid', num_frame=num_frames)
        tennis_val_list = read_temporal_contra_tennis(data_path=data_path, dataset_type='val', num_frame=num_frames)
        fs_val_comp_list = read_temporal_contra_fs(split='comp', dataset_type='val', num_frame=num_frames)
        fs_val_perf_list = read_temporal_contra_fs(split='perf', dataset_type='val', num_frame=num_frames)

        val_data_list = tennis_val_list + tt_val_list + soccer_ball_val_list + fs_val_comp_list + fs_val_perf_list

        val_sampler = None
        val_dataset = TemporalSupervisedContrastiveLearningDataset(val_data_list, label2idx=event_dict, transform=val_temporal_transform, eval=True)
        if configs.distributed:
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
        val_dataloader = DataLoader(val_dataset, batch_size=configs.batch_size, shuffle=False,
                                    pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=val_sampler)

    return train_dataloader, val_dataloader, train_sampler

def create_test_dataloader_temporal_contrastive(configs):
    if configs.dataset_choice == 'tennis':
        data_path = configs.tennis_dir
        event_dict = configs.contrastive_label2idx

    test_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(), 
        T.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])]
    )

    test_temporal_transform = TemporalTransform(test_transform)
    test_data_list = read_temporal_contra_tennis(data_path=data_path, dataset_type='test', num_frame=configs.num_frames)
    test_dataset = TemporalSupervisedContrastiveLearningDataset(test_data_list, label2idx=event_dict, transform=test_temporal_transform, eval=True)
    test_sampler = None
    if configs.distributed:
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=configs.batch_size, shuffle=False,
                                    pin_memory=configs.pin_memory, num_workers=configs.num_workers, sampler=test_sampler)
    
    return test_dataloader





def test_contra_dataloader(configs):
    train_dataloader, val_data_loader, train_sampler = create_train_val_dataloader_contrastive(configs)
    print(len(train_dataloader.dataset))
    batch = next(iter(train_dataloader))
    frames, sport_labels, labels= batch['frames'], batch['sport_label'],batch['label']
    print(frames.shape)
    print(sport_labels.shape)
    print(labels.shape)

def test_temporal_contra_dataloader(configs):
    train_dataloader, val_data_loader, train_sampler = create_train_val_dataloader_temporal_contrastive(configs)
    print(len(train_dataloader.dataset))
    batch = next(iter(train_dataloader))
    frames, sport_labels, labels= batch['frames'], batch['sport_label'],batch['label']
    print(frames.shape)
    print(sport_labels.shape)
    print(labels.shape)


def test_dataloader(configs):
    train_dataloader, val_data_loader, train_sampler = create_train_val_dataloader(configs)
    print(len(train_dataloader.dataset))
    batch = next(iter(train_dataloader))
    frames,  labels= batch['frames'],batch['labels']
    print(frames.shape)
    print(labels.shape)
    print(labels)


if __name__ == '__main__':
    from configs.configs import parse_configs
    from models.scl_model import VideoSupConPES
    # model = VideoSupConPES(mode='SupConLoss', proj_dim=768, num_classes=7, num_clips=100)
    configs = parse_configs()
    configs.batch_size = 1
    configs.mixup = True
    configs.num_frames_clip = 100
    configs.dataset_choice = 'tennis'
    # test_e2e_dataloader(configs)
    test_dataloader(configs)
    # test_temporal_contra_dataloader(configs)
