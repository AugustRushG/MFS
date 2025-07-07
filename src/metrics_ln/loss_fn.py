import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def make_multi_event_gaussian_weights(target, sigma=5.0):
    """
    Create temporal weights for each frame in a video clip based on multiple event locations.
    
    Args:
        target: [B, T, C] one-hot labels
        sigma: float, controls how quickly the weight decays from event frames

    Returns:
        [B, T] temporal weight map
    """
    B, T, C = target.shape
    device = target.device
    weights = torch.zeros(B, T, device=device)

    # Class 0 is background
    event_mask = target[..., 1:].sum(dim=-1) > 0  # [B, T], True where event exists

    for b in range(B):
        event_frames = torch.where(event_mask[b])[0]  # All event indices for sample b
        if len(event_frames) == 0:
            continue  # No events, keep weights at 0 or optionally 1.0

        for t_event in event_frames:
            for t in range(T):
                dist = (t - t_event).float()
                weights[b, t] += math.exp(-0.5 * (dist / sigma) ** 2)

        # Optionally normalize per sample
        weights[b] = weights[b] / weights[b].max()

    return weights


class TemporalPerFrameEntropyLoss(nn.Module):
    def __init__(self, num_classes, fg_weight=5.0, bg_weight=1.0):
        """
        Args:
            num_classes (int): Total number of classes.
            fg_weight (float): Weight to assign to all foreground classes (indices 1 to num_classes-1).
            bg_weight (float): Weight to assign to the background class (index 0).
        """
        super().__init__()
        # Create a weight vector: background gets bg_weight and foreground classes get fg_weight.
        weight = torch.ones(num_classes)
        weight[0] = bg_weight
        if num_classes > 1:
            weight[1:] = fg_weight
        # Register the weight vector as a buffer so it's moved with the model but not updated.
        self.register_buffer('weight', weight)

    def forward(self, pred, target):
        """
        Compute the weighted cross entropy loss per frame.
        
        Args:
            pred (torch.Tensor): Predicted logits of shape [B, N, C].
            target (torch.Tensor): One-hot encoded ground truth of shape [B, N, C].
            
        Returns:
            torch.Tensor: Scalar loss averaged over all frames in the batch.
        """
        temporal_weights = make_multi_event_gaussian_weights(target)
        # Compute log probabilities along the class dimension.
        log_probs = F.log_softmax(pred, dim=-1)
        # Multiply by weights and compute cross entropy per frame.
        loss_per_frame = -torch.sum(self.weight * target * log_probs, dim=-1)  # Shape: [B, N]
        loss_per_frame = loss_per_frame * temporal_weights  # Apply temporal weights
        # Average the loss over all frames and batches.
        loss = loss_per_frame.mean()
        return loss


class PerFrameEntropyLoss(nn.Module):
    def __init__(self, num_classes, fg_weight=5.0, bg_weight=1.0):
        """
        Args:
            num_classes (int): Total number of classes.
            fg_weight (float): Weight to assign to all foreground classes (indices 1 to num_classes-1).
            bg_weight (float): Weight to assign to the background class (index 0).
        """
        super().__init__()
        # Create a weight vector: background gets bg_weight and foreground classes get fg_weight.
        weight = torch.ones(num_classes)
        weight[0] = bg_weight
        if num_classes > 1:
            weight[1:] = fg_weight
        # Register the weight vector as a buffer so it's moved with the model but not updated.
        self.register_buffer('weight', weight)

    def forward(self, pred, target):
        """
        Compute the weighted cross entropy loss per frame.
        
        Args:
            pred (torch.Tensor): Predicted logits of shape [B, N, C].
            target (torch.Tensor): One-hot encoded ground truth of shape [B, N, C].
            
        Returns:
            torch.Tensor: Scalar loss averaged over all frames in the batch.
        """
        # Compute log probabilities along the class dimension.
        log_probs = F.log_softmax(pred, dim=-1)
        # Multiply by weights and compute cross entropy per frame.
        loss_per_frame = -torch.sum(self.weight * target * log_probs, dim=-1)  # Shape: [B, N]
        # Average the loss over all frames and batches.
        loss = loss_per_frame.mean()
        return loss


class E2ELoss(nn.Module):
    def __init__(self, num_classes, fg_weight=5.0):
        """
        Args:
            num_classes (int): Total number of classes.
            fg_weight (float): Weight to assign to all foreground classes (indices 1 to num_classes-1).
            bg_weight (float): Weight to assign to the background class (index 0).
        """
        super().__init__()
        self.num_classes = num_classes
        self.ce_kwargs = {}
        if fg_weight != 1:
            self.ce_kwargs['weight'] = torch.FloatTensor(
                [1] + [fg_weight] * (self.num_classes - 1))

    def forward(self, pred, target):
        """
        Compute the weighted cross entropy loss per frame.
        
        Args:
            pred (torch.Tensor): Predicted logits of shape [B, N, C].
            target (torch.Tensor): One-hot encoded ground truth of shape [B, N, C].
            
        Returns:
            torch.Tensor: Scalar loss averaged over all frames in the batch.
        """
        weight = self.ce_kwargs['weight'].to(pred.device).to(pred.dtype)
        B, N, C = pred.shape
        if target.dim() == 3:
            target = target.argmax(dim=-1)   # [B, N]
        pred_flat   = pred.view(-1, C)      # [B*N, C]
        target_flat = target.view(-1)       # [B*N]
        loss = F.cross_entropy(pred_flat, target_flat, weight=weight)

        return loss

class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))
    

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask


        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point. 
        # Edge case e.g.:- 
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan] 
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs
     

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

class PairContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        """
        Args:
            margin (float): Margin for negative pairs. 
        """
        super(PairContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, embedding1, embedding2, label):
        """
        Args:
            embedding1: Tensor of shape [B, D] for the first element of the pair.
            embedding2: Tensor of shape [B, D] for the second element of the pair.
            label: Tensor of shape [B], where 1 indicates a positive pair 
                   (should be similar) and 0 indicates a negative pair 
                   (should be dissimilar).
        Returns:
            Scalar loss.
        """
        # Compute pairwise Euclidean distance
        distance = F.pairwise_distance(embedding1, embedding2)
        
        # For positive pairs (label=1), the loss is squared distance.
        # For negative pairs (label=0), the loss is the squared hinge: max(0, margin - distance)^2.
        loss = label * distance.pow(2) + (1 - label) * F.relu(self.margin - distance).pow(2)
        return loss.mean()


class SupConLossV2(nn.Module):
    """
    Contrastive Loss tailored for multi-sport event discrimination:
    - Pulls same-sport + same-event embeddings together.
    - Pushes same-sport + different-event embeddings apart (hard negatives).
    - Softly pushes different-sport embeddings apart (soft negatives).
    """

    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07, soft_neg_weight=0.1):
        super(SupConLossV2, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.soft_neg_weight = soft_neg_weight

    def forward(self, features, sport_labels, event_labels):
        device = features.device

        if len(features.shape) < 3:
            raise ValueError('`features` must be [B, n_views, D]')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError(f'Unknown contrast_mode: {self.contrast_mode}')

        # Create pairwise masks
        sport_labels = sport_labels.contiguous().view(-1, 1)
        event_labels = event_labels.contiguous().view(-1, 1)

        sport_eq = torch.eq(sport_labels, sport_labels.T).to(device)
        event_eq = torch.eq(event_labels, event_labels.T).to(device)

        pos_mask = (sport_eq & event_eq).float()                          # pull
        hard_neg_mask = (sport_eq & (~event_eq)).float()                 # strong push
        soft_neg_mask = (~sport_eq).float() * self.soft_neg_weight       # weak push

        # Final weighted mask
        weight_mask = pos_mask - hard_neg_mask - soft_neg_mask           # [B, B]
        weight_mask = weight_mask.repeat(anchor_count, contrast_count)

        # Self-contrast mask
        logits_mask = torch.ones_like(weight_mask)
        logits_mask = torch.scatter(
            logits_mask,
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )

        # Apply mask
        weighted_mask = weight_mask * logits_mask

        # Compute similarity logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature
        )
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Compute denominator (softmax normalization)
        exp_logits = torch.exp(logits) * logits_mask
        denom = exp_logits.sum(1, keepdim=True).clamp(min=1e-6)
        log_prob = logits - torch.log(denom)

        # Only average over positive pairs
        pos_only_mask = (weight_mask > 0).float() * logits_mask
        pos_count = pos_only_mask.sum(1).clamp(min=1.0)
        mean_log_prob_pos = (log_prob * pos_only_mask).sum(1) / pos_count

        # Final loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


# Example usage:
if __name__ == "__main__":
    B, D = 8, 128  # 8 pairs, feature dim 128
    from dataset.dataloader import create_train_val_dataloader_contrastive
    from dataset.dataset import SupervisedContrastiveLearningDataset
    from configs.configs import parse_configs
    
    # torch.manual_seed(3213)
    # configs = parse_configs()
    # configs.batch_size = 8
    # train_dataloader, val_data_loader, train_sampler = create_train_val_dataloader_contrastive(configs)
    # for batch in train_dataloader:
    #     frames, audios, labels = batch[0], batch[1], batch[2]
    #     break
        
    # print(labels)
    # frames = frames.flatten(1)
    # frames=frames.unsqueeze(dim=1)
    # audios=audios.unsqueeze(dim=1)
    # print(frames.shape, audios.shape, labels.shape)

    frames = torch.randn([2, 2, 512])
    frames = torch.nn.functional.normalize(frames, dim=-1)
    event_labels = torch.randint(0, 2, (2,))  # example labels for 8 samples
    sport_labels = torch.randint(0, 4, (2,))  # example labels for 8 samples
    
    criterion = SupConLoss(contrast_mode='all',temperature=0.07, base_temperature=0.07)
    loss = criterion(frames, event_labels)
    print("SupCon Loss:", loss.item())

    criterion = SupConLossV2(contrast_mode='all', temperature=0.07, base_temperature=0.07)
    loss = criterion(frames, sport_labels, event_labels)
    print("SupConV2 Loss:", loss.item())
    print("sport_labels:", sport_labels)
    print("event_labels:", event_labels)
    # data = torch.randn([8, 100, 7])
    # target = torch.randn([8, 100, 7])
    # temp_frame_loss = TemporalPerFrameEntropyLoss(num_classes=7)
    # frame_loss = PerFrameEntropyLoss(num_classes=7)
    # temp_loss = temp_frame_loss(data, target)
    # loss = frame_loss(data, target)
    # print("Temporal Per Frame Loss:", temp_loss.item())
    # print("Per Frame Loss:", loss.item())

