import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
import sys
import torch  # assuming torch is imported elsewhere
import torch.nn.functional as F
from collections import defaultdict

class FrameMetrics:
    def __init__(self, num_classes, tolerance=[0, 1, 2, 4]):
        """
        Args:
            num_classes (int): Total number of classes.
            tolerance (int): Tolerance window (in frames) for matching predictions to ground truth.
        """
        self.num_classes = num_classes
        self.tolerance = tolerance
        self.reset()

    def reset(self):
        """Reset accumulated predictions and ground truths."""
        # We now keep the batch dimension intact.
        self.all_preds = []  # List of numpy arrays, each with shape: [B, N, num_classes]
        self.all_gts = []    # List of numpy arrays, each with shape: [B, N] for index targets
                            # or [B, N, num_classes] for one-hot encoded targets.

    def update(self, preds, gts):
        """
        Accumulate predictions and ground truths.
        
        Args:
            preds (torch.Tensor or np.ndarray): Predicted scores of shape [B, N, num_classes].
            gts (torch.Tensor or np.ndarray): Ground truth labels. For one-hot targets: shape [B, N, num_classes]
        """
        if isinstance(preds, torch.Tensor):
            preds = torch.softmax(preds, dim=-1)
            preds = preds.detach().cpu().numpy()
        if isinstance(gts, torch.Tensor):
            gts = gts.detach().cpu().numpy()
        
        self.all_preds.append(preds)
        self.all_gts.append(gts)

    def non_max_suppression(self, predictions, tolerance):
        """
        Applies a simple NMS on a 1D array of predictions.
        
        Args:
            predictions (np.array): 1D array of confidence scores (shape [N]).
            tolerance (int): Window size (in frames) within which duplicate predictions are suppressed.
        
        Returns:
            np.array: Array of indices that are kept after suppression.
        """
        # Sort all prediction indices by descending confidence.
        sorted_indices = np.argsort(-predictions)
        keep = []
        used = np.zeros(len(predictions), dtype=bool)
        
        for idx in sorted_indices:
            if used[idx]:
                continue
            keep.append(idx)
            # Suppress all predictions within [idx-tolerance, idx+tolerance]
            left = max(0, idx - tolerance)
            right = min(len(predictions), idx + tolerance + 1)
            used[left:right] = True
            
        return np.array(keep)
    
    def compute_AP(self, labels, predictions, tolerance):

        # Find indices of ground truth positives.
        gt_indices = np.where(labels > 0)[0]
        total_positives = len(gt_indices)
        if total_positives == 0:
            return np.nan

        # First, apply NMS to predictions to remove duplicate predictions in a short window.
        nms_indices = self.non_max_suppression(predictions, 1)
        # Now sort the surviving prediction indices by descending confidence.
        sorted_pred_indices = nms_indices[np.argsort(-predictions[nms_indices])]
        # Array to track which ground truth indices have been matched.
        matched = np.zeros(total_positives, dtype=bool)
        true_positives = 0
        precision_list = []

        # Go through each prediction (from highest to lowest confidence)
        for i, pred_idx in enumerate(sorted_pred_indices, start=1):
            # For each prediction, check if it falls within the tolerance window of any unmatched ground truth.
            for j, gt_idx in enumerate(gt_indices):
                if not matched[j] and abs(pred_idx - gt_idx) <= tolerance:
                    matched[j] = True  # Mark the ground truth as matched.
                    true_positives += 1
                    precision_list.append(true_positives / i)
                    break  # Only match one ground truth per prediction.

        # AP is the sum of the precision values at each true positive detection, normalized by the total number of positives.
        AP = np.sum(precision_list) / total_positives
        return AP
    
    def compute_mAPs(self, labels, predictions):
        #input is both in shape of [B,N,C]
        B, N, C = predictions.shape
        mAPs = []
        class_aps_for_tol = []

        for tol_idx, tol in enumerate(self.tolerance):
            class_aps = []
            for c in range(1,C): # dont count in empty classes
                clip_aps = []
                for b in range(B):
                    current_prediction = predictions[b, :, c]
                    current_label = labels[b, :, c]
                    ap = self.compute_AP(current_label, current_prediction, tol)
                    clip_aps.append(ap)
                # Average AP over all clips for this class.
                class_aps.append(np.nanmean(clip_aps))
            mAPs.append(np.nanmean(class_aps))
            class_aps_for_tol.append(class_aps)
            
        return mAPs, class_aps_for_tol


    def compute(self):
        """
        Compute mean Average Precision (mAP) with tolerance for temporal localization.
        
        Returns:
            mAP (float): Mean average precision over classes.
            ap_per_class (list): List (per tolerance) of AP values for each class.
        """
        # Concatenate along the batch (clip) dimension.
        preds = np.concatenate(self.all_preds, axis=0)  # Shape: [B_total, N, num_classes]
        gts = np.concatenate(self.all_gts, axis=0)        # Shape: [B_total, N, 1] or [B_total, N, num_classes]
        
        # If ground truths are one-hot (or multi-dimensional), assume each column is a class.
        # Otherwise, if index targets were provided (last dimension equals 1), we convert them to one-hot.
        if gts.shape[-1] == 1:
            # Convert index targets to one-hot format.
            B, N, _ = gts.shape
            one_hot = np.zeros((B, N, self.num_classes), dtype=np.int32)
            for b in range(B):
                for n in range(N):
                    cls = int(gts[b, n, 0])
                    one_hot[b, n, cls] = 1
            gts = one_hot
        
        mAP, class_aps_for_tol = self.compute_mAPs(gts, preds)
        return mAP, class_aps_for_tol



class FramewiseMetrics:
    def __init__(self, num_classes, tolerance=[0, 1, 2], nms_window=0):
        self.num_classes = num_classes
        self.tolerance = tolerance
        self.nms_window = nms_window
        self.reset()

    def reset(self):
        self.frame_preds = defaultdict(lambda: defaultdict(lambda: np.zeros(self.num_classes)))
        self.frame_count = defaultdict(lambda: defaultdict(int))
        self.frame_gts = defaultdict(dict)  # one label per frame per video

    def update(self, preds, gts, video_names, start_frames):
        if isinstance(preds, torch.Tensor):
            preds = torch.softmax(preds, dim=-1).detach().cpu().numpy()
        if isinstance(gts, torch.Tensor):
            gts = gts.detach().cpu().numpy()

        B, N, C = preds.shape

        for b in range(B):
            video = video_names[b]
            start = start_frames[b]
            for t in range(N):
                frame_idx = start + t
                self.frame_preds[video][frame_idx] += preds[b, t]
                self.frame_count[video][frame_idx] += 1

                if frame_idx not in self.frame_gts[video]:
                    self.frame_gts[video][frame_idx] = gts[b, t]

    def _non_max_suppression(self, predictions, tolerance):
        sorted_indices = np.argsort(-predictions)
        if tolerance == 0:
            return sorted_indices
        keep = []
        used = np.zeros(len(predictions), dtype=bool)

        for idx in sorted_indices:
            if used[idx]:
                continue
            keep.append(idx)
            left = max(0, idx - tolerance)
            right = min(len(predictions), idx + tolerance + 1)
            used[left:right] = True
        return np.array(keep)

    def _compute_AP_and_f1(self, labels, predictions, tolerance):
        gt_indices = np.where(labels > 0)[0]
        total_positives = len(gt_indices)
        if total_positives == 0:
            return np.nan, 0, 0, 0, 0.0

        nms_indices = self._non_max_suppression(predictions, self.nms_window)
        sorted_pred_indices = nms_indices  # Already sorted by confidence

        matched = np.zeros(total_positives, dtype=bool)
        true_positives = 0
        false_positives = 0
        precision_list = []
        predicted_positives = len(sorted_pred_indices)

        for i, pred_idx in enumerate(sorted_pred_indices, start=1):
            matched_flag = False
            for j, gt_idx in enumerate(gt_indices):
                if not matched[j] and abs(pred_idx - gt_idx) <= tolerance:
                    matched[j] = True
                    true_positives += 1
                    precision_list.append(true_positives / i)
                    matched_flag = True
                    break
            if not matched_flag:
                if true_positives < total_positives:
                    false_positives += 1
            if true_positives == total_positives:
                break
        
        false_negatives = total_positives - true_positives
        precision = true_positives / predicted_positives if predicted_positives > 0 else 0
        recall = true_positives / total_positives if total_positives > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        AP = np.sum(precision_list) / total_positives if total_positives > 0 else np.nan
        return AP, true_positives, false_positives, false_negatives, f1

    def compute(self):
        mAPs = []
        class_aps_per_tol = []
        all_f1_stats = []

        for tol in self.tolerance:
            class_aps = []
            class_f1s = []
            for c in range(1, self.num_classes):  # skip empty class
                clip_aps = []
                tp_total, fp_total, fn_total = 0, 0, 0
                for video in self.frame_preds:
                    preds = []
                    labels = []
                    for frame_idx in sorted(self.frame_preds[video]):
                        avg_pred = self.frame_preds[video][frame_idx] / self.frame_count[video][frame_idx]
                        label = self.frame_gts[video][frame_idx]
                        preds.append(avg_pred[c]) # shape [1]
                        labels.append(label[c])
                    if preds:
                        ap, tp, fp, fn, f1 = self._compute_AP_and_f1(np.array(labels), np.array(preds), tol)
                        clip_aps.append(ap)
                        tp_total += tp
                        fp_total += fp
                        fn_total += fn
                class_aps.append(np.nanmean(clip_aps))
                precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0
                recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0
                f1_macro = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                class_f1s.append({"TP": tp_total, "FP": fp_total, "FN": fn_total, "F1": f1_macro})
            mAPs.append(np.nanmean(class_aps))
            class_aps_per_tol.append(class_aps)
            all_f1_stats.append(class_f1s)

        return mAPs, class_aps_per_tol, all_f1_stats
    
    def print_report(self, class_names, logger=None):
        mAPs, ap_per_class, all_f1_stats = self.compute()

        # ----- AP Table -----
        headers = ["Class"] + [f"@{tol}" for tol in self.tolerance]
        transposed_ap = list(zip(*ap_per_class))
        ap_rows = [[class_names[i]] + ["{:.4f}".format(val) for val in class_ap_values] for i, class_ap_values in enumerate(transposed_ap)]
        ap_rows.append(["mAP"] + ["{:.4f}".format(ap) for ap in mAPs])
        ap_table_str = tabulate(ap_rows, headers=headers, tablefmt="plain")

        # ----- F1 Table -----
        f1_headers = ["Class"] + [f"TP@{tol}" for tol in self.tolerance] + \
                    [f"FP@{tol}" for tol in self.tolerance] + \
                    [f"FN@{tol}" for tol in self.tolerance] + \
                    [f"F1@{tol}" for tol in self.tolerance]

        f1_table_rows = []
        for i in range(len(class_names)):
            tp_row = [all_f1_stats[t][i]["TP"] for t in range(len(self.tolerance))]
            fp_row = [all_f1_stats[t][i]["FP"] for t in range(len(self.tolerance))]
            fn_row = [all_f1_stats[t][i]["FN"] for t in range(len(self.tolerance))]
            f1_row = ["{:.4f}".format(all_f1_stats[t][i]["F1"]) for t in range(len(self.tolerance))]
            row = [class_names[i]] + tp_row + fp_row + fn_row + f1_row
            f1_table_rows.append(row)

        f1_table_str = tabulate(f1_table_rows, headers=f1_headers, tablefmt="plain")

        # Print to stdout
        print("Mean Average Precision:")
        print(ap_table_str)
        print("\nF1, TP, FP, FN per Class and Tolerance:")
        print(f1_table_str)

        # Log if logger is provided
        if logger is not None:
            logger.info("Mean Average Precision:\n" + ap_table_str)
            logger.info("F1, TP, FP, FN per Class and Tolerance:\n" + f1_table_str)
            logger.info(f"Avg mAP (across tolerances): {sum(mAPs)/len(mAPs):.4f}")







class ContrastiveMetricsPerClass:
    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all accumulators."""
        # global
        self.intra_sum = 0.0
        self.intra_count = 0
        self.inter_sum = 0.0
        self.inter_count = 0
        # per-class
        self.intra_sum_pc = defaultdict(float)
        self.intra_cnt_pc = defaultdict(int)
        self.inter_sum_pc = defaultdict(float)
        self.inter_cnt_pc = defaultdict(int)

    def update(self, embeddings, labels):
        """
        Update both global and per-class metrics.
        
        Args:
            embeddings (Tensor): shape [N, D]
            labels (Tensor):      shape [N]
        """
        E = F.normalize(embeddings, dim=1)                # [N,D]
        S = E @ E.t()                                     # [N,N] cosine sims
        L = labels.unsqueeze(1) == labels.unsqueeze(0)    # [N,N] same-label mask
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        # intra‐class pairs (no self)
        intra_mask = L & ~eye
        # inter‐class pairs
        inter_mask = ~L

        # global
        intra_vals = S[intra_mask]
        inter_vals = S[inter_mask]
        if intra_vals.numel():
            self.intra_sum += intra_vals.sum().item()
            self.intra_count += intra_vals.numel()
        if inter_vals.numel():
            self.inter_sum += inter_vals.sum().item()
            self.inter_count += inter_vals.numel()

        # per‐class
        for cls in labels.unique().tolist():
            # mask of indices belonging to this class
            idx = (labels == cls).nonzero(as_tuple=True)[0]
            if len(idx) < 2:
                continue  # need at least two points for intra
            # gather all pairs within this class
            m = torch.zeros_like(S, dtype=torch.bool)
            m[idx[:,None], idx[None,:]] = True
            m = m & ~eye
            vals = S[m]
            if vals.numel():
                self.intra_sum_pc[cls] += vals.sum().item()
                self.intra_cnt_pc[cls] += vals.numel()
            # inter: this class vs all others
            m_inter = torch.zeros_like(S, dtype=torch.bool)
            # rows=cls idx, cols=not cls
            other = (labels != cls).nonzero(as_tuple=True)[0]
            m_inter[idx[:,None], other[None,:]] = True
            vals2 = S[m_inter]
            if vals2.numel():
                self.inter_sum_pc[cls] += vals2.sum().item()
                self.inter_cnt_pc[cls] += vals2.numel()

    def compute(self):
        """Return global and per‐class averages."""
        global_intra = self.intra_sum/self.intra_count if self.intra_count else None
        global_inter = self.inter_sum/self.inter_count if self.inter_count else None

        intra_pc = {cls: self.intra_sum_pc[cls]/self.intra_cnt_pc[cls]
                    for cls in self.intra_cnt_pc}
        inter_pc = {cls: self.inter_sum_pc[cls]/self.inter_cnt_pc[cls]
                    for cls in self.inter_cnt_pc}

        return {
            'global': {'intra': global_intra, 'inter': global_inter},
            'per_class': {'intra': intra_pc, 'inter': inter_pc}
        }
    


class ContrastiveMetricsPerClassV2:
    def __init__(self):
        self.reset()

    def reset(self):
        self.intra_sum = 0.0
        self.intra_count = 0
        self.inter_sum = 0.0
        self.inter_count = 0
        self.intra_sum_pc = defaultdict(float)
        self.intra_cnt_pc = defaultdict(int)
        self.inter_sum_pc = defaultdict(float)
        self.inter_cnt_pc = defaultdict(int)

    def update(self, embeddings, sport_labels, event_labels):
        """
        Args:
            embeddings (Tensor): [N, D]
            event_labels (Tensor): [N]
            sport_labels (Tensor): [N]
        """
        E = F.normalize(embeddings, dim=1)                # [N, D]
        S = E @ E.t()                                     # cosine similarities [N, N]
        eye = torch.eye(len(event_labels), dtype=torch.bool, device=event_labels.device)

        # Pairwise equality
        same_event = event_labels.unsqueeze(1) == event_labels.unsqueeze(0)
        same_sport = sport_labels.unsqueeze(1) == sport_labels.unsqueeze(0)

        # Intra = same class, same sport, not self
        intra_mask = same_event & same_sport & ~eye

        # Inter = different event but same sport
        inter_mask = (~same_event) & same_sport

        # GLOBAL AGGREGATES
        intra_vals = S[intra_mask]
        inter_vals = S[inter_mask]
        if intra_vals.numel():
            self.intra_sum += intra_vals.sum().item()
            self.intra_count += intra_vals.numel()
        if inter_vals.numel():
            self.inter_sum += inter_vals.sum().item()
            self.inter_count += inter_vals.numel()

        # PER-CLASS AGGREGATES
        for cls in event_labels.unique().tolist():
            idx = (event_labels == cls).nonzero(as_tuple=True)[0]
            if len(idx) < 2:
                continue  # need at least 2 to form pairs

            m = torch.zeros_like(S, dtype=torch.bool)
            m[idx[:, None], idx[None, :]] = True
            m = m & ~eye
            m = m & (sport_labels.unsqueeze(1) == sport_labels.unsqueeze(0))  # same sport
            vals = S[m]
            if vals.numel():
                self.intra_sum_pc[cls] += vals.sum().item()
                self.intra_cnt_pc[cls] += vals.numel()

            # INTER-CLASS for same sport only
            m_inter = torch.zeros_like(S, dtype=torch.bool)
            other_idx = (event_labels != cls).nonzero(as_tuple=True)[0]
            m_inter[idx[:, None], other_idx[None, :]] = True
            m_inter = m_inter & (sport_labels.unsqueeze(1) == sport_labels.unsqueeze(0))  # same sport
            vals2 = S[m_inter]
            if vals2.numel():
                self.inter_sum_pc[cls] += vals2.sum().item()
                self.inter_cnt_pc[cls] += vals2.numel()

    def compute(self):
        global_intra = self.intra_sum / self.intra_count if self.intra_count else None
        global_inter = self.inter_sum / self.inter_count if self.inter_count else None

        intra_pc = {
            cls: self.intra_sum_pc[cls] / self.intra_cnt_pc[cls]
            for cls in self.intra_cnt_pc
        }
        inter_pc = {
            cls: self.inter_sum_pc[cls] / self.inter_cnt_pc[cls]
            for cls in self.inter_cnt_pc
        }

        return {
            'global': {'intra': global_intra, 'inter': global_inter},
            'per_class': {'intra': intra_pc, 'inter': inter_pc}
        }