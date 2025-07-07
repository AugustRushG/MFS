import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import torch
import time
from models import VideoSupConPES, TempVideoSupConPES
from models.model_utils import load_pretrained_model

from configs.configs import parse_configs
import umap
from mpl_toolkits.mplot3d import Axes3D  # registers the 3d projection
import plotly.express as px
import pandas as pd
import os
from metrics_ln.metrics import ContrastiveMetricsPerClassV2
from dataset.dataloader import create_test_dataloader_contrastive, create_test_dataloader_temporal_contrastive


def print_info(results, idx2label):
    global_res  = results['global']
    intra_pc    = results['per_class']['intra']
    inter_pc    = results['per_class']['inter']
    avg_intra   = global_res['intra']
    avg_inter   = global_res['inter']
    avg_metric  = avg_intra / avg_inter if avg_inter else float('nan')

    # build per-class lines
    per_class_lines = []
    for idx in sorted(intra_pc.keys()):
        label_str = idx2label[idx]
        i = intra_pc[idx]
        j = inter_pc.get(idx, float('nan'))
        per_class_lines.append(
            f"   • Class {label_str:<15} → intra: {i:6.4f}   inter: {j:6.4f}"
        )

    per_class_block = "\n".join(per_class_lines)

    log_msg = f"""
    === Contrastive Metrics Summary ===
    Global:
    • Intra-class avg : {avg_intra:6.4f}
    • Inter-class avg : {avg_inter:6.4f}
    • Ratio (intra/inter): {avg_metric:6.4f}

    Per-class:
    {per_class_block}
    """

    print(log_msg)
    print("===================================")


def get_embeddings():
    configs = parse_configs()
    configs.batch_size = 128
    configs.num_frames = 1

    label2idx = configs.contrastive_label2idx
    idx2label = {v:k for k,v in label2idx.items()}
    # model = VideoSupConPES(mode='SupConLoss')
    model = TempVideoSupConPES(mode='SupConLoss', num_clips_supcon=3)
    configs.rank = int(os.environ["RANK"])
    configs.world_size = int(os.environ["WORLD_SIZE"])
    # Set the GPU for this process
    configs.gpu_idx = int(os.environ["LOCAL_RANK"])  # Rank within the current node
    configs.device = torch.device(f'cuda:{configs.gpu_idx}')
    print(f"Running on rank {configs.rank}, using GPU {configs.gpu_idx}")

    model = load_pretrained_model(model, "../checkpoints/TempVideoSupConPES_tennis_tt_soccer_fs/TempVideoSupConPES_tennis_tt_soccer_fs_best.pth", configs.gpu_idx)
    model.to(configs.device)
    model.eval()
    metric = ContrastiveMetricsPerClassV2()
    # dataloader = create_test_dataloader_contrastive(configs)
    dataloader = create_test_dataloader_temporal_contrastive(configs)

    total_frames = 0
    draw_labels =[]
    draw_embeddings = []    
    start_time = time.time()
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            frames = data['frames'].to(configs.device)       # [B, N，T, C, H, W]
            sport_labels = data['sport_label'].to(configs.device)  # [B]
            labels  = data['label'].to(configs.device)        # [B]
            B, N, T, C, H, W = frames.shape
            total_frames += B * N
     
            # forward
            outputs = model(frames)                 # e.g. outputs shape [B, 2, D]
            embeddings = outputs[:,0,:]          # e.g. outputs shape [B, D]
            metric.update(embeddings, sport_labels, labels)

            draw_embeddings.append(embeddings)  # [B, D]
            # label
            draw_labels.append(labels)  # [B]

    end_time = time.time()
    total_time = end_time - start_time
    fps = total_frames / total_time
    print(f"\n=== Inference Timing ===")
    print(f"Total frames processed: {total_frames}")
    print(f"Total time taken: {total_time:.2f} sec")
    print(f"Inference FPS: {fps:.2f} frames/sec")
    # print metric
    results = metric.compute()
    print_info(results, idx2label)

    all_emb = torch.cat(draw_embeddings, dim=0)   # shape [N, D]
    all_lbl = torch.cat(draw_labels,     dim=0)   # shape [N]
    # stack into (N, D)
    X = all_emb.cpu().numpy()
    y = all_lbl.cpu().numpy()
    str_labels = [idx2label[i] for i in y]

    return X, y, str_labels


def draw_3d(x, y, str_labels, max_samples=None, random_state=42):
    # 1) Subsample if requested
    N = x.shape[0]
    if max_samples is not None and N > max_samples:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(N, max_samples, replace=False)
        x = x[idx]
        y = y[idx]
        str_labels = [str_labels[i] for i in idx]

    # 2) UMAP to 3D
    reducer = umap.UMAP(
        n_neighbors=15,
        n_components=3,
        min_dist=0.1,
        metric='euclidean',
        random_state=random_state
    )
    X3 = reducer.fit_transform(x)  # (n_samples, 3)

    # 3) Build DataFrame & plot
    df = pd.DataFrame({
        "UMAP1": X3[:, 0],
        "UMAP2": X3[:, 1],
        "UMAP3": X3[:, 2],
        "label": str_labels
    })
    fig = px.scatter_3d(
        df, x="UMAP1", y="UMAP2", z="UMAP3",
        color="label", title="3D UMAP Projection"
    )
    fig.write_html("umap_3d.html")
    print("3D UMAP plot saved as umap_3d.html")


def draw_2d(x, y, str_labels, max_samples=None, random_state=42):
    # 1) Subsample if requested
    N = x.shape[0]
    if max_samples is not None and N > max_samples:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(N, max_samples, replace=False)
        x = x[idx]
        y = y[idx]
        str_labels = [str_labels[i] for i in idx]

    # 2) UMAP to 2D
    reducer = umap.UMAP(
        n_neighbors=15,
        n_components=2,
        min_dist=0.1,
        metric='euclidean',
        random_state=random_state
    )
    X2 = reducer.fit_transform(x)  # (n_samples, 2)

    # 3) Plot with matplotlib
    plt.figure(figsize=(8, 6))
    unique_str_labels = np.unique(str_labels)
    for lbl in unique_str_labels:
        mask = np.array(str_labels) == lbl
        plt.scatter(
            X2[mask, 0],
            X2[mask, 1],
            label=lbl,
            s=30,
            alpha=0.7
        )

    plt.legend(title="Class")
    plt.title("UMAP Projection of Embeddings")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.tight_layout()
    plt.savefig("umap_2d.png")
    print("2D UMAP plot saved as umap_2d.png")




if __name__ == "__main__":
    configs = parse_configs()
    X, y, str_labels = get_embeddings()
    draw_2d(X, y, str_labels, max_samples=1000)
    draw_3d(X, y, str_labels, max_samples=1000)
    print("Finished drawing UMAP")



   

   

 
