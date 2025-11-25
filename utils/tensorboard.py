import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import torch
from io import BytesIO
from .config import CFG
import subprocess
from typing import Optional
import os
import shutil
from torch.utils.tensorboard import SummaryWriter

import platform
ALL_METRIC_TARGETS = CFG.ALL_TARGETS + CFG.AUX_TARGETS


def luanch_tensorboard(output_dir="kf_runs", continue_=False, purge_step=None):
    # Kill existing TensorBoard processes
    system = platform.system()
    if system == "Windows":
        subprocess.run(["taskkill", "/F", "/IM", "tensorboard.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run(["pkill", "-f", "tensorboard"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    log_dir = os.path.join(output_dir, "tensorboard_global")
    if os.path.exists(log_dir) and not continue_:
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir, purge_step=purge_step)

    command = [
        "tensorboard",
        "--logdir", log_dir,
        "--port", "6006",
        "--reload_interval", "1"
    ]
    tensorboard_process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"Launching TensorBoard at http://localhost:6006/ ...")
    return writer



def df_to_image(
        df,
        title=None,
        font_size=9,
        header_font_size=10
        ):
    fig, ax = plt.subplots(figsize=(min(12, len(df.columns)*1.2), 0.5*len(df)+1))
    ax.axis('off')
    df = df.copy()

    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    
    # Style headers
    for j in range(len(df.columns)):
        cell = table[(0, j)]
        cell.set_text_props(weight='bold', fontsize=header_font_size)
        cell.set_facecolor('#dddddd')
        cell.set_edgecolor('black')
    
    if title:
        plt.title(title, fontsize=header_font_size+2, pad=15)
    
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    arr = np.array(img)
    tensor = torch.tensor(arr).permute(2, 0, 1).float() / 255
    return tensor

def split_df_into_groups(df, group_size=5):
    """
    Splits the metrics DataFrame into smaller sub-tables for TensorBoard image logging.
    Each group represents one metric target across all folds.
    
    Args:
        df: DataFrame with columns like 'fold_1_GDM_g', 'fold_2_GDM_g', ..., 'fold_1_total_r2', etc.
        group_size: Number of columns per group (should equal n_splits for fold columns)
    
    Returns:
        List of tuples: [(sub_df, target_name), ...]
    """
    # Safety check
    if df is None or df.empty:
        print("Warning: DataFrame is empty, skipping visualization")
        return None
    
    n_cols = df.shape[1]
    groups = []
    
    # Import CFG here if not already imported at top of file
    from .config import CFG
    
    # All possible metric names (7 targets + weighted total)
    ALL_METRIC_NAMES = CFG.ALL_TARGETS + CFG.AUX_TARGETS + ["total_r2"]
    
    for i in range(0, n_cols, group_size):
        sub_df = df.iloc[:, i:i+group_size].copy()
        
        # Skip if no columns in this group
        if sub_df.empty or len(sub_df.columns) == 0:
            continue
        
        # Extract target name from first column
        # Example column: 'fold_1_GDM_g' -> extract 'GDM_g'
        first_col = sub_df.columns[0]
        
        # Try to match against known metric names
        target = None
        for metric_name in ALL_METRIC_NAMES:
            if metric_name in first_col:
                target = metric_name
                break
        
        # Fallback if no match found
        if target is None:
            print(f"Warning: Could not identify target for column '{first_col}', skipping group")
            continue
        
        # Clean column names: 'fold_1_GDM_g' -> 'fold_1'
        # Remove the target suffix from each column name
        cleaned_cols = []
        for col in sub_df.columns:
            # Remove the target name suffix
            cleaned = col.replace(f"_{target}", "")
            cleaned_cols.append(cleaned)
        
        sub_df.columns = cleaned_cols
        groups.append((sub_df, target))
    
    return groups if groups else None