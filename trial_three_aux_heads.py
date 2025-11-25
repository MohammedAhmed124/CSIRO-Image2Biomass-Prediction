import os
import cv2
import pandas as pd

import torch
import torch.nn as nn
import numpy as np

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

import glob
from collections import defaultdict


from torch.cuda.amp import GradScaler

import matplotlib
matplotlib.use("Agg")
from utils.config import CFG
from utils.training import run_kfold_training
from torch.utils.data import Dataset



def get_id(path):
    return os.path.splitext(os.path.basename(path))[0]

base_directory = CFG.DATA_DIR
train_csv = pd.read_csv(
    os.path.join(base_directory , "train.csv")
)
train_imgs_path = glob.glob(\
    os.path.join(base_directory , "train" , "*.jpg")
)

dict_ = defaultdict(list)

for path in train_imgs_path:
    id_ = get_id(path)
    cols_to_include = ["target_name" , "target" , "Sampling_Date" , "State" ,"Pre_GSHH_NDVI","Height_Ave_cm" ]
    img_info = train_csv[train_csv["sample_id"].str.split("_" , expand=True)[0]==id_][cols_to_include].copy()
    extra_info = img_info[[ "Sampling_Date" , "State" ,"Pre_GSHH_NDVI","Height_Ave_cm"]].iloc[0,:].to_dict()
    info_dict = img_info.set_index("target_name").to_dict()['target']
    info_dict["id"] = id_
    info_dict["image_path"] = path
    info_dict.update(extra_info)
    for k  , v in info_dict.items():
        dict_[k].append(v)

df = pd.DataFrame(dict_)







class BiomassDataset(Dataset):
    """
    Custom PyTorch Dataset for the CSIRO biomass competition.
    It reads the 2000x1000 image and splits it into two halves (left and right).
    """
    def __init__(
            self,
            df,
            image_dir,
            transforms,
            targets,aux_targets=None
            ):
        self.df = df
        self.image_dir = image_dir
        self.transforms = transforms
        self.targets = targets
        self.aux_targets = aux_targets or []
        if self.aux_targets:
            print("yes we are using aux_targets ")
            self.aux_labels = self.df[self.aux_targets].values.astype(np.float32)
        


        
        # Get image paths and labels from the dataframe
        self.image_paths = self.df['image_path'].values
        self.labels = self.df[self.targets].values
        # print(self.image_paths)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
    # 1. Get image path and labels
        img_path = self.image_paths[idx]
        raw_labels = self.labels[idx]

        
        # 2. Convert labels safely to float32
        if isinstance(raw_labels, (list, np.ndarray)):
            labels_np = np.array(raw_labels, dtype=np.float32).flatten()
        else:
            labels_np = np.array([raw_labels], dtype=np.float32)
        labels = torch.tensor(labels_np, dtype=torch.float32)

        if self.aux_targets:
            aux = torch.tensor(self.aux_labels[idx], dtype=torch.float32)
        else:
            aux = torch.tensor([], dtype=torch.float32)


        # 3. Read the image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 4. Split image into left and right halves
        width = img.shape[1]
        mid_point = width // 2
        img_left = img[:, :mid_point]
        img_right = img[:, mid_point:]

        # 5. Apply transforms
        if self.transforms:
            img_left = self.transforms(image=img_left)['image']
            img_right = self.transforms(image=img_right)['image']

        return {
            "left_image": img_left,
            "right_image": img_right,
            "labels": labels,
            "aux_labels":aux
        }

class BiomassModel(nn.Module):
    """
    A "Two-Stream" model. It processes the left and right images separately,
    combines their features, and then predicts the 3 main targets.
    """
    def __init__(self, model_name, pretrained, n_targets,n_aux_targets=0):
        super().__init__()
        
        # 1. Create the backbone
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained,
            num_classes=0,       # Remove the classifier
            global_pool='avg',
        )
        
        # 2. Get feature dimension
        # We multiply by 2 because we will concatenate left and right features
        in_features = self.backbone.num_features * 2
        
        # 3. Create three separate "heads," one for each target
        # This often works better than one head for all targets
        self.head_total = nn.Linear(in_features, 1)
        self.head_gdm = nn.Linear(in_features, 1)
        self.head_green = nn.Linear(in_features, 1)
        self.aux_heads = nn.ModuleList([nn.Linear(in_features, 1) for _ in range(n_aux_targets)])
        self.n_aux_targets = n_aux_targets

        


    def forward(self, left_image, right_image):
        # 1. Get features for left image
        feat_left = self.backbone(left_image)
        
        # 2. Get features for right image
        feat_right = self.backbone(right_image)
        
        # 3. Combine features
        # (batch_size, n_features * 2)
        features = torch.cat([feat_left, feat_right], dim=1)
        
        # 4. Get predictions from each head
        pred_total = self.head_total(features)
        pred_gdm = self.head_gdm(features)
        pred_green = self.head_green(features)

        
        aux_preds = [head(features) for head in self.aux_heads] if self.n_aux_targets > 0 else []

        return (pred_total, pred_gdm, pred_green, aux_preds)  # return aux as list




def get_transforms(img_size):
    """
    Returns simple augmentations for training and validation.
    """
    # For training
    train_transforms = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        #These are the global mean and standard deviation of the ImageNet dataset, after scaling pixels to [0, 1].
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    val_transforms = A.Compose([
        A.Resize(img_size, img_size),
        #These are the global mean and standard deviation of the ImageNet dataset, after scaling pixels to [0, 1].
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return train_transforms, val_transforms
# define model_constructor: function that returns a model instance
def model_constructor(model_name="convnext_tiny", pretrained=True, n_targets=3):
    return BiomassModel(model_name=model_name, pretrained=pretrained, n_targets=n_targets,n_aux_targets=len(CFG.AUX_TARGETS))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

training_config = {
    "batch_size": 8,
    "n_epochs": 80,                        
    "optimizer": torch.optim.AdamW,       
    "optimizer_config": {
        "lr": 1e-4,                        
        "weight_decay": 1e-2,              
    },
    "criterion": nn.MSELoss,              
    "accumulation_steps": 1,               
    "scheduler": None,                     
    "scheduler_config": {},                
    "seed": 42,                            
    "scaler": GradScaler,
    "scaler_config":{
        "enabled":(device.type == "cuda")
        }                       
}

out= run_kfold_training(    
        model_constructor=model_constructor,
        df=df,              # pandas DataFrame with all training rows
        training_config=training_config,
        BiomassDatasetClass=BiomassDataset,
        get_transforms=get_transforms, # callable(img_size) -> (train_tfm, val_tfm)
        model_kwargs={
            "model_name": "resnetrs50",
            "pretrained": True,
            "n_targets": len(CFG.ALL_TARGETS)
            },
        kfold_params = {
            "strategy":"group",
            "random_state":42,
            "group_col":"Sampling_Date",
            "stratify_col":"State",
        },
        transforms_config={
            "img_size":498
        },


        ds_kwargs={}, 
        n_splits=4,
        output_dir = "runs/kf_runs_resnet_2",
        device= device,
        save_every= 5,
        num_workers = 0,
        seed = 42,
        continue_=False
        )
