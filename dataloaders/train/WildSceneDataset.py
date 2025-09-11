import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation as R
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from sklearn.neighbors import NearestNeighbors
import logging

logging.getLogger('PIL.PngImagePlugin').setLevel(logging.WARNING)

default_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

BASE_PATH = '/path/to/your/wildscenes'
all_scenes = {
    'train': ["V-01", "V-02", "V-03"],
    'test': ["K-01", "K-03"]
}
default_dist_threshold = 10.0
default_ori_threshold = 30.0

class WildScenesDataset(Dataset):
    def __init__(self,
                 split='train',
                 img_per_place=4,
                 min_img_per_place=4,
                 dist_threshold=default_dist_threshold,
                 ori_threshold=default_ori_threshold,
                 random_sample_from_each_place=True,
                 transform=default_transform,
                 base_path=BASE_PATH
                 ):
        super(WildScenesDataset, self).__init__()
        self.base_path = base_path
        self.img_per_place = img_per_place
        self.min_img_per_place = min_img_per_place
        self.dist_threshold = dist_threshold
        self.ori_threshold = ori_threshold
        self.random_sample_from_each_place = random_sample_from_each_place
        self.transform = transform
        
        self.dataframe = self.__getdataframes(split)
        
        self.places_ids = np.random.permutation(pd.unique(self.dataframe.index))
        self.total_nb_images = len(self.dataframe)
        
    def __getdataframes(self, split):
        sequence_names = all_scenes[split]
        all_data = []
        for seq in sequence_names:
            poses_path = Path(self.base_path) / seq / 'poses2d.csv'
            poses_df = pd.read_csv(poses_path, sep=' ').sort_index()
            poses_df = poses_df.rename(columns={poses_df.columns[0]: 'ts'})
            poses_df = poses_df.set_index('ts')
            for col in poses_df.columns[1:]:
                poses_df[col] = pd.to_numeric(poses_df[col], errors='coerce')
            poses_df['sequence'] = seq

            image_names = sorted(os.listdir(Path(self.base_path) / seq / 'image'))
            poses_df['image_name'] = image_names
            all_data.append(poses_df)

        combined_df = pd.concat(all_data, ignore_index=True)
        df_place_id = self._get_places_from_poses(combined_df)
        return df_place_id
    
    def _get_places_from_poses(self, df):
        df['place_id'] = -1
        place_id_counter = 0

        # Extract position and quaternion data
        positions = np.stack([df['x'], df['y'], df['z']], axis=1)
        quaternions = np.stack([df['qx'], df['qy'], df['qz'], df['qw']], axis=1)
        nbrs = NearestNeighbors(radius=self.dist_threshold).fit(positions)
        for i in range(len(df)):
            if df.at[i, 'place_id'] == -1:
                df.at[i, 'place_id'] = place_id_counter
                indices = nbrs.radius_neighbors([positions[i]], return_distance=False)[0]
                
                for j in indices:
                    if df.at[j, 'place_id'] == -1:
                        mat1 = np.eye(4)
                        mat1[:3, :3] = R.from_quat(quaternions[i]).as_matrix()
                        mat1[:3, 3] = positions[i]
                        mat2 = np.eye(4)
                        mat2[:3, :3] = R.from_quat(quaternions[j]).as_matrix()
                        mat2[:3, 3] = positions[j]

                        rel_tf = np.linalg.inv(mat1) @ mat2
                        rot_error = R.from_matrix(rel_tf[:3, :3]).magnitude() * 180 / np.pi
                        if rot_error < self.ori_threshold: df.at[j, 'place_id'] = place_id_counter
                
                place_id_counter += 1

        res = df[df.groupby('place_id')['place_id'].transform('size') >= self.min_img_per_place]
        return res.set_index('place_id')

    def __getitem__(self, index):
        place_id = self.places_ids[index]
        place = self.dataframe.loc[place_id]

        if self.random_sample_from_each_place:
            place = place.sample(n=self.img_per_place)
        else:
            place = place.sort_values(by=['timestamp'], ascending=False)
            place = place[: self.img_per_place]
            
        imgs = []
        for i, row in place.iterrows():
            img_path = Path(self.base_path) / row['sequence'] / 'image' / row['image_name']
            img = self.image_loader(str(img_path))
            if self.transform is not None:
                img = self.transform(img)
            else:
                img = T.ToTensor()(img)
            imgs.append(img)
            
        return torch.stack(imgs), torch.tensor(place_id).repeat(self.img_per_place)

    def __len__(self):
        return len(self.places_ids)

    @staticmethod
    def image_loader(path):
        return Image.open(path).convert('RGB')

if __name__ == '__main__':
    from torch.utils.data import DataLoader
    
    ################################# 
    train_dataset = WildScenesDataset(
        split='train',
        base_path='/Rocket_ssd/dataset/data_wildscenes/data/WildScenes/WildScenes2d/',
        img_per_place=4,
        min_img_per_place=4,
        transform=None
    )
    print(f"Train dataset created with {len(train_dataset)} places")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    print("Train dataloader created")
    
    for batch_idx, (images, place_ids) in enumerate(train_loader):
        print(f"Batch {batch_idx + 1}")
        print(f"Images shape: {images.shape}")
        print(f"Place IDs: {place_ids}")

        import matplotlib.pyplot as plt
        import numpy as np
        imgs_to_plot = images[0]  # shape: (img_per_place, channels, height, width)
        num_imgs = imgs_to_plot.shape[0]
        fig, axes = plt.subplots(1, num_imgs, figsize=(4 * num_imgs, 4))
        if num_imgs == 1:
            axes = [axes]
        for i in range(num_imgs):
            img = (imgs_to_plot[i].cpu().numpy() * 255.0).astype(np.uint8)
            img = np.transpose(img, (1, 2, 0))  # (H, W, C)
            axes[i].imshow(img)
            axes[i].axis('off')
            axes[i].set_title(f'Image {i+1}')
        plt.tight_layout()
        plt.show()

        # break

    print("Test completed")
