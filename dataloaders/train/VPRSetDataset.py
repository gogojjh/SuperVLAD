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
from math import comb

logging.getLogger('PIL.PngImagePlugin').setLevel(logging.WARNING)

default_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

DEFAULT_DIST_THRESHOLD = 25.0 # meters
DEFAULT_ORI_THRESHOLD = 60.0  # degrees

class VPRSetDataset(Dataset):
    def __init__(self,
                 base_path: str,
                 split: str = 'train',
                 set_size: int = 5,
                 set_per_place: int = 4,
                 min_set_per_place: int = 4,
                 place_dist_threshold: float = DEFAULT_DIST_THRESHOLD,
                 place_ori_threshold: float = DEFAULT_ORI_THRESHOLD,
                 random_sample_from_each_place: bool = True,
                 transform=default_transform
                 ):
        """
        A dataset class for creating unordered sets of images for VPR.
        
        Args:
            base_path (str): The base path to the dataset, which contains 'train', 'val', 'test' folders.
            split (str): The dataset split to use ('train', 'val', or 'test').
            set_size (int): The number of images to sample for each set.
            place_dist_threshold (float): The distance threshold in meters to group images into the same place.
            place_ori_threshold (float): The orientation threshold in degrees to group images into the same place.
            random_sample_from_each_place (bool): If True, randomly samples images from each place.
            transform: A list of transforms to apply to the images.
        """
        super(VPRSetDataset, self).__init__()
        self.base_path = base_path
        self.split = split
        self.set_size = set_size
        self.set_per_place = set_per_place
        self.min_set_per_place = min_set_per_place
        self.place_dist_threshold = place_dist_threshold
        self.place_ori_threshold = place_ori_threshold
        self.random_sample_from_each_place = random_sample_from_each_place
        self.transform = transform
        
        # Combined dataframe from both database and queries for the given split
        self.dataframe = self._get_combined_dataframe(split)
        
        # Find and group images by place based on coordinate and orientation thresholds
        self.dataframe = self._get_places_from_poses(self.dataframe)

        # Get the unique place IDs from the grouped dataframe
        self.places_ids = np.random.permutation(pd.unique(self.dataframe.index))
        
    def _get_combined_dataframe(self, split):
        """Loads all image files from the database/ and queries/ folders of the specified split."""
        
        split_path = Path(self.base_path) / split
        all_data = []

        for sub_dir in ['database', 'queries']:
            folder_path = split_path / sub_dir
            if folder_path.exists():
                logging.info(f"Loading files from {folder_path}...")
                files = sorted([f for f in os.listdir(folder_path) if f.endswith('.jpg')])
                if files:
                    data = self._parse_filenames(files, split, sub_dir)
                    all_data.append(data)
                else:
                    logging.warning(f"No .jpg files found in {folder_path}.")

        if not all_data:
            raise ValueError(f"No images found for split '{split}' in {self.base_path}. Check if the folder structure is correct (e.g., {split}/database/ or {split}/queries/).")
            
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df

    def _parse_filenames(self, filenames, split, sub_dir):
        """Parses location metadata from filenames."""
        data = []
        for fname in filenames:
            # Format: @utm_east@utm_north@@@latitude@longitude@@@yaw@pitch@roll@height@timestamp_str@scene(img_id).jpg
            try:
                parts = fname.split('@')
                utm_east, utm_north = parts[1], parts[2]
                lat, lon = parts[5], parts[6]
                yaw, pitch, roll, height = parts[9], parts[10], parts[11], parts[12]
                timestamp_str, scene_img_id = parts[13], parts[14]
                scene_name = scene_img_id.split('(')[0]
                img_id = scene_img_id.split('(')[1].replace(').jpg', '')
                data.append({
                    'utm_east': float(utm_east),
                    'utm_north': float(utm_north),
                    'latitude': float(lat),
                    'longitude': float(lon),
                    'yaw': float(yaw),
                    'pitch': float(pitch),
                    'roll': float(roll),
                    'height': float(height),
                    'timestamp_str': timestamp_str,
                    'scene': scene_name,
                    'img_id': int(img_id),
                    'filename': fname,
                    'split': split,
                    'split_type': sub_dir # 'database' or 'queries'
                })
            except Exception as e:
                data.append({
                    'utm_east': float(utm_east),
                    'utm_north': float(utm_north),
                    'latitude': float(0.0),
                    'longitude': float(0.0),
                    'yaw': float(0.0),
                    'pitch': float(0.0),
                    'roll': float(0.0),
                    'height': float(0.0),
                    'timestamp_str': timestamp_str,
                    'scene': scene_name,
                    'img_id': img_id,
                    'filename': fname,
                    'split': split,
                    'split_type': sub_dir
                })
        return pd.DataFrame(data)

    def _get_places_from_poses(self, df):
        """Groups images into places based on distance and orientation thresholds."""
        df['place_id'] = -1
        place_id_counter = 0

        # We use UTM coordinates for distance calculation (more accurate than lat/lon)
        positions = np.stack([df['utm_east'], df['utm_north']], axis=1)
        yaw_rad = np.deg2rad(df['yaw'])
        
        # Use NearestNeighbors for efficient radius search
        nbrs = NearestNeighbors(radius=self.place_dist_threshold).fit(positions)
        
        for i in range(len(df)):
            if df.at[i, 'place_id'] == -1:
                df.at[i, 'place_id'] = place_id_counter
                indices = nbrs.radius_neighbors([positions[i]], return_distance=False)[0]
                for j in indices:
                    if df.at[j, 'place_id'] == -1:
                        rot_i = R.from_euler('z', yaw_rad[i])
                        rot_j = R.from_euler('z', yaw_rad[j])
                        delta_rot = R.inv(rot_i) * rot_j
                        angle_diff = np.abs(delta_rot.as_euler('zxy', degrees=True)[0])
                        if angle_diff < self.place_ori_threshold:
                            df.at[j, 'place_id'] = place_id_counter
                
                place_id_counter += 1

        # Filter out places that do not have enough images to form self.min_set_per_place combinations
        place_sizes = df.groupby('place_id')['place_id'].transform('size')
        combination_counts = place_sizes.apply(lambda n: comb(n, self.set_size))
        res = df[combination_counts >= self.min_set_per_place]
        logging.info(f"Split '{self.split}' grouped into {len(pd.unique(res['place_id']))} places after filtering.")

        return res.set_index('place_id')

    def __getitem__(self, index):
        place_id = self.places_ids[index]
        place_df = self.dataframe.loc[place_id]

        # Sample self.set_per_place sets, each with set_size unique images (without replacement within each set)
        # Ensure that all sampled sets are unique (no duplicate sets)
        sets_imgs = []
        used_indices_sets = set()
        tries = 0
        max_tries = 10 * self.set_per_place
        indexs = [i for i in range(len(place_df))]

        while len(sets_imgs) < self.set_per_place and tries < max_tries:
            sampled_indices = tuple(np.random.choice(indexs, size=self.set_size, replace=False))
            
            if sampled_indices not in used_indices_sets:
                used_indices_sets.add(sampled_indices)
                sampled_df = place_df.iloc[list(sampled_indices)]
                imgs = []
                for _, row in sampled_df.iterrows():
                    img_path = Path(self.base_path) / self.split / row['split_type'] / row['filename']
                    img = self.image_loader(str(img_path))
                    if self.transform is not None:
                        img = self.transform(img)
                    imgs.append(img)
                sets_imgs.append(torch.stack(imgs))

            tries += 1

        if len(sets_imgs) < self.set_per_place:
            raise RuntimeError(f"Could not sample {self.set_per_place} sets from place {place_id} after {max_tries} tries.")

        # NOTE: contrary to image classification where __getitem__ returns only one image 
        # in VPRSetDataset, we return a place, which is a Tesor of K sets (K=self.set_per_place)
        # this will return a Tensor of shape [K, set_size, channels, height, width]. This needs to be taken into account 
        # in the Dataloader (which will yield batches of shape [BS, K, set_size, channels, height, width])
        sets_imgs_tensor = torch.stack(sets_imgs)
        
        return sets_imgs_tensor, torch.tensor([place_id] * self.set_per_place)

    def __len__(self):
        # The number of unique places in the dataset
        return len(self.places_ids)

    @staticmethod
    def image_loader(path):
        return Image.open(path).convert('RGB')

if __name__ == '__main__':
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from datetime import datetime
    import argparse

    parser = argparse.ArgumentParser(description="VPRSetDataset parameters")
    parser.add_argument('--dataset_path', type=str, default='/Rockset_ssd/datasets/data_vpr/botanicgarden/images', help='Path to the dataset')
    parser.add_argument('--place_dist_threshold', type=float, default=10.0, help='Distance threshold for grouping places')
    parser.add_argument('--place_ori_threshold', type=float, default=60.0, help='Orientation threshold (in degrees) for grouping places')
    parser.add_argument('--num_show_batches', type=int, default=5, help='Number of batches to show')
    args = parser.parse_args()
    
    print(f"--- Starting VPRSetDataset Test ---")
    train_dataset = VPRSetDataset(
        base_path=args.dataset_path,
        split='train',
        set_size=5,
        place_dist_threshold=args.place_dist_threshold,
        place_ori_threshold=args.place_ori_threshold,
        transform=T.Compose([
            T.Resize((224, 224)),
            T.ToTensor()
        ])
    )
    print(f"Dataset created successfully with {len(train_dataset)} unique places.")
    
    # Check if the dataframe is empty
    if len(train_dataset) == 0:
        print("Dataset is empty after filtering. Please check your data path and thresholds.")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=1,
        pin_memory=True
    )
    
    viz_flag = True
    print("DataLoader created. Starting to iterate over batches...")
    for batch_idx, (images, place_ids) in enumerate(train_loader):
        print(f"Images shape: {images.shape} (BS x N x S x C x H x W) with Place: {place_ids.tolist()}")

        if viz_flag:
            # Visualize images[0][i] for i in range(images.shape[1]) as rows in one figure
            N = images.shape[1]
            fig, axes = plt.subplots(N, images.shape[2], figsize=(4*images.shape[2], 4*N))
            df = train_loader.dataset.dataframe
            
            for i in range(N):
                set_imgs = images[0][i]  # (set_size, C, H, W)
                place_id = place_ids[0][i].item()
                set_df = df.loc[place_id]
                if isinstance(set_df, pd.Series): 
                    set_df = set_df.to_frame().T
                
                utm_easts = set_df['utm_east'].values[:set_imgs.shape[0]]
                utm_norths = set_df['utm_north'].values[:set_imgs.shape[0]]
                yaws = set_df['yaw'].values[:set_imgs.shape[0]]
                timestamp_strs = set_df['timestamp_str'].values[:set_imgs.shape[0]]
                for j in range(set_imgs.shape[0]):
                    img = np.clip(set_imgs[j].permute(1,2,0).numpy(), 0, 1)
                    ax = axes[i, j] if N > 1 else axes[j]
                    ts = timestamp_strs[j]
                    if 'msls' in args.dataset_path:
                        date_str = ts
                    else:
                        date_str = datetime.fromtimestamp(float(ts[:10]+'.'+ts[10:])).strftime('%Y-%m-%d')
                    ax.imshow(img)
                    ax.axis('off')
                    ax.set_title(f"Place {place_id} Img {j+1}\n{date_str}\nUTM:{utm_easts[j]:.1f},{utm_norths[j]:.1f}\nYaw:{yaws[j]:.1f}")
            
            plt.tight_layout()
            plt.savefig(f"logs/wildscenes_dataloader_set_{batch_idx}.jpg")
            plt.close()

        if batch_idx >= args.num_show_batches: break