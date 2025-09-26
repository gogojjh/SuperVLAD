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

DEFAULT_DIST_THRESHOLD = 25.0 # meters
DEFAULT_ORI_THRESHOLD = 60.0  # degrees

class VPRSetDataset(Dataset):
    def __init__(self,
                 base_path: str,
                 split: str = 'train',
                 set_size: int = 5,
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
        
        # We combine database and queries for training/validation/testing
        for sub_dir in ['database', 'queries']:
            folder_path = split_path / sub_dir
            if folder_path.exists():
                logging.info(f"Loading files from {folder_path}...")
                
                # Scan files in the directory
                files = sorted([f for f in os.listdir(folder_path) if f.endswith('.jpg')])
                
                if files:
                    # 'split_type' stores whether the image came from 'database' or 'queries'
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
                        # Check relative orientation
                        delta_yaw = np.abs(yaw_rad[i] - yaw_rad[j])
                        # Normalize angle to be between 0 and 180 degrees
                        delta_yaw = np.minimum(delta_yaw, 2 * np.pi - delta_yaw)
                        if np.rad2deg(delta_yaw) < self.place_ori_threshold:
                            df.at[j, 'place_id'] = place_id_counter
                
                place_id_counter += 1

        # Filter out places that do not have enough images to form a set
        res = df[df.groupby('place_id')['place_id'].transform('size') >= self.set_size]
        logging.info(f"Split '{self.split}' grouped into {len(pd.unique(res['place_id']))} places after filtering.")
        return res.set_index('place_id')

    def __getitem__(self, index):
        # Select a random place from the unique place IDs
        place_id = self.places_ids[index]
        place_df = self.dataframe.loc[place_id]

        # NOTE: We sample without replacement (replace=False) to ensure image uniqueness within a set
        place_df = place_df.sample(n=self.set_size, replace=False)
            
        imgs = []
        for _, row in place_df.iterrows():
            # Correct path construction: base_path / split / split_type ('database' or 'queries') / filename
            img_path = Path(self.base_path) / self.split / row['split_type'] / row['filename']
            img = self.image_loader(str(img_path))
            if self.transform is not None:
                img = self.transform(img)
            imgs.append(img)
            
        # Stack images to form a tensor of shape (set_size, C, H, W)
        return torch.stack(imgs), torch.tensor(place_id).repeat(self.set_size)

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
    parser.add_argument('--dataset_path', type=str, default='/Rockset_ssd/datasets/botanicgarden/images', help='Path to the dataset')
    parser.add_argument('--place_dist_threshold', type=float, default=5.0, help='Distance threshold for grouping places')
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
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor()
        ])
    )
    print(f"Dataset created successfully with {len(train_dataset)} unique places.")
    
    # Check if the dataframe is empty
    if len(train_dataset) == 0:
        print("Dataset is empty after filtering. Please check your data path and thresholds.")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=2,  # Example batch size
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    print("DataLoader created. Starting to iterate over batches...")
    
    for batch_idx, (images, place_ids) in enumerate(train_loader):
        print(f"Batch {batch_idx + 1}")
        print(f"Images tensor shape: {images.shape} (Batch x Set_Size x C x H x W)")
        print(f"Place IDs: {place_ids.tolist()}")

        # Visualize the first set of images in the batch
        set_to_plot = images[0]  # Shape: (set_size, C, H, W)
        fig, axes = plt.subplots(1, set_to_plot.shape[0], figsize=(4 * set_to_plot.shape[0], 4))
        fig.suptitle(f"Example Image Set from Place ID: {place_ids[0][0].item()} (Set Size: {set_to_plot.shape[0]})", fontsize=12)

        # --- Get utm_east and utm_north for each image in the set ---
        place_id = place_ids[0][0].item()
        df = train_loader.dataset.dataframe
        set_df = df.loc[place_id]
        if isinstance(set_df, pd.Series):
            set_df = set_df.to_frame().T
        utm_easts = set_df['utm_east'].values[:set_to_plot.shape[0]]
        utm_norths = set_df['utm_north'].values[:set_to_plot.shape[0]]
        yaws = set_df['yaw'].values[:set_to_plot.shape[0]]
        timestamp_strs = set_df['timestamp_str'].values[:set_to_plot.shape[0]]


        for i in range(set_to_plot.shape[0]):
            # Convert from (C, H, W) to (H, W, C) for plotting
            img = set_to_plot[i].permute(1, 2, 0).numpy() 
            # Clip values to [0, 1] for correct plotting in case of tiny floating point errors
            img = np.clip(img, 0, 1) 
            timestamp_str = timestamp_strs[i]
            if 'msls' in args.dataset_path:
                date_str = timestamp_str
            else:
                timestamp = float(timestamp_str[:10] + '.' + timestamp_str[10:])
                date_str = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d')
            title = f"Image {i+1} ({date_str})\nUTM: {utm_easts[i]:.2f}, {utm_norths[i]:.2f}, Yaw: {yaws[i]:.2f}"
            if set_to_plot.shape[0] == 1:
                axes.imshow(img)
                axes.axis('off')
                axes.set_title(title)
            else:
                axes[i].imshow(img)
                axes[i].axis('off')
                axes[i].set_title(title)

        plt.tight_layout()
        plt.show()

        if batch_idx >= args.num_show_batches: break