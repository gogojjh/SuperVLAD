# Dataset Foramt
# dataset/images/
#   queries/xxx.jpg
#   database/xxx.jpg

python3 eval.py \
    --eval_datasets_folder=/Rocket_ssd/dataset/data_vpr \
    --eval_dataset_name=wildscenes \
    --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth \
    --backbone=dino \
    --supervlad_clusters=4 \
    --infer_batch_size=64 \
    --val_positive_dist_threshold 10 \
    --save_dir=eval_set \
    --resize 224 224 \
    --viz_diff_matrix
