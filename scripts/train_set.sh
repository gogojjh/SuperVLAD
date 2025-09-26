##### Train the model on GSV-Cities
python3 train_set.py \
    --train_datasets_folder=/Rocket_ssd/dataset/data_vpr/nordland/images \
    --eval_datasets_folder=/Rocket_ssd/dataset/data_vpr \
    --eval_dataset_name=nordland \
    --foundation_model_path=/Rocket_ssd/image_matching_model_weights/dinov2_vitb14_pretrain.pth \
    --backbone=dino \
    --supervlad_clusters=4 \
    --patience=3 \
    --lr=0.00005 \
    --epochs_num=20 \
    --train_batch_size=1 \
    --freeze_te=8 \
    --save_dir=logs \
    --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth
    # --resume=logs/2025-09-09_16-17-51/last_model_19.pth

# Train the model on Forest-related dataset (such as WildScenes)
# python3 train_forest.py \
#     --train_datasets_folder=/Rocket_ssd/dataset/data_wildscenes/data/WildScenes/WildScenes2d/ \
#     --eval_datasets_folder=/Titan/dataset/data_vpr \
#     --eval_dataset_name=wildscenes \
#     --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth \
#     --backbone=dino \
#     --supervlad_clusters=4 \
#     --crossimage_encoder \
#     --patience=3 \
#     --lr=0.00005 \
#     --epochs_num=20 \
#     --train_batch_size=50 \
#     --freeze_te=8 \
#     --save_dir=logs
