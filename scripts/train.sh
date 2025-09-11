python3 train.py \
    --train_datasets_folder=/Titan/dataset/data_vpr/gsv_city/ \
    --eval_datasets_folder=/Titan/dataset/data_vpr \
    --eval_dataset_name=msls \
    --foundation_model_path=/Rocket_ssd/image_matching_model_weights/dinov2_vitb14_pretrain.pth \
    --backbone=dino \
    --supervlad_clusters=4 \
    --crossimage_encoder \
    --patience=3 \
    --lr=0.00005 \
    --epochs_num=20 \
    --train_batch_size=60 \
    --freeze_te=8 \
    --save_dir=logs

#   --resume=logs/2025-09-09_16-17-51/last_model_19.pth