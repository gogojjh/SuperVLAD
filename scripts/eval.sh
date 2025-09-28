# Dataset Foramt
# dataset/images/
#   queries/xxx.jpg
#   database/xxx.jpg

# python3 eval.py \
#     --eval_datasets_folder=/Titan/dataset/data_vpr \
#     --eval_dataset_name=pitts30k \
#     --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth \
#     --backbone=dino \
#     --supervlad_clusters=4 \
#     --crossimage_encoder \
#     --infer_batch_size=8

# python3 eval.py \
#     --eval_datasets_folder=/Titan/dataset/data_vpr \
#     --eval_dataset_name=pitts30k \
#     --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD_self_train_forest.pth \
#     --backbone=dino \
#     --supervlad_clusters=4 \
#     --crossimage_encoder \
#     --infer_batch_size=8

python3 eval.py \
    --eval_datasets_folder=/Rocket_ssd/dataset/data_vpr \
    --eval_dataset_name=botanicgarden \
    --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth \
    --backbone=dino \
    --supervlad_clusters=4 \
    --infer_batch_size=64 \
    --val_positive_dist_threshold 5 \
    --save_dir=eval_single \
    --resize 224 224

    # --crossimage_encoder \