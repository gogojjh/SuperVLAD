python3 eval.py \
    --eval_datasets_folder=/Titan/dataset/data_vpr \
    --eval_dataset_name=wildscenes \
    --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth \
    --backbone=dino \
    --supervlad_clusters=4 \
    --crossimage_encoder \
    --infer_batch_size=8

python3 eval.py \
    --eval_datasets_folder=/Titan/dataset/data_vpr \
    --eval_dataset_name=wildscenes \
    --resume=/Rocket_ssd/image_matching_model_weights/SuperVLAD_self_train.pth \
    --backbone=dino \
    --supervlad_clusters=4 \
    --crossimage_encoder \
    --infer_batch_size=8