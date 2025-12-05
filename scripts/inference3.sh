# # 使用DDPM采样
# python sample.py --checkpoint checkpoints/latest.pt --num_samples 10

# # 使用DDIM采样（更快）
# python sample.py --checkpoint checkpoints/latest.pt --num_samples 10 --use_ddim --ddim_steps 50

# export CUDA_VISIBLE_DEVICES=1

data_ids="09513 09614 09846 09957"

for data_id in $data_ids; do
    echo "inference ${data_id} using x"
    python inference.py \
        --checkpoint exps/exp4/checkpoints/latest.pt \
        --external_cond data/test/conditions/${data_id}.pth \
        --output_dir inference/x/${data_id} \
        --use_ddim \
        --ddim_steps 50
done

for data_id in $data_ids; do
    echo "inference ${data_id} using v"
    python inference.py \
        --checkpoint exps/exp5/checkpoints/latest.pt \
        --external_cond data/test/conditions/${data_id}.pth \
        --output_dir inference/v/${data_id} \
        --use_ddim \
        --ddim_steps 50
done

for data_id in $data_ids; do
    echo "inference ${data_id} using eps"
    python inference.py \
        --checkpoint exps/exp6/checkpoints/latest.pt \
        --external_cond data/test/conditions/${data_id}.pth \
        --output_dir inference/eps/${data_id} \
        --use_ddim \
        --ddim_steps 50
done