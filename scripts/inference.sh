export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=$(pwd)

python main.py \
    --cfg configs/inference.yaml \
    --mode inference
