export PYTHONPATH=$PYTHONPATH:$(pwd)

exp_dir=exps/exp2

mkdir -p ${exp_dir}
mkdir -p ${exp_dir}/logs

nohup python core/train.py \
    --cfg configs/config.yaml \
    --exp_dir ${exp_dir} \
    > ${exp_dir}/logs/outputs.log 2>&1 &

sleep 5
tail -f ${exp_dir}/logs/outputs.log