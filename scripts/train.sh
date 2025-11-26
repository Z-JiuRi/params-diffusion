#!/bin/bash
export PYTHONPATH=$PYTHONPATH:$(pwd)

cfg_path="configs/train.yaml"
loss_type="MSELoss"
prediction_type="eps"

exp_name="${loss_type}_${prediction_type}_$(date +'%m%d_%H%M')"
msg=${1:-""}

mkdir -p exps/${exp_name}/checkpoints
mkdir -p exps/${exp_name}/logs
mkdir -p exps/${exp_name}/results/{violin,heatmap} # diff violin
mkdir -p exps/${exp_name}/configs

if [ -n "${msg}" ]; then
  echo "Message: ${msg}" > exps/${exp_name}/logs/message.txt
fi

# 更新配置文件
yq --yaml-output "
  .train.exp_name = \"${exp_name}\"
" "${cfg_path}" > "${cfg_path}tmp.tmp" && mv "${cfg_path}tmp.tmp" "${cfg_path}"

cp ${cfg_path} exps/${exp_name}/configs/

nohup python -u main.py \
        --cfg ${cfg_path} \
        --mode train \
        > exps/${exp_name}/logs/train.log 2>&1 &

sleep 1
tail -f exps/${exp_name}/logs/train.log
