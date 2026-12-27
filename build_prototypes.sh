#!/bin/bash
# Modified for CD-ViTemp (2026): dataset list changed.
# The scripts run without a display; a notebook may set a plotting backend that is not installed here.
export MPLBACKEND=Agg
if [ ! -d "prototypes_init" ]; then
  mkdir "prototypes_init"
  echo "prototypes_init folder created."
else
  echo "prototypes_init folder already exists."
fi
data_list=(
"ballet"
"bicycle"
"bike1"
"bird1"
"boat"
"bull"
"car1"
"car16"
"car3"
"car6"
"car8"
"car9"
"carchase"
"cat1"
"cat2"
"deer"
"dog"
"dragon"
"f1"
"following"
"freesbiedog"
"freestyle"
"group1"
"group2"
"group3"
"helicopter"
"horseride"
"kitesurfing"
"liverRun"
"longboard"
"nissan"
"parachute"
"person14"
"person17"
"person19"
"person2"
"person20"
"person4"
"person5"
"person7"
"rollerman"
"sitcom"
"skiing"
"sup"
"tightrope"
"uav1"
"volkswagen"
"warmup"
"wingsuit"
"yamaha"
)
shot_list=(
1
)
model_list=(
"l"
)
for model in "${model_list[@]}"; do
  for dataset in "${data_list[@]}"; do
    for shot in ${shot_list[@]}; do
      python3 ./tools/extract_instance_prototypes.py   --dataset ${dataset}_${shot}shot --out_dir prototypes_init --model vit${model}14 --epochs 1 --use_bbox yes --without_mask True
      echo "extract_instance_prototypes with vit${model} for ${shot}shot ${dataset} done, save at prototypes_init dir."
      python3 ./tools/run_sinkhorn_cluster.py  --inp  prototypes_init/${dataset}_${shot}shot.vit${model}14.bbox.pkl  --epochs 30 --momentum 0.002    --num_prototypes ${shot}
      echo "run_sinkhorn_cluster with vit${model} for ${shot}shot ${dataset} done, save at prototypes_init dir."
    done
  done
done
