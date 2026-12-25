# Modified for CD-ViTemp (2026): dataset list and run settings changed, --dataset and --shot options added.
# Fine-tunes and evaluates CD-ViTemp.
#   bash main_results.sh --dataset VOT                  1-way 1-shot on the 50 VOT-LT2020 sequences
#   bash main_results.sh --dataset FSVOD500 --shot 5    N-way K-shot on FSVOD-500
#   bash main_results.sh --dataset FSYTV40 --shot 5     N-way K-shot on FSYTV-40
# The scripts run without a display; a notebook may set a plotting backend that is not installed here.
export MPLBACKEND=Agg
usage() {
  echo "usage: bash main_results.sh --dataset <VOT|FSVOD500|FSYTV40> [--shot <K>]"
  exit 1
}
experiment=""
nway_shot=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dataset) [ $# -ge 2 ] || usage; experiment="$2"; shift 2 ;;
    --shot) [ $# -ge 2 ] || usage; nway_shot="$2"; shift 2 ;;
    *) usage ;;
  esac
done
case "$experiment" in
  VOT)
    if [ -n "$nway_shot" ] && [ "$nway_shot" != "1" ]; then
      echo "The VOT-LT2020 experiment is 1-way 1-shot."
      exit 1
    fi
    ;;
  FSVOD500|FSYTV40)
    if [ -z "$nway_shot" ]; then
      usage
    fi
    ;;
  *) usage ;;
esac

if [ "$experiment" != "VOT" ]; then
  # N-way K-shot: the dataset has to be prepared first with tools/prepare_nway.py.
  root=${DETECTRON2_DATASETS:-datasets}
  for part in part1 part2; do
    if [ ! -f "$root/${experiment}-${part}/annotations/${nway_shot}_shot.json" ]; then
      echo "$root/${experiment}-${part} is not prepared for ${nway_shot}-shot. Run tools/prepare_nway.py first."
      exit 1
    fi
  done
  bash download_weights.sh || exit 1
  mkdir -p prototypes_init
  for part in part1 part2; do
    name=${experiment}-${part}
    python3 ./tools/extract_instance_prototypes.py --dataset ${name}_${nway_shot}shot --out_dir prototypes_init --model vitl14 --epochs 1 --use_bbox yes --without_mask True || exit 1
    python3 ./tools/run_sinkhorn_cluster.py --inp prototypes_init/${name}_${nway_shot}shot.vitl14.bbox.pkl --epochs 30 --momentum 0.002 --num_prototypes ${nway_shot} || exit 1
    CUDA_VISIBLE_DEVICES=0 python tools/train_net.py --num-gpus 1 --video-aware --config-file configs/${name}/vitl_shot${nway_shot}_${name}_finetune.yaml MODEL.WEIGHTS weights/trained/few-shot/vitl_0089999.pth DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml OUTPUT_DIR output/vitl/${name}_${nway_shot}shot/ || exit 1
  done
  python tools/merge_split_eval.py --dataset ${experiment} --shot ${nway_shot}
  exit $?
fi

# 1-way 1-shot on VOT-LT2020
datalist=(
ballet
bicycle
bike1
bird1
boat
bull
car1
car16
car3
car6
car8
car9
carchase
cat1
cat2
deer
dog
dragon
f1
following
freesbiedog
freestyle
group1
group2
group3
helicopter
horseride
kitesurfing
liverRun
longboard
nissan
parachute
person14
person17
person19
person2
person20
person4
person5
person7
rollerman
sitcom
skiing
sup
tightrope
uav1
volkswagen
warmup
wingsuit
yamaha
)
shot_list=(
1
)
model_list=(
"l"
#"b"
#"s"
)
bash download_weights.sh || exit 1
for model in "${model_list[@]}"; do
  for weight in weights/trained/few-shot/vit${model}_0089999.pth weights/initial/background/background_prototypes.vit${model}14.pth; do
    if [ ! -f "$weight" ]; then
      echo "Missing file: $weight"
      exit 1
    fi
  done
done
for model in "${model_list[@]}"; do
  for dataset in "${datalist[@]}"; do
    for shot in "${shot_list[@]}"; do
      CUDA_VISIBLE_DEVICES=0 python tools/train_net.py --num-gpus 1 --config-file configs/${dataset}/vit${model}_shot${shot}_${dataset}_finetune.yaml MODEL.WEIGHTS weights/trained/few-shot/vit${model}_0089999.pth DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml OUTPUT_DIR output/vit${model}/${dataset}_${shot}shot/
    done
  done
done
