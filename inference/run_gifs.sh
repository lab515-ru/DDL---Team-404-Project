#!/bin/bash
# usage: bash inference/run_gifs.sh val      -> $P/results/val      (MMPTRACK validation rec 0 x5 scenes + WILDTRACK + MultiviewX validation)
#        bash inference/run_gifs.sh testing  -> $P/results/testing  (MMPTRACK TEST rec 0 x5 scenes; WILDTRACK/MultiviewX have no test split)
# One process per model, each on its own GPU. Add a model line (e.g. a ViViT export) to MODELS later;
# the clip arguments (--rec 0 --start 0 --n 40 --stride 1 --cam 0 --thr 0.6) must stay identical across models.
cd $P/code
SET=${1:-val}
if [ "$SET" != "val" ] && [ "$SET" != "testing" ]; then echo "usage: run_gifs.sh val|testing"; exit 1; fi
SPLIT=val; [ "$SET" = "testing" ] && SPLIT=test
OUT=$P/results/$SET
mkdir -p $OUT $P/logs/bev
MODELS=("bl_s2 vit_large_patch16_224 vit-l" "vb_s2 vit_base_patch16_224 vit-b")
i=0
for M in "${MODELS[@]}"; do
  read -r EXP ARCH TAG <<< "$M"
  (
    export CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=4
    LOG=$P/logs/gifs_${SET}_${TAG}.log
    rm -f $LOG
    for D in mmp_cafe_shop mmp_industry_safety mmp_lobby mmp_office mmp_retail; do
      python inference/bev.py --domain $D --split $SPLIT --rec 0 --n 40 --cam 0 --export $P/weights/exports/$EXP.pt \
        --arch $ARCH --tag $TAG --gif_dir $OUT >> $LOG 2>&1
    done
    if [ "$SET" = "val" ]; then
      for D in wildtrack multiviewx; do
        python inference/bev.py --domain $D --split val --n 40 --cam 0 --export $P/weights/exports/$EXP.pt \
          --arch $ARCH --tag $TAG --gif_dir $OUT >> $LOG 2>&1
      done
    fi
  ) &
  i=$((i+1))
done
wait
ls -lh $OUT
