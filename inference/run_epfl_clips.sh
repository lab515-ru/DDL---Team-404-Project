# EPFL-RLC clips for every model in MODELS (same 40 frames and threshold for all). Add a line to add a model.
cd $P/code
MODELS=("bl_s2 vit_large_patch16_224 vit-l" "vb_s2 vit_base_patch16_224 vit-b")
i=0
for M in "${MODELS[@]}"; do
  read -r EXP ARCH TAG <<< "$M"
  (
    export CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=4
    python inference/epfl_clip.py --export $P/weights/exports/$EXP.pt --arch $ARCH --tag $TAG --n 40 --thr 0.6 \
      --gif_dir $P/results/testing > $P/logs/epfl_clip_${TAG}.log 2>&1
  ) &
  i=$((i+1))
done
wait
ls -lh $P/results/testing | grep epfl
