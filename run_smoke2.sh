D=$P/data
rm -rf $P/ckpt/s2 $P/logs/smoke_v2
torchrun --standalone --nproc-per-node=4 train_fsdp.py --dataset real --multi --domains all \
  --mmp_cache $D/mmptrack/cache --wt_root $D/wildtrack/Wildtrack_dataset --wt_cache $D/wildtrack/wt_270x480.npy \
  --mx_root $D/multiviewx/MultiviewX --mx_cache $D/multiviewx/mx_270x480.npy \
  --fusion calibrated --pos_weight 300 --img_h 270 --img_w 480 --batch_per_gpu 8 --workers 8 \
  --steps 60 --warmup 10 --ckpt_every 20 --keep_ckpts 2 --eval_every 30 --val_stride_mid 16 \
  --val_stride 16 --eval_thr 0.5 --lr 1e-4 --lr_backbone 3e-5 --sched cosine --aug --norm pretrained \
  --small_dom_scale 0.5 \
  --pretrained_path $P/weights/vit_base_patch16_224.pth \
  --run_name smoke_v2 --log_dir $P/logs --ckpt_dir $P/ckpt/s2 --node_hours_csv $P/node_hours.csv \
  > $P/logs/smoke_v2.out 2>&1
grep -E "pixel cfg|optimizer:|sampling share|EVALMID|EVALMULTI|NOTE|Traceback|Error|segment_steps|throughput_samples" $P/logs/smoke_v2.out | grep -v Warning
echo "--- ckpt dirs (expect step_0000040 and step_0000060 only):"; ls $P/ckpt/s2
echo "--- eval_hist.jsonl lines (expect 1):"; wc -l < $P/logs/smoke_v2/eval_hist.jsonl
rm -rf $P/ckpt/s2
