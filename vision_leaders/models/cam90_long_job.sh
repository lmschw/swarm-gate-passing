#!/bin/bash
# Longer PPO fine-tune of the 90 deg camera-teacher network: 100 iterations at lr 5e-5 (the 40-iteration run at
# 1e-4 was still improving at iteration 35 and stopped early on KL at 40), checkpoints every 10 on the
# validation courses, the best on the held-out courses.
cd "$(dirname "$0")/.."
G="--sense-range 6 --sticky-targets --sticky-half-angle 90 --loose-radius 3.5 --post-avoid 0.3"
F="python -m vision_leaders.full"
out=models/motionnet_cam90_rllong

pick() {   # the model with the best validation score in an evaluate output
    grep '^models/' "$1" | sed -E 's/^(\S+)\s*:.*every gate ([0-9.]+).*/\2 \1/' | sort -g | tail -1 | cut -d' ' -f2
}

echo "=== PPO ($(date))"
python -m vision_leaders.full_rl --init models/motionnet_cam90.pt --out $out.pt --teacher camera \
    --iterations 100 --save-every 5 --update-samples 100000 --miss-penalty 0 --lr 5e-5 $G > models/rl_cam90_long.log 2>&1
echo "=== validation ($(date))"
$F evaluate rule-fov90 $(for i in 10 20 30 40 50 60 70 80 90; do echo ${out}_it$i.pt; done) $out.pt --seeds 200 60 \
    --save models/eval_cam90_rllong_val.json $G > models/eval_cam90_rllong_val.txt 2>&1
best=$(pick models/eval_cam90_rllong_val.txt)
echo "=== held-out, $best ($(date))"
$F evaluate rule-fov90 $best --save models/eval_cam90_rllong_test.json $G > models/eval_cam90_rllong_test.txt 2>&1
echo "=== done ($(date))"
