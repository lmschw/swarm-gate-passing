#!/bin/bash
# Narrow cameras with the camera-only teacher (full train --teacher camera), and how much PPO fine-tuning
# salvages of the narrow-camera networks of either teacher. Same DAgger protocol as camera_job.sh.
cd "$(dirname "$0")/.."
G="--sense-range 6 --sticky-targets --sticky-half-angle 90 --loose-radius 3.5 --post-avoid 0.3"
F="python -m vision_leaders.full"

pick() {   # the model with the best validation score in an evaluate output
    grep '^models/' "$1" | sed -E 's/^(\S+)\s*:.*every gate ([0-9.]+).*/\2 \1/' | sort -g | tail -1 | cut -d' ' -f2
}

for fov in 90 45; do
    tag=cam$fov
    echo "=== $tag: training ($(date))"
    $F train --out models/motionnet_$tag.pt --fov $fov --teacher camera --epochs 4 --save-data data/full_$tag $G \
        > models/train_full_$tag.log 2>&1
    echo "=== $tag: validation ($(date))"
    $F evaluate rule-fov$fov models/motionnet_${tag}_dagger3.pt models/motionnet_${tag}_dagger4.pt \
        models/motionnet_$tag.pt --seeds 200 60 --save models/eval_${tag}_val.json $G > models/eval_${tag}_val.txt 2>&1
    best=$(pick models/eval_${tag}_val.txt)
    echo "=== $tag: held-out, $best ($(date))"
    $F evaluate rule-fov$fov $best --save models/eval_${tag}_test.json $G > models/eval_${tag}_test.txt 2>&1
done

# PPO from the picked network of each narrow camera and teacher, anchored to that teacher's labels
for run in "fov90 full models/motionnet_fov90_dagger4.pt" "fov45 full models/motionnet_fov45_dagger3.pt" \
           "cam90 camera $(pick models/eval_cam90_val.txt)" "cam45 camera $(pick models/eval_cam45_val.txt)"; do
    set -- $run; tag=$1; teacher=$2; init=$3; fov=${tag: -2}
    echo "=== $tag: PPO from $init ($(date))"
    python -m vision_leaders.full_rl --init $init --out models/motionnet_${tag}_rl.pt --teacher $teacher \
        --iterations 40 --save-every 5 --update-samples 100000 --miss-penalty 0 --lr 1e-4 $G > models/rl_$tag.log 2>&1
    echo "=== $tag: PPO validation ($(date))"
    $F evaluate rule-fov$fov models/motionnet_${tag}_rl_it10.pt models/motionnet_${tag}_rl_it20.pt \
        models/motionnet_${tag}_rl_it30.pt models/motionnet_${tag}_rl.pt --seeds 200 60 \
        --save models/eval_${tag}_rl_val.json $G > models/eval_${tag}_rl_val.txt 2>&1
    best=$(pick models/eval_${tag}_rl_val.txt)
    echo "=== $tag: PPO held-out, $best ($(date))"
    $F evaluate rule-fov$fov $best --save models/eval_${tag}_rl_test.json $G > models/eval_${tag}_rl_test.txt 2>&1
done
echo "=== done ($(date))"
