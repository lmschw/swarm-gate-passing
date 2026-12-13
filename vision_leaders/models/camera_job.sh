#!/bin/bash
# Imitation limits: narrower cameras and agents without the colour ring, each trained with the small baseline's
# protocol (behaviour cloning on 20 runs, 5 DAgger rounds of 30, 4 epochs; the same training courses), then
# rounds 3-5 scored on the validation courses and the best of them on the held-out courses.
cd "$(dirname "$0")/.."
G="--sense-range 6 --sticky-targets --sticky-half-angle 90 --loose-radius 3.5 --post-avoid 0.3"
F="python -m vision_leaders.full"

pick() {   # the model with the best validation score in an evaluate output
    grep '^models/' "$1" | sed -E 's/^(\S+)\s*:.*every gate ([0-9.]+).*/\2 \1/' | sort -g | tail -1 | cut -d' ' -f2
}

for v in "fov45 --fov 45" "plain --agents plain" "face --agents face" "fov90 --fov 90"; do
    set -- $v; tag=$1; shift
    echo "=== $tag: training ($(date))"
    $F train --out models/motionnet_$tag.pt --epochs 4 --save-data data/full_$tag "$@" $G > models/train_full_$tag.log 2>&1
    echo "=== $tag: validation ($(date))"
    $F evaluate rule models/motionnet_${tag}_dagger3.pt models/motionnet_${tag}_dagger4.pt models/motionnet_$tag.pt \
        --seeds 200 60 --save models/eval_${tag}_val.json $G > models/eval_${tag}_val.txt 2>&1
    best=$(pick models/eval_${tag}_val.txt)
    echo "=== $tag: held-out, $best ($(date))"
    $F evaluate rule $best --save models/eval_${tag}_test.json $G > models/eval_${tag}_test.txt 2>&1
done

# the baseline (180 deg, colour ring) under the same picking: rounds 3-4 on validation (round 5 is in eval_full_val)
echo "=== baseline: validation ($(date))"
$F evaluate rule models/motionnet_dagger3.pt models/motionnet_dagger4.pt --seeds 200 60 \
    --save models/eval_base_val.json $G > models/eval_base_val.txt 2>&1
grep '^models/motionnet.pt ' models/eval_full_val.txt >> models/eval_base_val.txt
best=$(pick models/eval_base_val.txt)
echo "=== baseline: held-out, $best ($(date))"
$F evaluate rule $best --save models/eval_base_test.json $G > models/eval_base_test.txt 2>&1
echo "=== done ($(date))"
