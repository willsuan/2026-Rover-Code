# Run calibration once, then pass its printed digest to the evaluation job.
# The fitted archives and lock files may be supplied by different runs only
# when the model, training curve and observation identities agree exactly.
run_rover_score() {
    local stage="$1" cat_core="$2" cat_video="$3" primary="$4" video="$5"
    local name part fault
    local dest="eval-$SLURM_JOB_ID"
    local -a panels parts command
    for name in sadl second third supervised plain variance sig pooled absolute no_rgb small student no_wheels; do
        load_rover_part "$cat_core" "$name"
    done
    for name in frozen hybrid; do
        load_rover_part "$cat_video" "$name"
        mv "$local_root/$cat_video/$name" "$local_root/$cat_core/$name"
    done
    command=(python -u -m action_latents.evaluation "$local_root" "$local_root/$cat_core"
        experiments/action_latents/locks "$local_root/$dest" --primary "$primary" --video "$video")
    case "$stage" in
        calibration)
            panels=(calibration)
            parts=(calibration)
            ;;
        test)
            local source="${6:?calibration category}" identity="${7:?calibration digest}"
            load_rover_part "$source" calibration
            mkdir -p "$local_root/$dest/calibration"
            cp "$local_root/$source/calibration/thresholds.json" "$local_root/$dest/calibration/"
            panels=(test geometry lag_grip masked blank wrong_view gyro_bias no_wheels
                geometry_no_wheels lag_grip_no_wheels bf16 geometry_bf16 lag_grip_bf16)
            parts=(test geometry lag_grip)
            command+=(--calibrated "$identity")
            ;;
        *) return 1 ;;
    esac
    for part in "${parts[@]}"; do
        load_rover_part source "$part"
        for fault in clean no_wheels; do load_rover_part observations "$part-$fault";done
        load_rover_part video-fp32 "$part"
        if [[ "$stage" == test ]];then load_rover_part video-bf16 "$part";fi
        if [[ "$part" == test ]];then
            for fault in masked blank wrong_view gyro_bias; do
                load_rover_part observations "test-$fault"
            done
        fi
    done
    "${command[@]}" "${panels[@]}"
    "${command[@]}" "${panels[@]}" --verify
    for part in "${panels[@]}";do save_rover_part "$dest" "$part";done
}
