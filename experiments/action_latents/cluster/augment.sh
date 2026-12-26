# Source local.sh first. No held archive, GPU, network or video weights required.
run_rover_augmentation(){
    local parent="$1" joint="$2" name part method dest="augmentation-$SLURM_JOB_ID"
    load_rover_part "$parent" model
    load_rover_part "$joint" model
    for part in fit dev;do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
    done
    local -a cmd=(python -u -m action_latents.augmentation.optimize
        "$local_root" "$local_root/$parent/model" "$local_root/$joint/model"
        "$local_root/$dest")
    "${cmd[@]}" --timing "$local_root/augmentation.json"
    "${cmd[@]}" --verify
    for method in mirror noise mean flow shifted joint; do
        for name in sadl second third; do
            mv "$local_root/$dest/$method/$name" "$local_root/$dest/${method}_$name"
            save_rover_part "$dest" "${method}_$name"
        done
    done
    save_rover_part "$dest" manifest
    cp "$local_root/augmentation.json" "$ROVER_DATA/$dest/seconds.json"
}

run_augmentation_stage(){
    local stage="$1" original="$2" fit="$3" id="$4" name method part fault
    local dest="augmentation-$stage-$SLURM_JOB_ID"
    local -a extra=() outputs
    if [[ "$stage" != dev ]];then extra=(--video "$5" --unlock "$6");fi
    case "$stage" in
        dev|calibration)
            load_rover_part source "$stage"
            load_rover_part observations "$stage-clean"
            outputs=("$stage")
            ;;
        test)
            load_rover_part "$7" calibration
            mkdir -p "$local_root/$dest/calibration"
            cp "$local_root/$7/calibration/thresholds.json" "$local_root/$dest/calibration/"
            extra+=(--calibration "$8")
            for part in test geometry lag_grip;do
                load_rover_part source "$part"
                load_rover_part observations "$part-clean"
            done
            for fault in masked blank wrong_view gyro_bias;do
                load_rover_part observations "test-$fault"
            done
            outputs=(test geometry lag_grip masked blank wrong_view gyro_bias)
            ;;
        *) return 1;;
    esac
    for name in sadl second third;do load_rover_part "$original" "$name";done
    load_rover_part "$fit" manifest
    for method in mirror noise mean flow shifted joint;do
        mkdir "$local_root/$fit/$method"
        for name in sadl second third;do
            load_rover_part "$fit" "${method}_$name"
            mv "$local_root/$fit/${method}_$name" "$local_root/$fit/$method/$name"
        done
    done
    local -a process=(python -u -m action_latents.augmentation.score
        "$local_root" "$local_root/$original" "$local_root/$fit" "$local_root/$dest"
        "$stage" --fit "$id" "${extra[@]}")
    "${process[@]}"
    "${process[@]}" --verify
    for part in "${outputs[@]}";do save_rover_part "$dest" "$part";done
    printf '{"stage":"%s"}\n' "$stage" > "$ROVER_DATA/$dest/stage.json"
}
