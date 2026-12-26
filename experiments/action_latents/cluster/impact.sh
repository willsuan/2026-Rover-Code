# Requires job-local storage and the synthetic observation archives. CPU only.
run_impact_fit(){
    local part dest="impact-$SLURM_JOB_ID"
    for part in fit dev;do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
    done
    local -a process=(python -u -m action_latents.impact.train
        "$local_root" "$local_root/$dest/model")
    "${process[@]}" --timing "$local_root/impact.json"
    "${process[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/impact.json" "$ROVER_DATA/$dest/seconds.json"
}

run_impact_stage(){
    local stage="$1" previous="$2" fitted="$3" signature="$4" part fault
    local dest="impact-$stage-$SLURM_JOB_ID"
    local -a extra=() results
    if [[ "$stage" != dev ]];then
        extra=(--video "$5" --selection "$6")
    fi
    case "$stage" in
        dev|calibration)
            load_rover_part source "$stage"
            load_rover_part observations "$stage-clean"
            results=("$stage")
            ;;
        test)
            load_rover_part "$7" calibration
            mkdir -p "$local_root/$dest/calibration"
            cp "$local_root/$7/calibration/thresholds.json" "$local_root/$dest/calibration/"
            extra+=(--cutoffs "$8")
            for part in test geometry lag_grip;do
                load_rover_part source "$part"
                load_rover_part observations "$part-clean"
            done
            for fault in masked blank wrong_view gyro_bias;do
                load_rover_part observations "test-$fault"
            done
            results=(test geometry lag_grip masked blank wrong_view gyro_bias)
            ;;
        *) return 1;;
    esac
    for part in sadl second third;do load_rover_part "$previous" "$part";done
    load_rover_part "$fitted" model
    local -a measure=(python -u -m action_latents.impact.study
        "$local_root" "$local_root/$previous" "$local_root/$fitted/model"
        "$local_root/$dest" "$stage" --fit "$signature" "${extra[@]}")
    "${measure[@]}" --timing "$local_root/impact-study.json"
    "${measure[@]}" --verify
    for part in "${results[@]}"; do save_rover_part "$dest" "$part";done
    cp "$local_root/impact-study.json" "$ROVER_DATA/$dest/seconds.json"
}
