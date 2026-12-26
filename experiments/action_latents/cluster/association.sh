# Source local.sh first. Only pre-decision RGB, wheel and gyro histories.
run_association_fit(){
    local part dest="association-$SLURM_JOB_ID"
    for part in fit dev;do load_rover_part source "$part";done
    local -a command=(python -u -m action_latents.association.train
        "$local_root" "$local_root/$dest/model")
    "${command[@]}" --timing "$local_root/fit.json"
    "${command[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/fit.json" "$ROVER_DATA/$dest/seconds.json"
}

run_association_study(){
    local stage="$1" fitted="$2" association="$3" primary="$4" video="$5" part
    local dest="matching-$stage-$SLURM_JOB_ID"
    local -a extra=() parts
    load_rover_part "$fitted" model
    case "$stage" in
        calibration) parts=(calibration) ;;
        test)
            load_rover_part "$6" calibration
            mkdir -p "$local_root/$dest/calibration"
            cp "$local_root/$6/calibration/thresholds.json" "$local_root/$dest/calibration/"
            extra=(--cutoffs "$7")
            parts=(test geometry lag_grip)
            ;;
        *) return 1;;
    esac
    for part in "${parts[@]}";do load_rover_part source "$part";done
    local -a cmd=(python -u -m action_latents.association.study
        "$local_root" "$local_root/$fitted/model" "$local_root/$dest" "$stage"
        --association "$association" --primary "$primary" --video "$video" "${extra[@]}")
    "${cmd[@]}"
    "${cmd[@]}" --verify
    for part in "${parts[@]}";do save_rover_part "$dest" "$part";done
    printf '{"stage":"%s"}\n' "$stage" > "$ROVER_DATA/$dest/stage.json"
}
