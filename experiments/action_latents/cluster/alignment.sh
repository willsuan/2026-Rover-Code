# Source the numerical runtime and local storage helpers before these steps.
run_alignment_fit() {
    local dest="alignment-$SLURM_JOB_ID"
    local device="${1:-cpu}"
    case "$device" in cpu|cuda) ;; *) return 1 ;; esac
    load_rover_part source fit
    local -a fit=(python -u -m action_latents.alignment.train
        "$local_root/source" "$local_root/$dest/model" --device "$device")
    "${fit[@]}" --timing "$local_root/seconds.json"
    "${fit[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/seconds.json" "$ROVER_DATA/$dest/seconds.json"
}

run_alignment_review() {
    local part="$1" weights="$2" signature="$3"
    local dest="cropped-$part-$SLURM_JOB_ID"
    local -a extra=()
    case "$part" in
        dev) ;;
        calibration) extra=(--lock "$4") ;;
        test|geometry|lag_grip)
            load_rover_part "$5" calibration
            mkdir -p "$local_root/$dest/calibration"
            cp "$local_root/$5/calibration/thresholds.json" "$local_root/$dest/calibration/"
            extra=(--lock "$4" --cut "$6")
            ;;
        *) return 1 ;;
    esac
    load_rover_part "$weights" model
    load_rover_part source "$part"
    local -a check=(python -u -m action_latents.alignment.study
        "$local_root/source" "$local_root/$weights/model" "$local_root/$dest"
        "$part" --signature "$signature" "${extra[@]}")
    "${check[@]}" --timing "$local_root/seconds.json"
    "${check[@]}" --verify
    save_rover_part "$dest" "$part"
    cp "$local_root/seconds.json" "$ROVER_DATA/$dest/seconds.json"
}
