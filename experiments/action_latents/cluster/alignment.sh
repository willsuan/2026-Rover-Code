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

run_alignment_decisions() {
    local origin="$1" source="$2" reader="$3" signature="$4" lock="$5"
    local levels="$6" cut="$7" geometric="$8" base="$9" original="${10}"
    local rates="${11}" previous="${12}" weights="${13}" alarm="${14}"
    local dest="agreement-$origin-$SLURM_JOB_ID" key
    case "$origin" in original|fresh) ;; *) return 1 ;; esac
    load_rover_part "$source" test
    for key in "$reader" "$weights" "$rates";do load_rover_part "$key" model;done
    for key in "$levels" "$geometric" "$original" "$previous" "$alarm";do
        load_rover_part "$key" calibration
    done
    load_rover_part "$base" sadl
    load_rover_part "$base" no_wheels
    local -a run=(python -u -m action_latents.alignment.consequence
        "$local_root/$source" "$origin" "$local_root/$dest"
        --signature "$signature" --lock "$lock" --cut "$cut"
        --reader "$local_root/$reader/model" --thresholds "$local_root/$levels"
        --prior "$local_root/$geometric/calibration/thresholds.json"
        --models "$local_root/$base" --reference reference
        --rates "$local_root/$rates/model" --weights "$local_root/$weights/model"
        --original "$local_root/$original/calibration/thresholds.json"
        --previous "$local_root/$previous/calibration/thresholds.json"
        --alarm "$local_root/$alarm/calibration/thresholds.json")
    "${run[@]}" --timing "$local_root/seconds.json"
    "${run[@]}" --verify
    save_rover_part "$dest" "$origin"
    cp "$local_root/seconds.json" "$ROVER_DATA/$dest/seconds.json"
}
