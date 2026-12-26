# Stage only original simulation observations and independently restored outcomes.
run_suspension_draw() {
    local dest="suspension-$SLURM_JOB_ID" part
    local -a args=(python -u -m action_latents.envelope.draw
        "$local_root/$dest" calibration test geometry lag_grip
        --workers "$SLURM_CPUS_PER_TASK")
    "${args[@]}"
    "${args[@]}" --verify
    for part in calibration test geometry lag_grip;do save_rover_part "$dest" "$part";done
}

# Reuse the fitted models and probability cutoffs. Only new geometric scores
# get calibrated. Supply record categories, never a host or account name.
run_suspension_panel() {
    local panel="$1" draw="$2" sha="$3" base="$4" original="$5" rates="$6" previous="$7" weights="$8" alarm="$9"
    local dest="sweep-$panel-$SLURM_JOB_ID" part key
    local -a extra=()
    case "$panel" in
        calibration|test|geometry|lag_grip) part="$panel" ;;
        masked|wrong_view|blank) part=test ;;
        *) return 1 ;;
    esac
    if [[ "$panel" != calibration ]]; then
        local levels="${10:?missing new calibration}"
        load_rover_part "$levels" calibration
        mkdir -p "$local_root/$dest/calibration"
        cp "$local_root/$levels/calibration/thresholds.json" "$local_root/$dest/calibration/"
        extra=(--thresholds "${11:?missing calibration digest}")
    fi
    load_rover_part "$draw" "$part"
    load_rover_part "$base" sadl
    load_rover_part "$base" no_wheels
    load_rover_part "$rates" model
    load_rover_part "$weights" model
    for key in "$original" "$previous" "$alarm"; do load_rover_part "$key" calibration; done
    local -a replay=(python -u -m action_latents.envelope.study
        "$local_root/$draw" "$local_root/$dest" "$panel" --source "$sha"
        --models "$local_root/$base" --reference reference
        --rates "$local_root/$rates/model" --weights "$local_root/$weights/model"
        --original "$local_root/$original/calibration/thresholds.json"
        --previous "$local_root/$previous/calibration/thresholds.json"
        --alarm "$local_root/$alarm/calibration/thresholds.json" "${extra[@]}")
    "${replay[@]}" --timing "$local_root/seconds.json"
    "${replay[@]}" --verify
    save_rover_part "$dest" "$panel"
    cp "$local_root/seconds.json" "$ROVER_DATA/$dest/seconds.json"
}
