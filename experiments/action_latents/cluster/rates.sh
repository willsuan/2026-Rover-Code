# Source after runtime.sh and local.sh. Only locally generated simulation archives.
run_rate_fit() {
    local stage="rates-$SLURM_JOB_ID" part
    for part in fit dev; do load_rover_part source "$part"; done
    local -a process=(python -u -m action_latents.missing_rates.train
      "$local_root" "$local_root/$stage/model")
    "${process[@]}" --timing "$local_root/rates.json"
    "${process[@]}" --verify
    save_rover_part "$stage" model
    cp "$local_root/rates.json" "$ROVER_DATA/$stage/seconds.json"
}

run_rate_panel() {
    local panel="$1" original="$2" learned="$3" fit="$4" part
    local dest="rates-$panel-$SLURM_JOB_ID"
    local -a extras=()
    case "$panel" in
       dev|calibration|test|geometry|lag_grip) part="$panel" ;;
       gyro_bias|noise_low|noise_high|frozen_yaw|wrong_view|masked|blank|frozen_video) part=test ;;
       *) return 1 ;;
    esac
    if [[ "$panel" != dev ]]; then extras+=(--video "$5" --lock "$6"); fi
    if [[ "$panel" != dev && "$panel" != calibration ]]; then
        load_rover_part "$7" calibration
        mkdir -p "$local_root/$dest/calibration"
        cp "$local_root/$7/calibration/thresholds.json" "$local_root/$dest/calibration/"
        extras+=(--thresholds "$8")
    fi
    load_rover_part source "$part"
    load_rover_part "$learned" model
    load_rover_part "$original" sadl
    load_rover_part "$original" no_wheels
    local -a command=(python -u -m action_latents.missing_rates.study
      "$local_root" "$local_root/$original" reference "$local_root/$learned/model"
      "$local_root/$dest" "$panel" --fit "$fit" "${extras[@]}")
    "${command[@]}" --timing "$local_root/timing.json"
    "${command[@]}" --verify
    save_rover_part "$dest" "$panel"
    cp "$local_root/timing.json" "$ROVER_DATA/$dest/seconds.json"
}
