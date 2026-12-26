# Source runtime.sh and local.sh. Use the same native modules as the input audit.
stage_portable() {
    local fit="$1" calibration="$2" name
    for name in sadl second third small student no_wheels;do
        load_rover_part "$fit" "$name"
    done
    load_rover_part "$calibration" calibration
}

time_portable() {
    local fit="$1" calibration="$2" digest="$3" video="$4" inputs="$5"
    local dest="portable-$SLURM_JOB_ID"
    stage_portable "$fit" "$calibration"
    load_rover_part source dev
    load_rover_part "$inputs" dev
    local dir="$local_root/$dest/speed"
    mkdir -p "$dir"
    local -a measure=(python -u -m action_latents.efficient.timing measure
        "$local_root/source" "$local_root/$fit" reference
        "$local_root/$calibration/calibration/thresholds.json"
        "$local_root/$inputs/dev/check.json" "$dir/records.json"
        --expected "$digest" --video "$video")
    "${measure[@]}" "$dir/A.json"
    "${measure[@]}" "$dir/B.json" --verify
    local -a check=(python -u -m action_latents.efficient.timing check
        "$dir/records.json" "$dir/A.json" "$dir/B.json" "$dir/verdict.json")
    "${check[@]}"
    "${check[@]}" --verify
    save_rover_part "$dest" speed
    cp "$dir/verdict.json" "$ROVER_DATA/$dest/speed.json"
}

check_portable_panel() {
    local fit="$1" calibration="$2" digest="$3" video="$4" panel="$5"
    local dest="portable-$SLURM_JOB_ID"
    local part fault
    local -a archive=()
    case "$panel" in
        dev_clean|dev_blank|dev_wrong_view|dev_gyro_bias|dev_masked|dev_no_wheels)
            part=dev
            fault="${panel#dev_}"
            ;;
        test|geometry|lag_grip) part="$panel";fault=clean ;;
        masked|wrong_view|blank|gyro_bias|no_wheels) part=test;fault="$panel" ;;
        geometry_no_wheels|lag_grip_no_wheels) part="${panel%_no_wheels}";fault=no_wheels ;;
        *) return 1 ;;
    esac
    if [[ "$part" != dev ]];then
        local held="${6:?expected evaluation folder}" sha="${7:?summary digest}"
        load_rover_part "$held" "$panel"
        archive=(--archive "$local_root/$held/$panel" --sha "$sha")
    fi
    stage_portable "$fit" "$calibration"
    load_rover_part source "$part"
    load_rover_part observations "$part-$fault"
    local dir="$local_root/$dest/$panel"
    mkdir -p "$dir"
    local -a check=(python -u -m action_latents.efficient.reconcile
        "$local_root" "$local_root/$fit" reference
        "$local_root/$calibration/calibration/thresholds.json"
        "$dir/replay.json" "$panel" --expected "$digest"
        --video "$video" "${archive[@]}")
    "${check[@]}"
    "${check[@]}" --verify
    save_rover_part "$dest" "$panel"
    cp "$dir/replay.json" "$ROVER_DATA/$dest/$panel.json"
}
