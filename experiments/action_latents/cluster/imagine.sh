# Source local.sh and the pinned numerical runtime before calling these helpers.
# Keep model selection separate from fitting. The fit process cannot read test.
run_view_fit() {
    local part
    for part in fit dev;do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
    done
    local dest="generator-$SLURM_JOB_ID"
    local -a train=(python -u -m action_latents.imagine.learn
        "$local_root" "$local_root/$dest/model")
    "${train[@]}" --timing "$local_root/generator.json"
    "${train[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/generator.json" "$ROVER_DATA/$dest/seconds.json"
}

run_view_study() {
    local fitted="$1" signature="$2" panel="$3"
    local part=dev fault=clean
    local -a opts=()
    if [[ "$panel" != dev ]];then
        opts=(--primary "$4" --video "$5" --unlock "$6")
        case "$panel" in
            test|geometry|lag_grip) part="$panel" ;;
            masked|blank|wrong_view|gyro_bias|no_wheels) part=test;fault="$panel" ;;
            *) return 1 ;;
        esac
    fi
    load_rover_part "$fitted" model
    load_rover_part source "$part"
    load_rover_part observations "$part-$fault"
    local dest="views-$SLURM_JOB_ID"
    local -a process=(python -u -m action_latents.imagine.study
        "$local_root" "$local_root/$fitted/model" "$local_root/$dest" "$panel"
        --model "$signature" "${opts[@]}")
    "${process[@]}" --timing "$local_root/views.json"
    "${process[@]}" --verify
    save_rover_part "$dest" "$panel"
    cp "$local_root/views.json" "$ROVER_DATA/$dest/seconds.json"
}
