# Same staging and data ownership as imagine.sh. CPU only.
run_joint_fit(){
    local base="$1" part dest="joint-$SLURM_JOB_ID"
    load_rover_part "$base" model
    for part in fit dev;do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
    done
    local -a fit=(python -u -m action_latents.imagine.joint_train "$local_root"
        "$local_root/$base/model" "$local_root/$dest/model")
    "${fit[@]}" --timing "$local_root/joint.json"
    "${fit[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/joint.json" "$ROVER_DATA/$dest/seconds.json"
}

run_joint_study(){
    local parent="$1" fitted="$2" signature="$3" panel="$4"
    local part=dev fault=clean
    local -a opts=()
    if [[ "$panel" != dev ]];then
        opts=(--primary "$5" --video "$6" --unlock "$7")
        case "$panel" in
            test|geometry|lag_grip) part="$panel" ;;
            masked|blank|wrong_view|gyro_bias|no_wheels) part=test;fault="$panel" ;;
            *) return 1 ;;
        esac
    fi
    load_rover_part "$parent" model
    load_rover_part "$fitted" model
    load_rover_part source "$part"
    load_rover_part observations "$part-$fault"
    local dest="joint-views-$SLURM_JOB_ID"
    local -a process=(python -u -m action_latents.imagine.joint_study
        "$local_root" "$local_root/$parent/model" "$local_root/$fitted/model"
        "$local_root/$dest" "$panel" --model "$signature" "${opts[@]}")
    "${process[@]}" --timing "$local_root/joint_study.json"
    "${process[@]}" --verify
    save_rover_part "$dest" "$panel"
    cp "$local_root/joint_study.json" "$ROVER_DATA/$dest/seconds.json"
}
