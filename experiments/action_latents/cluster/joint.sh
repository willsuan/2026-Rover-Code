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
