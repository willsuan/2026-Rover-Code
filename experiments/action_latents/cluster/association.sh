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
