# Requires job-local storage and the synthetic observation archives. CPU only.
run_impact_fit(){
    local part dest="impact-$SLURM_JOB_ID"
    for part in fit dev;do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
    done
    local -a process=(python -u -m action_latents.impact.train
        "$local_root" "$local_root/$dest/model")
    "${process[@]}" --timing "$local_root/impact.json"
    "${process[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/impact.json" "$ROVER_DATA/$dest/seconds.json"
}
