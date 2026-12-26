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
