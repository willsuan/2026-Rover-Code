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
