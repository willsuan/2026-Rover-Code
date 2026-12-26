# Source the numerical runtime and local storage helpers before these steps.
run_alignment_fit() {
    local dest="alignment-$SLURM_JOB_ID"
    local device="${1:-cpu}"
    case "$device" in cpu|cuda) ;; *) return 1 ;; esac
    load_rover_part source fit
    local -a fit=(python -u -m action_latents.alignment.train
        "$local_root/source" "$local_root/$dest/model" --device "$device")
    "${fit[@]}" --timing "$local_root/seconds.json"
    "${fit[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/seconds.json" "$ROVER_DATA/$dest/seconds.json"
}
