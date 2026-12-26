# Stage only original simulation observations and independently restored outcomes.
run_suspension_draw() {
    local dest="suspension-$SLURM_JOB_ID" part
    local -a args=(python -u -m action_latents.envelope.draw
        "$local_root/$dest" calibration test geometry lag_grip
        --workers "$SLURM_CPUS_PER_TASK")
    "${args[@]}"
    "${args[@]}" --verify
    for part in calibration test geometry lag_grip;do save_rover_part "$dest" "$part";done
}
