# Use one PyTorch CPU thread for each of four independent optimization streams.
# Train the student last in its stream after all three teachers are published.
run_rover_primary() {
    local run="fit-$SLURM_JOB_ID"
    local out="$local_root/$run"
    local apid bpid cpid dpid status pid
    evaluate_sequence() {
        local key="$1" method
        shift
        python -u -m action_latents.fit "$local_root" "$out" --device cpu \
            --timing "$local_root/$key.json" "$@"
        for method in "$@";do save_rover_part "$run" "$method";done
        cp "$local_root/$key.json" "$ROVER_DATA/$run/$key.json"
    }
    evaluate_sequence a sadl second third student & apid=$!
    evaluate_sequence b supervised plain variance & bpid=$!
    evaluate_sequence c sig pooled absolute & cpid=$!
    evaluate_sequence d no_rgb small no_wheels & dpid=$!
    status=0
    for pid in "$apid" "$bpid" "$cpid" "$dpid";do wait "$pid" || status=$?;done
    return "$status"
}
