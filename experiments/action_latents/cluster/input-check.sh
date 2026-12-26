# Source runtime.sh and local.sh first. Keep the two passes on the same CPU.
run_rover_inputs() {
    local dest="inputs-$SLURM_JOB_ID"
    load_rover_part source dev
    export PYTHONPATH="$PWD/build/future_inputs:$PYTHONPATH"
    local -a command=(python -u -m action_latents.efficient.audit
        "$local_root/source" reference "$local_root/$dest/dev/check.json")
    "${command[@]}"
    "${command[@]}" --verify
    save_rover_part "$dest" dev
    cp "$local_root/$dest/dev/check.json" "$ROVER_DATA/$dest/check.json"
}
