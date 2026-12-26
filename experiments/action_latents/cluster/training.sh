# Input sets are frozen at the start of each run. Holdout data is absent.
stage_rover_training() {
    local part
    for part in fit dev; do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
        if [[ " $* " == *" no_wheels "* ]]; then
            load_rover_part observations "$part-no_wheels"
        fi
        if [[ " $* " == *" hybrid "* || " $* " == *" frozen "* ]]; then
            load_rover_part "video-${ROVER_PRECISION:-fp32}" "$part"
        fi
    done
}

run_rover_fit() {
    local device="$1"
    shift
    test "$#" -gt 0
    stage_rover_training "$@"
    local run="fit-$SLURM_JOB_ID"
    local dest="$local_root/$run"
    python -u -m action_latents.fit "$local_root" "$dest" "$@" \
        --epochs "${ROVER_EPOCHS:-24}" --device "$device" \
        --video "${ROVER_PRECISION:-fp32}" --timing "$local_root/$run.json"
    if [[ "${ROVER_VERIFY:-0}" == 1 ]]; then
        python -u -m action_latents.fit "$local_root" "$dest" "$@" \
            --epochs "${ROVER_EPOCHS:-24}" --device "$device" \
            --video "${ROVER_PRECISION:-fp32}" --verify
    fi
    for name in "$@"; do
        save_rover_part "$run" "$name"
    done
    cp "$local_root/$run.json" "$ROVER_DATA/$run/timings.json"
}
