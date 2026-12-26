# Simulation only. Source inside the staged project on a CPU worker.
build_sampler() {
    local -a flags=()
    if [[ -n "${ROVER_PY_HEADERS:-}" ]]; then
        flags+=("-DPython_INCLUDE_DIR:PATH=$ROVER_PY_HEADERS")
    fi
    cmake -S experiments/action_latents/identification -B build/rate_sampler -G Ninja \
        "${flags[@]}" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)" \
        -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
        -DMUJOCO_DIR="$(python -c 'import mujoco,pathlib; print(pathlib.Path(mujoco.__file__).parent)')"
    cmake --build build/rate_sampler --parallel 1
    export PYTHONPATH="$PWD/build/rate_sampler:$PYTHONPATH"
    python -m action_latents.identification.check
}

run_simulated_pad() {
    local category="pad-$SLURM_JOB_ID" part
    for part in "$@"; do load_rover_part source "$part";done
    local -a cmd=(python -u -m action_latents.identification.record
        "$local_root" "$local_root/$category" "$@" --workers "$SLURM_CPUS_PER_TASK")
    "${cmd[@]}" --timing "$local_root/first.json"
    "${cmd[@]}" --verify --timing "$local_root/repeat.json"
    for part in "$@"; do save_rover_part "$category" "$part"; done
    cp "$local_root/first.json" "$local_root/repeat.json" "$ROVER_DATA/$category/"
}

run_memory_fit() {
    local original="$1" rates="$2" records="$3" part dest="memory-$SLURM_JOB_ID"
    for part in fit dev; do
        load_rover_part source "$part"
        load_rover_part "$records" "$part"
    done
    load_rover_part "$rates" model
    load_rover_part "$original" sadl
    load_rover_part "$original" no_wheels
    local -a command=(python -u -m action_latents.identification.train
        "$local_root" "$local_root/$rates/model" reference "$local_root/$original"
        "$local_root/$records" "$local_root/$dest/model" --fit "$4" --dev "$5")
    "${command[@]}" --timing "$local_root/times.json"
    "${command[@]}" --verify
    save_rover_part "$dest" model
    cp "$local_root/times.json" "$ROVER_DATA/$dest/seconds.json"
}

run_memory_panel() {
    local panel="$1" original="$2" rates="$3" pad="$4" memory="$5" control="$6"
    local dest="memory-$panel-$SLURM_JOB_ID" name part record
    local -a extra=()
    case "$panel" in
        dev|calibration|test|geometry|lag_grip) part="$panel";record="$part" ;;
        substitute) part=test;record=test ;;
        old) part=lag_grip;record=test ;;
        *) return 1 ;;
    esac
    load_rover_part source "$part"
    if [[ "$part" != "$record" ]]; then load_rover_part source "$record";fi
    for name in sadl no_wheels;do load_rover_part "$original" "$name";done
    load_rover_part "$rates" model
    load_rover_part "$pad" "$record"
    load_rover_part "$memory" model
    load_rover_part "$control" "$part"
    if [[ "$panel" != dev ]];then
        extra+=(--video "${10}" --lock "${11}" --rates-cut "${12}")
        if [[ "$panel" != calibration ]];then
            load_rover_part "${13}" calibration
            load_rover_part "${14}" calibration
            mkdir -p "$local_root/$control/calibration" "$local_root/$dest/calibration"
            cp "$local_root/${13}/calibration/thresholds.json" "$local_root/$control/calibration/"
            cp "$local_root/${14}/calibration/thresholds.json" "$local_root/$dest/calibration/"
            extra+=(--thresholds "${15}")
        fi
    fi
    local -a process=(python -u -m action_latents.identification.study
      "$local_root" "$local_root/$original" "$local_root/$rates/model" reference
      "$local_root/$pad" "$local_root/$memory/model" "$local_root/$control"
      "$local_root/$dest" "$panel" --fit "$7" --history "$8" --summary "$9"
      "${extra[@]}")
    "${process[@]}" --timing "$local_root/time.json"
    "${process[@]}" --verify
    save_rover_part "$dest" "$panel"
    cp "$local_root/time.json" "$ROVER_DATA/$dest/seconds.json"
}
