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
