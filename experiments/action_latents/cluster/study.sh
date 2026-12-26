# Source local.sh first. Call with a fit category and either primary or video.
run_rover_development() {
    local category="$1" suite="$2" name
    local -a models groups
    load_rover_part source dev
    load_rover_part observations dev-clean
    case "$suite" in
        primary)
            models=(sadl second third supervised plain variance sig pooled absolute no_rgb small student no_wheels)
            groups=(core blind)
            load_rover_part observations dev-no_wheels
            ;;
        video)
            models=(frozen hybrid)
            groups=(video)
            load_rover_part video-fp32 dev
            ;;
        *) return 1 ;;
    esac
    for name in "${models[@]}";do load_rover_part "$category" "$name";done
    local dest="dev-$SLURM_JOB_ID"
    local -a command=(python -u -m action_latents.study "$local_root"
        "$local_root/$category" "$local_root/$dest" "$suite")
    "${command[@]}"
    "${command[@]}" --verify
    for name in "${groups[@]}" selection;do save_rover_part "$dest" "$name";done
    cp "$local_root/$dest/selection/$suite.json" "$ROVER_DATA/$dest/$suite.json"
}
