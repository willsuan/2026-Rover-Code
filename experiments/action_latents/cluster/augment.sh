# Source local.sh first. No held archive, GPU, network or video weights required.
run_rover_augmentation(){
    local parent="$1" joint="$2" name part method dest="augmentation-$SLURM_JOB_ID"
    load_rover_part "$parent" model
    load_rover_part "$joint" model
    for part in fit dev;do
        load_rover_part source "$part"
        load_rover_part observations "$part-clean"
    done
    local -a cmd=(python -u -m action_latents.augmentation.optimize
        "$local_root" "$local_root/$parent/model" "$local_root/$joint/model"
        "$local_root/$dest")
    "${cmd[@]}" --timing "$local_root/augmentation.json"
    "${cmd[@]}" --verify
    for method in mirror noise mean flow shifted joint; do
        for name in sadl second third; do
            mv "$local_root/$dest/$method/$name" "$local_root/$dest/${method}_$name"
            save_rover_part "$dest" "${method}_$name"
        done
    done
    save_rover_part "$dest" manifest
    cp "$local_root/augmentation.json" "$ROVER_DATA/$dest/seconds.json"
}
