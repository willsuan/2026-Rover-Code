# Recover full development poses and actual first-contact points on the producer.
restore_drives() {
    local dest="replay-$SLURM_JOB_ID"
    load_rover_part source dev
    local -a cmd=(python -u -m action_latents.scene_record "$local_root/source"
        "$local_root/$dest/scenes")
    "${cmd[@]}"
    "${cmd[@]}" --verify
    save_rover_part "$dest" scenes
    (cd "$local_root/$dest/scenes" && python - <<'PY'
from pathlib import Path
from rover_replay.records import canonical,digest
print(canonical({p.name:digest(p.read_bytes()) for p in Path(".").glob("start-*.json")}).decode())
PY
    ) > "$ROVER_DATA/$dest/scenes.json"
}
