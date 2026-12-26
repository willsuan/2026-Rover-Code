# Alpine provides private, ephemeral job-local SSD space. On a laptop supply
# SLURM_SCRATCH as a private empty directory for the duration of the job.
: "${SLURM_SCRATCH:?set SLURM_SCRATCH to the job temporary directory}"
local_root="$SLURM_SCRATCH/rover-$SLURM_JOB_ID"
mkdir -m 700 "$local_root"
export TMPDIR="$local_root"

# Each writer publishes one immutable tar per partition. This keeps the
# high-latency shared filesystem out of the per-block fsync path.
save_rover_part() {
    local category="$1" part="$2"
    local src="$local_root/$category/$part" dir="$ROVER_DATA/$category"
    local final="$dir/$part.tar" temp="$dir/$part.tmp-$SLURM_JOB_ID"
    [[ "$category" =~ ^[a-z0-9_-]+$ && "$part" =~ ^[a-z0-9_-]+$ ]] || return 1
    test ! -e "$final" && test ! -e "$temp" || return 1
    mkdir -p "$dir"
    tar -C "$src" -cf "$local_root/$category-$part.tar" .
    cp "$local_root/$category-$part.tar" "$temp"
    cmp "$local_root/$category-$part.tar" "$temp"
    mv -Tn "$temp" "$final"
    test ! -e "$temp"
    sha256sum "$final"
}

load_rover_part() {
    local category="$1" part="$2"
    local src="$ROVER_DATA/$category/$part" dst="$local_root/$category/$part"
    [[ "$category" =~ ^[a-z0-9_-]+$ && "$part" =~ ^[a-z0-9_-]+$ ]] || return 1
    mkdir -p "$dst"
    if [[ -f "$src.tar" ]]; then
        # Only local experiment bundles. Reject paths escaping the part,
        # duplicate names, links, device nodes and unexpected topologies.
        python - "$src.tar" "$dst" <<'UNPACK'
import pathlib
import shutil
import sys
import tarfile
root = pathlib.Path(sys.argv[2])
with tarfile.open(sys.argv[1], "r:") as bundle:
    for item in bundle:
        if item.isdir() and item.name == ".":
            continue
        name = item.name.removeprefix("./")
        if (not item.isreg() or not name or name in (".","..") or "/" in name
                or "\\" in name or item.size > 536870912):
            raise ValueError("unexpected archive entry")
        with bundle.extractfile(item) as src, (root/name).open("xb") as dst:
            shutil.copyfileobj(src,dst)
UNPACK
    else
        cp -R "$src/." "$dst/"
    fi
}
