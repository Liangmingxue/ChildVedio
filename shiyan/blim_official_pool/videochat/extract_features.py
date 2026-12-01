"""Extract the published features for the original dev and official evaluation candidates."""
import json
from pathlib import Path
import shutil
import sys
import tarfile

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "run/aligned_std"
manifest = json.loads((RUN / "shortlists_iv2_anet_16f.json").read_text())
wanted = {vid for split in ("dev", "test") for row in manifest[split] for vid in row["cands"]}
out = HERE / "assets/features"
out.mkdir(parents=True, exist_ok=True)
missing = {vid for vid in wanted if not (out / f"{vid}.pth").is_file()}
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
    for member in archive:
        filename = Path(member.name).name
        if member.isfile() and filename.endswith(".pth") and filename[:-4] in missing:
            dest = out / filename
            part = dest.with_suffix(".part")
            with archive.extractfile(member) as source, part.open("wb") as target:
                shutil.copyfileobj(source, target)
            part.replace(dest)
            missing.remove(filename[:-4])
print(f"Extracted official features for {len(wanted) - len(missing)}/{len(wanted)} candidate videos.", flush=True)
if missing:
    raise SystemExit(f"Official archive is missing {len(missing)} candidate videos: {sorted(missing)[:8]}")
