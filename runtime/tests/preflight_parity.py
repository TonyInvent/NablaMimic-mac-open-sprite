"""Time parallel MuJoCo checks against saved complete preflight reports. No device access."""
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import rise_session as r


def check(cfg, origin, dest):
    capture=next(Path(s) for s in (origin/"capture.log").read_text().splitlines()
                 if s.startswith(str(origin.parent/"supine-")))
    sensor=r.baseline(cfg,capture)
    previous=r.read(origin/"transport.json")
    dest.mkdir()
    for source in ("rehearsal","xsoma/normal"):
        folder=dest/source
        folder.mkdir(parents=True)
        for name in ("can.json","can.json.tx.csv"):
            (folder/name).symlink_to((origin/source/name).resolve())
    start=time.monotonic()
    passed=r.simulate(cfg,sensor,dest,measured=True,parallel=True)
    seconds=time.monotonic()-start
    replay=r.read(dest/"transport.json")
    assert passed is previous["passed"] and replay["parallel"] is True
    for key,value in previous.items():
        assert replay[key]==value, f"Replay mismatch in {origin.name}: {key}"
    result=dict(source=origin.name,matched=True,cases=len(replay["cases"]),passed=passed,
                original_elapsed_s=(origin/"transport.json").stat().st_mtime-
                    (origin/"rehearsal/session.json").stat().st_mtime,
                replay_elapsed_s=seconds,
                source_sha256=hashlib.sha256((origin/"transport.json").read_bytes()).hexdigest())
    r.save(dest/"comparison.json",result)
    print(result,flush=True)


if __name__=="__main__":
    cfg=r.Config(sys.argv[1])
    root=Path(sys.argv[2])
    root.mkdir()
    for path in map(Path,sys.argv[3:]):
        check(cfg,path,root/path.name)
