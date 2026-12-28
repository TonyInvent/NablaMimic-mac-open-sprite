"""Check the recorded rise handoff with the original XSoma header, without devices."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import qualify_xsoma as x


def replay(cfg, base, binary):
    from motion_controller.core import Pad
    rows=np.loadtxt(base/"state.csv",delimiter=",",skiprows=1)
    q0=np.asarray(json.loads((base/"report.json").read_text())["pose"]["joint_rad"])
    order=x.order_hash(cfg.motors)
    def frames():
        start=x.clock()
        for i,row in enumerate(rows):
            time.sleep(max(0,start+i*20_000_000-x.clock())/1e9)
            stamp=x.clock()
            state=x.HEADER.pack(b"SPRT",1,1,i+1,stamp,order)+row[3:65].astype("<f8").tobytes()
            yield state,stamp,row[65:72],Pad(tuple(row[-3:]))
    for mode in ("normal","delay"):
        a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        cmd=[sys.executable,"-B",x.__file__,"--worker",cfg.release,str(b.fileno()),mode]
        packets=[]
        with a,b,x.child(cmd,pass_fds=(b.fileno(),)) as proc:
            b.close()
            a.settimeout(15)
            x.require(a.recv(64)==b"ready","Worker startup")
            x.steps(cfg,a,frames(),packets.append,mode,{},q0)
            a.close()
        x.require(proc.returncode==0 and len(packets)==(401 if mode=="normal" else 101),"Incomplete replay")
        subprocess.run([binary],input=b"".join(packets),check=True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        binary=Path(tmp)/"check"
        subprocess.run(["g++","-std=c++17","-I",x.XS/"runtime/native/src",
                        Path(__file__).with_suffix(".cpp"),"-o",binary],check=True)
        replay(x.Config(sys.argv[1]),Path(sys.argv[2]),binary)
