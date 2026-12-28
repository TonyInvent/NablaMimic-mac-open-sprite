"""Jetson scheduling for the rise supervisor, inference and CAN."""
import gc
import json
import os
from pathlib import Path
import select
import socket
from contextlib import contextmanager

from bridge import require

POLICY = Path("/sys/devices/system/cpu/cpufreq/policy4")
SOCKET = "/run/open-sprite-cpu-frequency/lease.sock"


def frequency():
    return {k: (POLICY/k).read_text().strip() for k in
            ("related_cpus", "scaling_min_freq", "scaling_max_freq", "scaling_governor")}


def locked():
    f = frequency()
    require(f["related_cpus"] == "4 5" and
            f["scaling_min_freq"] == f["scaling_max_freq"] == "1344000",
            "Unexpected CPU 4/5 frequency limits")
    return f


def exchange(sock, message, status):
    sock.sendall(message)
    reply = bytearray()
    while not reply.endswith(b"\n"):
        block = sock.recv(4096)
        require(block and len(reply) + len(block) <= 8192, "Invalid frequency response")
        reply.extend(block)
    result = json.loads(reply)
    require(result["status"] == status, f"Frequency service: {result}")
    return result


@contextmanager
def lease(evidence):
    before = evidence["before"] = frequency()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5)
        sock.connect(SOCKET)
        evidence["acquire"] = exchange(sock, b"ACQUIRE 1344000\n", "acquired")
        try:
            evidence["active"] = locked()
            yield sock
            check_lease(sock)
            locked()
        finally:
            evidence["release"] = exchange(sock, b"RELEASE\n", "restored")
            evidence["after"] = frequency()
            require(evidence["after"] == before, "Frequency restoration mismatch")


def check_lease(sock):
    require(not select.select([sock], [], [], 0)[0], "Lost CPU frequency lease")


def actor_layout(pid, threads):
    tids = sorted(int(p.name) for p in Path(f"/proc/{pid}/task").iterdir())
    cpus = {tid: sorted(os.sched_getaffinity(tid)) for tid in tids}
    require(len(tids) == threads and cpus.get(pid) == [4] and
            all(cpus[t] == [5] for t in tids if t != pid), f"Wrong actor layout: {cpus}")
    return cpus


def configure_compute(pid, evidence):
    """Set XSoma's RR policy only on the ready actor and its non-spinning ORT worker."""
    require(os.sched_getaffinity(0)=={3}, "Expected supervisor on CPU 3")
    cpus=actor_layout(pid,2)
    evidence["actor"]=cpus
    evidence["supervisor_cpu"]=3
    scheduled=evidence["compute_schedule"]={}
    for tid in cpus:
        os.sched_setscheduler(tid,os.SCHED_RR,os.sched_param(1))
    require(actor_layout(pid,2)==cpus,"Inference threads changed during scheduling")
    for tid,cores in cpus.items():
        policy=os.sched_getscheduler(tid)
        priority=os.sched_getparam(tid).sched_priority
        require(policy==os.SCHED_RR and priority==1,"Inference scheduler mismatch")
        scheduled[tid]=dict(cpu=cores[0],policy="SCHED_RR",priority=priority)
    print("Verified inference on CPUs 4 and 5 with SCHED_RR 1",flush=True)


def can_layout(pid):
    require(os.sched_getaffinity(pid) == {2} and os.sched_getscheduler(pid) == os.SCHED_FIFO
            and os.sched_getparam(pid).sched_priority == 50, "CAN scheduler mismatch")
    return dict(pid=pid, cpu=2, policy="SCHED_FIFO", priority=50)


@contextmanager
def supervisor_window(evidence):
    """Limit the RR boost to the CPU 3 receive/compute/send loop."""
    require(os.sched_getaffinity(0)=={3}, "Expected supervisor on CPU 3")
    policy=os.sched_getscheduler(0)
    param=os.sched_getparam(0)
    require(policy==os.SCHED_OTHER and param.sched_priority==0,
            "Unexpected initial supervisor scheduler")
    os.sched_setscheduler(0,os.SCHED_RR,os.sched_param(1))
    try:
        require(os.sched_getscheduler(0)==os.SCHED_RR and os.sched_getparam(0).sched_priority==1,
                "Supervisor scheduler mismatch")
        evidence["supervisor_schedule"]=dict(cpu=3,policy="SCHED_RR",priority=1)
        yield
    finally:
        os.sched_setscheduler(0,policy,param)
        evidence["supervisor_restored"]=(os.sched_getscheduler(0)==policy and
                                         os.sched_getparam(0)==param)
        require(evidence["supervisor_restored"],"Supervisor scheduler restoration failed")


@contextmanager
def bounded_replay():
    """Defer cyclic collection only for finite disabled trials."""
    enabled=gc.isenabled()
    if enabled:
        gc.collect()
        gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
