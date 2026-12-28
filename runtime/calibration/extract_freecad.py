"""Read saved FreeCAD connectors without solving, modifying or executing the assemblies."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import FreeCAD as App

HERE = Path(__file__).resolve().parent
V = App.Vector


def placement(obj, name="Placement"):
    t = obj[name][0].attrib
    return App.Placement(V(*(float(t["P"+k]) for k in "xyz")),
                         App.Rotation(*(float(t["Q"+k]) for k in "0123")))


def extract(path, side):
    with zipfile.ZipFile(path) as z:
        doc = ET.fromstring(z.read("Document.xml"))
    data = {o.get("name"): {p.get("name"): p for p in o.find("Properties")}
            for o in doc.find("ObjectData")}
    frame = placement(data["_03_SOLE"]).inverse()

    def connector(i, prefix, kind=1):
        obj = data[f"Joint{i:03d}"]
        if int(obj["JointType"][0].get("value")) != kind:
            raise ValueError(f"Unexpected joint type at {i}")
        for k in "12":
            part = obj["Reference"+k][0].get("name")
            if part.startswith(prefix):
                return frame.multiply(placement(data[part])).multiply(placement(obj,"Placement"+k))
        raise ValueError(f"No {prefix} connector at {i}")

    def axis(i, prefix, expected):
        t = connector(i, prefix)
        if (t.Rotation.multVec(V(0,0,1))-expected).Length > 1e-7:
            raise ValueError(f"Unexpected axis at {i}")
        return t.Base

    pitch = axis(6, "_04_JOINT", V(0,1,0))
    roll = axis(8, "_03_SOLE", V(1,0,0))
    origin = V(pitch.x,roll.y,pitch.z)
    if abs(roll.z-pitch.z)>1e-6:
        raise ValueError("Skew joint axes")
    rows = []
    for motor, shaft, balls, rod in (("A",15,(18,19),1), ("B",10,(13,14),2)):
        center = axis(shaft, "_04_ANKLE_MOTOR_OUT", V(1,0,0))-origin
        end = [connector(n,"_05_ROD_BEARING",4).Base-origin for n in balls]
        foot, tip = sorted(end,key=lambda v:v.z)
        length = (tip-foot).Length
        # Check the two spherical connectors against the independent rod assembly.
        link = frame.multiply(placement(data[f"_03_ANKLE_LINK_{rod}"]))
        if (link.Base-origin-(tip+foot)*.5).Length>1e-6 or abs(
                link.Rotation.multVec(V(0,0,1)).dot(tip-foot)) < length-1e-6:
            raise ValueError("Bearing centers disagree with assembly")
        center.x = tip.x
        radius = tip-center
        if abs(radius.y)<1 or abs(radius.z)>.001 or length<1:
            raise ValueError("Expected near-horizontal reference crank")
        rows.append(dict(side=side,motor=motor,shaft_joint=shaft,ball_joints=balls,
                         center=list(center),neutral_arm=list(radius),foot_anchor=list(foot),
                         rod_length=length,crank_radius=radius.Length))
    return dict(file=path.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                sole_origin_mm=list(origin),links=rows)


def render(rows):
    content = ["// Generated from FreeCAD by calibration/extract_freecad.py. Lengths in mm.",
               "#pragma once", "namespace ankle {",
               "struct Link { double cx,cy,cz, ry,rz, fx,fy,fz, length; };",
               "inline constexpr Link links[4] = {"]
    for r in rows:
        x = r["center"]+r["neutral_arm"][1:]+r["foot_anchor"]+[r["rod_length"]]
        content.append("    {"+", ".join(f"{v:.10f}" for v in x)+"}, // "+r["side"]+" "+r["motor"])
    return "\n".join(content+["};","}",""])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assembly",type=Path)
    ap.add_argument("--compare",type=Path,nargs="*",default=[])
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    def read(folder):
        return [extract(folder/f"02-LEG-{side}.FCStd",side) for side in ("LEFT","RIGHT")]
    documents=read(args.assembly)
    comparisons=[]
    for folder in args.compare:
        previous=read(folder)
        delta=max(abs(x-y) for a,b in zip(documents,previous) for u,v in zip(a["links"],b["links"])
                  for key in ("center","neutral_arm","foot_anchor") for x,y in zip(u[key],v[key]))
        comparisons.append(dict(folder=folder.as_posix(),max_coordinate_difference_mm=delta,
                                hashes=[p["sha256"] for p in previous]))
    report=dict(documents=documents,comparisons=comparisons,units="mm",frame="neutral sole axes at pitch-roll intersection")
    output=render([r for d in documents for r in d["links"]])
    header=HERE.parent/"native"/"ankle_geometry.hpp"
    if args.write:
        (HERE/"geometry.json").write_text(json.dumps(report,indent=2)+"\n")
        header.write_text(output)
    elif output!=header.read_text():
        raise ValueError("Assembly differs from generated header")
    print(output,comparisons)
