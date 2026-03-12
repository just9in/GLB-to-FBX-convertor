#!/usr/bin/env python3
"""
GLB → FBX Converter  (offline, no Blender, CLI)
Uses trimesh to read GLB and a built-in FBX ASCII writer.

Install:
  python3 -m pip install trimesh numpy

Usage:
  python3 glb_to_fbx.py model.glb                  # writes model.fbx next to input
  python3 glb_to_fbx.py model.glb output.fbx        # explicit output path
  python3 glb_to_fbx.py model.glb -o C:/Assets/     # write into a folder
  python3 glb_to_fbx.py *.glb -o C:/Assets/         # batch convert (shell glob)
"""

import os, random, sys, time, argparse
from pathlib import Path
import trimesh
import numpy as np

# ── FBX ASCII writer ──────────────────────────────────────────────────────────

def _uid():
    return random.randint(100_000_000, 999_999_999_999)


def _write_fbx_ascii(scene, out_path: str):
    """Write a trimesh Scene to FBX 7.4 ASCII. No native libs needed."""
    if isinstance(scene, trimesh.Trimesh):
        scene = trimesh.scene.scene.Scene({'Mesh': scene})

    # gather triangle meshes
    meshes = [(n, g) for n, g in scene.geometry.items()
              if isinstance(g, trimesh.Trimesh)]
    if not meshes:
        raise ValueError("No triangle meshes found in the GLB file.")

    geom_ids  = {n: _uid() for n, _ in meshes}
    model_ids = {n: _uid() for n, _ in meshes}
    root_id   = 0

    L = []
    def w(s=""): L.append(s)

    ts = time.strftime("%Y-%m-%d %H:%M:%S:000")

    # Header
    w("; FBX 7.4.0 project file")
    w(f"; Created {ts}")
    w("")
    w("FBXHeaderExtension:  {")
    w("\tFBXHeaderVersion: 1003")
    w("\tFBXVersion: 7400")
    w(f"\tCreationTimeStamp:  {{")
    w("\t\tVersion: 1000")
    for k, v in zip(["Year","Month","Day","Hour","Minute","Second","Millisecond"],
                    [time.strftime("%Y"), str(int(time.strftime("%m"))),
                     str(int(time.strftime("%d"))), time.strftime("%H"),
                     time.strftime("%M"), time.strftime("%S"), "0"]):
        w(f"\t\t{k}: {v}")
    w("\t}")
    w('\tCreator: "GLB2FBX Python Converter"')
    w("}")
    w("")

    # GlobalSettings
    w("GlobalSettings:  {")
    w("\tVersion: 1000")
    w("\tProperties70:  {")
    for line in [
        'P: "UpAxis", "int", "Integer", "",1',
        'P: "UpAxisSign", "int", "Integer", "",1',
        'P: "FrontAxis", "int", "Integer", "",2',
        'P: "FrontAxisSign", "int", "Integer", "",1',
        'P: "CoordAxis", "int", "Integer", "",0',
        'P: "CoordAxisSign", "int", "Integer", "",1',
        'P: "UnitScaleFactor", "double", "Number", "",1',
    ]:
        w(f"\t\t{line}")
    w("\t}")
    w("}")
    w("")

    # Documents
    doc_id = _uid()
    w("Documents:  {")
    w("\tCount: 1")
    w(f'\tDocument: {doc_id}, "", "Scene" {{')
    w("\t\tProperties70:  {")
    w('\t\t\tP: "SourceObject", "object", "", ""')
    w('\t\t\tP: "ActiveAnimStackName", "KString", "", "", ""')
    w("\t\t}")
    w(f"\t\tRootNode: {root_id}")
    w("\t}")
    w("}")
    w("")

    # References
    w("References:  {")
    w("}")
    w("")

    # Definitions
    w("Definitions:  {")
    w("\tVersion: 100")
    w(f"\tCount: {2 * len(meshes) + 1}")
    w('\tObjectType: "GlobalSettings" {')
    w("\t\tCount: 1")
    w("\t}")
    w('\tObjectType: "Geometry" {')
    w(f"\t\tCount: {len(meshes)}")
    w('\t\tPropertyTemplate: "FbxMesh" {')
    w("\t\t\tProperties70:  {")
    w('\t\t\t\tP: "Color", "ColorRGB", "Color", "",0.8,0.8,0.8')
    w("\t\t\t}")
    w("\t\t}")
    w("\t}")
    w('\tObjectType: "Model" {')
    w(f"\t\tCount: {len(meshes)}")
    w('\t\tPropertyTemplate: "FbxNode" {')
    w("\t\t\tProperties70:  {")
    for p in [
        'P: "RotationActive", "bool", "", "",1',
        'P: "InheritType", "enum", "", "",1',
        'P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0',
        'P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0',
        'P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1',
    ]:
        w(f"\t\t\t\t{p}")
    w("\t\t\t}")
    w("\t\t}")
    w("\t}")
    w("}")
    w("")

    # Objects
    w("Objects:  {")
    for name, mesh in meshes:
        gid = geom_ids[name]
        mid = model_ids[name]

        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces,    dtype=np.int64)

        v_flat  = verts.flatten()
        v_str   = ",".join(f"{v:.6f}" for v in v_flat)

        # FBX polygon winding: last index per polygon = ~index (bitwise NOT)
        pvi = []
        for tri in faces:
            pvi.extend([int(tri[0]), int(tri[1]), int(~tri[2])])
        pvi_str = ",".join(str(i) for i in pvi)

        w(f'\tGeometry: {gid}, "Geometry::{name}", "Mesh" {{')
        w("\t\tVersion: 124")
        w(f"\t\tVertices: *{len(v_flat)} {{")
        w(f"\t\t\ta: {v_str}")
        w("\t\t}")
        w(f"\t\tPolygonVertexIndex: *{len(pvi)} {{")
        w(f"\t\t\ta: {pvi_str}")
        w("\t\t}")
        w("\t\tGeometryVersion: 124")

        # Normals (per polygon vertex)
        try:
            normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
            n_flat  = normals[faces.flatten()].flatten()
            n_str   = ",".join(f"{v:.6f}" for v in n_flat)
            w("\t\tLayerElementNormal: 0 {")
            w("\t\t\tVersion: 102")
            w('\t\t\tName: ""')
            w('\t\t\tMappingInformationType: "ByPolygonVertex"')
            w('\t\t\tReferenceInformationType: "Direct"')
            w(f"\t\t\tNormals: *{len(n_flat)} {{")
            w(f"\t\t\t\ta: {n_str}")
            w("\t\t\t}")
            w("\t\t}")
        except Exception:
            pass

        # UVs (per polygon vertex)
        try:
            vis = mesh.visual
            if hasattr(vis, "uv") and vis.uv is not None:
                uv     = np.asarray(vis.uv, dtype=np.float64)
                uv_flat = uv[faces.flatten()].flatten()
                uv_str  = ",".join(f"{v:.6f}" for v in uv_flat)
                w("\t\tLayerElementUV: 0 {")
                w("\t\t\tVersion: 101")
                w('\t\t\tName: "UVMap"')
                w('\t\t\tMappingInformationType: "ByPolygonVertex"')
                w('\t\t\tReferenceInformationType: "Direct"')
                w(f"\t\t\tUV: *{len(uv_flat)} {{")
                w(f"\t\t\t\ta: {uv_str}")
                w("\t\t\t}")
                w("\t\t}")
                w("\t\tLayer: 0 {")
                w("\t\t\tVersion: 100")
                w("\t\t\tLayerElement:  {")
                w('\t\t\t\tType: "LayerElementUV"')
                w("\t\t\t\tTypedIndex: 0")
                w("\t\t\t}")
                w("\t\t}")
        except Exception:
            pass

        w("\t}")
        w("")

        # Model node
        w(f'\tModel: {mid}, "Model::{name}", "Mesh" {{')
        w("\t\tVersion: 232")
        w("\t\tProperties70:  {")
        for p in [
            'P: "RotationActive", "bool", "", "",1',
            'P: "InheritType", "enum", "", "",1',
            'P: "DefaultAttributeIndex", "int", "Integer", "",0',
            'P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0',
            'P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0',
            'P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1',
        ]:
            w(f"\t\t\t{p}")
        w("\t\t}")
        w("\t\tShading: T")
        w('\t\tCulling: "CullingOff"')
        w("\t}")
        w("")

    w("}")
    w("")

    # Connections
    w("Connections:  {")
    for name, _ in meshes:
        gid = geom_ids[name]
        mid = model_ids[name]
        w(f"\tC: \"OO\",{gid},{mid}")
        w(f"\tC: \"OO\",{mid},{root_id}")
    w("}")
    w("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ── public conversion API ─────────────────────────────────────────────────────

def glb_to_fbx(src: str, dst: str):
    """Load a GLB file with trimesh and write it as FBX ASCII."""
    scene = trimesh.load(src, force="scene")
    _write_fbx_ascii(scene, dst)

# ── CLI ───────────────────────────────────────────────────────────────────────

def _resolve_dst(src: str, dst_arg: str | None) -> str:
    src_path = Path(src)
    if dst_arg is None:
        return str(src_path.with_suffix('.fbx'))
    dst_path = Path(dst_arg)
    if dst_path.is_dir() or dst_arg.endswith(('/', '\\')):
        dst_path.mkdir(parents=True, exist_ok=True)
        return str(dst_path / src_path.with_suffix('.fbx').name)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    return str(dst_path)


def main():
    parser = argparse.ArgumentParser(
        prog='glb_to_fbx',
        description='Convert GLB files to FBX (offline, no Blender)',
    )
    parser.add_argument('inputs', nargs='+', metavar='FILE.glb',
                        help='One or more .glb files to convert')
    parser.add_argument('-o', '--output', metavar='PATH',
                        help='Output .fbx file or destination folder '
                             '(default: same folder as input)')
    args = parser.parse_args()

    errors = 0
    for src in args.inputs:
        src = os.path.abspath(src)
        if not os.path.isfile(src):
            print(f'[ERROR] Not found: {src}', file=sys.stderr)
            errors += 1
            continue
        if not src.lower().endswith('.glb'):
            print(f'[ERROR] Not a .glb file: {src}', file=sys.stderr)
            errors += 1
            continue

        dst = _resolve_dst(src, args.output)
        print(f'Converting: {src}')
        print(f'        → : {dst}')
        try:
            glb_to_fbx(src, dst)
            size_kb = os.path.getsize(dst) / 1024
            print(f'   [OK]  {size_kb:.1f} KB written')
        except Exception as e:
            print(f'[ERROR] {e}', file=sys.stderr)
            errors += 1

    if errors:
        sys.exit(errors)


if __name__ == "__main__":
    main()
