#!/usr/bin/env python3
"""
GLB → FBX Converter  (offline, no Blender)
Uses trimesh to read GLB and a built-in FBX ASCII writer.

Install:
  python3 -m pip install flask trimesh numpy

Run:
  python3 glb_to_fbx.py
  Open http://localhost:5000
"""

import os, random, tempfile, time
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template_string
import trimesh
import numpy as np

app = Flask(__name__)
OUTDIR = tempfile.mkdtemp()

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

# ── HTML (single self-contained page) ─────────────────────────────────────────

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLB → FBX</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: 'Inter', sans-serif;
  background: #0d0d14;
  color: #e2e2ee;
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
}

.box {
  background: #13131f;
  border: 1px solid #2a2a3d;
  border-radius: 16px;
  padding: 36px 32px;
  width: 100%;
  max-width: 480px;
  box-shadow: 0 24px 64px rgba(0,0,0,.5);
}

h1 {
  font-size: 22px;
  font-weight: 700;
  margin-bottom: 4px;
  letter-spacing: -.3px;
}

h1 span { color: #7c6aff; }

.sub {
  font-size: 13px;
  color: #6b6b88;
  margin-bottom: 28px;
}

/* drop zone */
.drop {
  border: 2px dashed #2a2a3d;
  border-radius: 12px;
  padding: 40px 20px;
  text-align: center;
  cursor: pointer;
  transition: border-color .2s, background .2s;
  margin-bottom: 20px;
}
.drop:hover, .drop.over {
  border-color: #7c6aff;
  background: rgba(124,106,255,.05);
}
.drop-icon { font-size: 36px; margin-bottom: 10px; }
.drop h3 { font-size: 15px; font-weight: 600; margin-bottom: 4px; }
.drop p { font-size: 12px; color: #6b6b88; }
#inp { display: none; }

/* selected file pill */
.file-pill {
  display: none;
  align-items: center;
  gap: 10px;
  background: rgba(124,106,255,.1);
  border: 1px solid rgba(124,106,255,.3);
  border-radius: 8px;
  padding: 10px 14px;
  font-size: 12px;
  margin-bottom: 20px;
}
.file-pill .name {
  flex: 1;
  color: #a89fff;
  font-weight: 600;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.file-pill .size { color: #6b6b88; }
.remove-btn {
  background: none;
  border: none;
  color: #6b6b88;
  cursor: pointer;
  font-size: 16px;
  line-height: 1;
  padding: 0 2px;
}
.remove-btn:hover { color: #ff6b6b; }

/* convert button */
.btn {
  width: 100%;
  padding: 14px;
  background: #7c6aff;
  color: #fff;
  border: none;
  border-radius: 10px;
  font-family: 'Inter', sans-serif;
  font-size: 15px;
  font-weight: 600;
  cursor: pointer;
  transition: background .15s, transform .1s, opacity .15s;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
}
.btn:hover:not(:disabled) { background: #9180ff; transform: translateY(-1px); }
.btn:disabled { opacity: .45; cursor: not-allowed; transform: none; }

/* status */
.status {
  display: none;
  border-radius: 8px;
  padding: 12px 14px;
  font-size: 13px;
  margin-top: 14px;
  line-height: 1.5;
}
.status.loading { display:block; background:rgba(124,106,255,.1); border:1px solid rgba(124,106,255,.25); color:#a89fff; }
.status.ok      { display:block; background:rgba(0,210,120,.08); border:1px solid rgba(0,210,120,.25); color:#00d278; }
.status.err     { display:block; background:rgba(255,80,80,.08); border:1px solid rgba(255,80,80,.25); color:#ff6b6b; }

.spin {
  display: inline-block;
  width: 14px; height: 14px;
  border: 2px solid rgba(124,106,255,.3);
  border-top-color: #a89fff;
  border-radius: 50%;
  animation: spin .6s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* download */
.dl-area { display: none; margin-top: 16px; }
.dl-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  padding: 14px 16px;
  background: rgba(0,210,120,.08);
  border: 1px solid rgba(0,210,120,.25);
  border-radius: 10px;
  color: #00d278;
  font-family: 'Inter', sans-serif;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
  transition: background .15s;
}
.dl-btn:hover { background: rgba(0,210,120,.14); }
.dl-meta { font-size: 11px; color: #6b6b88; font-weight: 400; margin-top: 6px; }

.divider { border: none; border-top: 1px solid #1e1e2e; margin: 20px 0; }

.tip { font-size: 11px; color: #6b6b88; line-height: 1.6; }
.tip strong { color: #9b9bbb; }
</style>
</head>
<body>
<div class="box">
  <h1>GLB <span>→</span> FBX</h1>
  <p class="sub">Convert 3D models for Unity — no Blender required</p>

  <!-- drop zone -->
  <div class="drop" id="drop" onclick="document.getElementById('inp').click()">
    <div class="drop-icon">📦</div>
    <h3>Drop your .glb file here</h3>
    <p>or click to browse</p>
    <input type="file" id="inp" accept=".glb">
  </div>

  <!-- selected file -->
  <div class="file-pill" id="pill">
    <span>📁</span>
    <span class="name" id="fname"></span>
    <span class="size" id="fsize"></span>
    <button class="remove-btn" onclick="clearFile()" title="Remove">✕</button>
  </div>

  <!-- button -->
  <button class="btn" id="btn" onclick="convert()" disabled>
    Convert to FBX
  </button>

  <!-- status -->
  <div class="status" id="status"></div>

  <!-- download -->
  <div class="dl-area" id="dlArea">
    <a class="dl-btn" id="dlLink" href="#" download>
      <span>⬇ Download .fbx</span>
      <span id="dlSize"></span>
    </a>
    <div class="dl-meta" id="dlMeta"></div>
  </div>

  <hr class="divider">
  <p class="tip">
    <strong>Unity tip:</strong> Import the .fbx into your Assets folder.
    For animations, ensure <em>Rig → Animation Type</em> is set to Humanoid or Generic.
  </p>
</div>

<script>
let file = null, token = null;

// drag & drop
const drop = document.getElementById('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => {
  e.preventDefault(); drop.classList.remove('over');
  const f = e.dataTransfer.files[0];
  if (f?.name.toLowerCase().endsWith('.glb')) pick(f);
  else setStatus('Please drop a .glb file.', 'err');
});
document.getElementById('inp').addEventListener('change', e => {
  if (e.target.files[0]) pick(e.target.files[0]);
});

function pick(f) {
  file = f;
  document.getElementById('fname').textContent = f.name;
  document.getElementById('fsize').textContent = fmt(f.size);
  document.getElementById('pill').style.display = 'flex';
  document.getElementById('dlArea').style.display = 'none';
  document.getElementById('status').className = 'status';
  document.getElementById('btn').disabled = false;
}

function clearFile() {
  file = null;
  document.getElementById('pill').style.display = 'none';
  document.getElementById('inp').value = '';
  document.getElementById('btn').disabled = true;
  document.getElementById('dlArea').style.display = 'none';
  document.getElementById('status').className = 'status';
}

function fmt(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
  return (b / 1048576).toFixed(2) + ' MB';
}

function setStatus(msg, cls) {
  const s = document.getElementById('status');
  s.className = 'status ' + cls;
  s.innerHTML = cls === 'loading'
    ? `<span class="spin"></span> ${msg}`
    : msg;
}

async function convert() {
  if (!file) return;
  const btn = document.getElementById('btn');
  btn.disabled = true;
  setStatus('Converting…', 'loading');
  document.getElementById('dlArea').style.display = 'none';

  const form = new FormData();
  form.append('file', file);

  try {
    const res = await fetch('/convert', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || data.error) {
      setStatus('❌ ' + (data.error || 'Conversion failed.'), 'err');
    } else {
      setStatus('✅ Conversion successful!', 'ok');
      token = data.token;
      const dlLink = document.getElementById('dlLink');
      dlLink.href = `/download/${data.token}/${data.filename}`;
      dlLink.download = data.filename;
      document.getElementById('dlSize').textContent = fmt(data.size);
      document.getElementById('dlMeta').textContent = data.filename;
      document.getElementById('dlArea').style.display = 'block';
    }
  } catch (e) {
    setStatus('❌ ' + e.message, 'err');
  }
  btn.disabled = false;
}
</script>
</body>
</html>"""

# ── routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template_string(PAGE)


@app.route('/convert', methods=['POST'])
def convert():
    if 'file' not in request.files:
        return jsonify({'error': 'No file received.'}), 400

    f = request.files['file']
    if not f.filename.lower().endswith('.glb'):
        return jsonify({'error': 'Please upload a .glb file.'}), 400

    # save upload to a temp session folder
    session = tempfile.mkdtemp(dir=OUTDIR)
    glb_path = os.path.join(session, 'input.glb')
    f.save(glb_path)

    stem = Path(f.filename).stem
    fbx_filename = stem + '.fbx'
    fbx_path = os.path.join(session, fbx_filename)

    try:
        glb_to_fbx(glb_path, fbx_path)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.remove(glb_path)   # free space — we only need the fbx

    return jsonify({
        'filename': fbx_filename,
        'size': os.path.getsize(fbx_path),
        'token': os.path.basename(session),
    })


@app.route('/download/<token>/<filename>')
def download(token, filename):
    # basic path-traversal guard
    if '..' in token or '/' in token or '..' in filename:
        return 'Invalid request', 400
    path = os.path.join(OUTDIR, token, filename)
    if not os.path.exists(path):
        return 'File not found', 404
    return send_file(path, as_attachment=True, download_name=filename)


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("GLB → FBX Converter running at http://localhost:5000")
    print("Requirements: python3 -m pip install flask trimesh numpy")
    app.run(host='0.0.0.0', port=5000, debug=False)
