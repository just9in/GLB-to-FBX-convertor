# GLB → FBX Converter

Convert `.glb` 3D model files to `.fbx` — fully **offline**, no Blender required.

Built with [trimesh](https://trimsh.org/) and a custom FBX 7.4 ASCII writer. Works on Python 3.12+.

---

## Install

```bash
python3 -m pip install trimesh numpy
```

---

## Usage

```bash
# Output .fbx next to the input file
python3 glb_to_fbx.py model.glb

# Explicit output path
python3 glb_to_fbx.py model.glb output.fbx

# Write into a folder (auto-named)
python3 glb_to_fbx.py model.glb -o C:/Assets/

# Batch convert all GLBs in current folder
python3 glb_to_fbx.py *.glb -o C:/Assets/
```

```
usage: glb_to_fbx [-h] [-o PATH] FILE.glb [FILE.glb ...]

positional arguments:
  FILE.glb              One or more .glb files to convert

options:
  -h, --help            show this help message and exit
  -o PATH, --output PATH
                        Output .fbx file or destination folder (default: same folder as input)
```

---

## API usage

You can also call it directly from another Python script:

```python
from glb_to_fbx import glb_to_fbx

glb_to_fbx("model.glb", "C:/Unity/Assets/model.fbx")
```

---

## What gets exported

| Data | Supported |
|---|---|
| Vertices & faces | ✅ |
| Normals | ✅ |
| UV maps | ✅ |
| Multiple meshes | ✅ |
| Animations / bones | ❌ |

---

## Requirements

- Python 3.12+
- `trimesh`
- `numpy`

No Blender, no native DLLs, no internet needed.
