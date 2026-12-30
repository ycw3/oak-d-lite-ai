#!/usr/bin/env python3
"""Convert a textured OBJ from `rtabmap-export --mesh --texture` into a GLB (binary glTF).

Levels the model, turns RTAB-Map's z-up axes into glTF's y-up, and embeds the textures without
re-encoding them.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

# glTF constants
FLOAT, UINT32 = 5126, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def read_obj(path):
    """Returns positions, uvs, {material: (triangles, 3, 2) position and uv indices} and textures."""
    positions, uvs, triangles, textures = [], [], {}, {}
    material = None
    with open(path) as obj:
        for line in obj:
            kind, _, rest = line.strip().partition(" ")
            if kind == "v":
                positions.append(rest.split()[:3])
            elif kind == "vt":
                uvs.append(rest.split()[:2])
            elif kind == "f":  # corners are position/uv/normal, counted from 1
                corners = [corner.split("/")[:2] for corner in rest.split()]
                triangles.setdefault(material, []).append(corners)
            elif kind == "usemtl":
                material = rest
            elif kind == "mtllib":
                textures.update(read_mtl(path.parent / rest))
    if not uvs or not triangles:
        raise SystemExit(f"{path} has no textured triangles. Export it with --mesh --texture.")
    triangles = {name: np.array(t, dtype=int) - 1 for name, t in triangles.items()}
    return np.array(positions, dtype=float), np.array(uvs, dtype=float), triangles, textures


def read_mtl(path):
    textures, material = {}, None
    for line in path.read_text().splitlines():
        kind, _, rest = line.strip().partition(" ")
        if kind == "newmtl":
            material = rest
        elif kind == "map_Kd":
            textures[material] = path.parent / rest
    return textures


def find_up(triangles, max_tilt=60, thickness=0.03):
    """Which way is up, from the largest flat surface (floor or tabletop) in (n, 3, 3) z-up triangles.

    Without an IMU, RTAB-Map takes the camera's first orientation as level, so a scan that started
    with the camera pointing down comes out tilted by that angle. Returns None if nothing is flat.
    """
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    centers = triangles.mean(axis=1)
    # The scan was made from around the origin, so that is the side surfaces should face.
    if np.einsum("ij,ij", normals, centers) > 0:
        normals = -normals
    areas = np.linalg.norm(normals, axis=1)
    pick = np.random.default_rng(0).choice(len(areas), 20000, p=areas / areas.sum())
    normals, centers = normals[pick] / areas[pick, None], centers[pick]

    def flattest(up):
        """The points in the fullest horizontal slab, if `up` is up."""
        # Scans are bumpy, so normals only have to agree roughly. This is what rejects walls: one
        # the camera looks down at faces slightly downwards here.
        facing = np.flatnonzero(normals @ up > np.cos(np.radians(45)))
        heights = centers[facing] @ up
        order = np.argsort(heights)
        ends = np.searchsorted(heights[order], heights[order] + thickness)
        counts = ends - np.arange(len(order))
        best = counts.argmax() if len(order) else 0
        return facing[order[best:best + counts[best]]] if len(order) else facing

    # Directions spread evenly over the part of the sphere within max_tilt of z, about 3 deg apart.
    i = np.arange(1200)
    z = 1 - (i + 0.5) / len(i) * (1 - np.cos(np.radians(max_tilt)))
    angle = i * np.pi * (3 - np.sqrt(5))
    directions = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(len(i))])
    directions = directions * np.sqrt(1 - z**2)[:, None] + z[:, None] * [0, 0, 1]
    up = max(directions, key=lambda d: len(flattest(d)))
    for _ in range(10):  # fit a plane to the slab, then find the slab again
        points = centers[flattest(up)]
        fit = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][2]
        up = fit if fit @ up > 0 else -fit
    level_enough = up[2] > np.cos(np.radians(max_tilt))  # the fit can slide off onto a wall
    return up if level_enough and len(flattest(up)) > 0.08 * len(pick) else None


def rotation_between(a, b):
    """The smallest rotation that turns unit vector a into b."""
    v = np.cross(a, b)
    cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + cross + cross @ cross / (1 + a @ b)


class Glb:
    def __init__(self):
        self.binary = bytearray()
        self.json = {
            "asset": {"version": "2.0", "generator": "make_glb.py"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": []}],
            "materials": [], "textures": [], "images": [],
            "accessors": [], "bufferViews": [],
        }

    def _append(self, key, item):
        self.json[key].append(item)
        return len(self.json[key]) - 1

    def _add_bytes(self, data, **extra):
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data), **extra}
        self.binary += data
        self.binary += bytes(-len(self.binary) % 4)  # everything must start on a multiple of 4
        return self._append("bufferViews", view)

    def _add_array(self, array, component, shape, target, **extra):
        view = self._add_bytes(array.tobytes(), target=target)
        return self._append("accessors", {"bufferView": view, "componentType": component,
                                          "count": len(array), "type": shape, **extra})

    def add_material(self, texture):
        image = self._append("images", {"bufferView": self._add_bytes(texture.read_bytes()),
                                        "mimeType": MIME_TYPES[texture.suffix.lower()]})
        return self._append("materials", {"pbrMetallicRoughness": {
            "baseColorTexture": {"index": self._append("textures", {"source": image})},
            "metallicFactor": 0, "roughnessFactor": 1}})

    def add_triangles(self, corners, material):
        """corners: (n, 5) of x y z u v, three rows per triangle."""
        # RTAB-Map writes separate uvs for every triangle. Share the corners that are really equal.
        vertices, indices = np.unique(corners.astype("<f4"), axis=0, return_inverse=True)
        xyz, uv = vertices[:, :3], vertices[:, 3:]
        self.json["meshes"][0]["primitives"].append({
            "attributes": {
                "POSITION": self._add_array(xyz, FLOAT, "VEC3", ARRAY_BUFFER,
                                            min=xyz.min(axis=0).tolist(),
                                            max=xyz.max(axis=0).tolist()),
                "TEXCOORD_0": self._add_array(uv, FLOAT, "VEC2", ARRAY_BUFFER),
            },
            "indices": self._add_array(indices.reshape(-1).astype("<u4"), UINT32, "SCALAR",
                                       ELEMENT_ARRAY_BUFFER),
            "material": material,
        })
        return len(vertices)

    def write(self, path):
        self.json["buffers"] = [{"byteLength": len(self.binary)}]
        text = json.dumps(self.json, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(self.binary)))
            f.write(struct.pack("<I4s", len(text), b"JSON") + text)
            f.write(struct.pack("<I4s", len(self.binary), b"BIN\0") + self.binary)


def main():
    parser = argparse.ArgumentParser(description="Convert a textured RTAB-Map OBJ into a GLB.")
    parser.add_argument("obj", type=Path)
    parser.add_argument("output", nargs="?", type=Path, help="default: the OBJ's name with .glb")
    parser.add_argument("--no-level", action="store_true",
                        help="don't rotate the model to make its floor and tabletops horizontal")
    args = parser.parse_args()
    output = args.output or args.obj.with_suffix(".glb")

    positions, uvs, triangles, textures = read_obj(args.obj)
    if not args.no_level:
        up = find_up(positions[np.concatenate(list(triangles.values()))[:, :, 0]])
        if up is None:
            print("No clear floor or tabletop found, so the model was not levelled.")
        else:
            positions = positions @ rotation_between(up, np.array([0, 0, 1])).T
            print(f"Levelled the model: it was tilted by {np.degrees(np.arccos(min(up[2], 1))):.1f} deg.")
    positions = positions[:, [0, 2, 1]] * [1, 1, -1]  # z up -> y up
    uvs = uvs * [1, -1] + [0, 1]  # OBJ counts v from the bottom of the image, glTF from the top

    glb = Glb()
    n_triangles = n_vertices = 0
    for name, index in triangles.items():
        if name not in textures:
            raise SystemExit(f"{args.obj}: material {name} has no texture")
        index = index.reshape(-1, 2)
        corners = np.hstack([positions[index[:, 0]], uvs[index[:, 1]]])
        n_vertices += glb.add_triangles(corners, glb.add_material(textures[name]))
        n_triangles += len(index) // 3
    glb.write(output)
    print(f"Wrote {output} ({n_triangles} triangles, {n_vertices} vertices, "
          f"{output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
