"""Remove fake surfaces from a textured OpenMVS OBJ.

OpenMVS fills regions that no camera saw with large "membrane" triangles, and
texturing paints faces no view covers in the empty colour (orange, 0xFF7F27).
This drops:
  * faces with an edge longer than --max-edge metres (membranes across free space);
  * faces whose texture at the face centre is the empty colour;
  * connected pieces smaller than --min-component faces (floating debris).

usage:
  python tools_clean_mesh.py <in.obj> <out.obj> [--max-edge 1.5] [--min-component 500] [--stats]
The MTL/texture referenced by the input stay valid; keep the output next to them.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

EMPTY = np.array([255, 127, 39])   # OpenMVS default --empty-color 16744231 (0xFF7F27)


def parse(path):
    v, vt, faces, header, mtl_files, current_mtl = [], [], [], [], [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("vt "):
            vt.append(line.split()[1:3])
        elif line.startswith("f "):
            toks = [t.split("/") for t in line.split()[1:]]
            vi = [int(t[0]) - 1 for t in toks]
            ti = [int(t[1]) - 1 if len(t) > 1 and t[1] else -1 for t in toks]
            faces.append((vi, ti, current_mtl))
        elif line.startswith("usemtl"):
            current_mtl = line.split(maxsplit=1)[1].strip()
        elif line.startswith("mtllib"):
            mtl_files.append(line.split(maxsplit=1)[1].strip())
            header.append(line)
    return np.asarray(v, float), np.asarray(vt, float) if vt else None, faces, header, mtl_files


def texture_for_material(obj_path, mtl_files):
    maps, cur = {}, None
    for m in mtl_files:
        p = obj_path.parent / m
        if not p.is_file():
            continue
        for line in open(p, encoding="utf-8"):
            if line.startswith("newmtl"):
                cur = line.split(maxsplit=1)[1].strip()
            elif line.startswith("map_Kd") and cur:
                maps[cur] = np.asarray(Image.open(obj_path.parent / line.split(maxsplit=1)[1].strip()).convert("RGB"))
    return maps


def pad_texture(img, tolerance=60, iterations=24):
    """Replace empty-colour padding with the colour of the nearest patch (avoids orange
    bleeding when the texture is mip-mapped or filtered)."""
    import cv2

    rgb = img.copy()
    hole = (np.abs(rgb.astype(int) - EMPTY).sum(axis=2) < tolerance).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iterations):
        if not hole.any():
            break
        filled = cv2.dilate(rgb * (1 - hole)[..., None], kernel)
        weight = cv2.dilate((1 - hole).astype(np.uint8), kernel)
        grow = (hole == 1) & (weight == 1)
        rgb[grow] = filled[grow]
        hole[grow] = 0
    rgb[hole == 1] = (128, 128, 128)      # far from any patch: neutral grey
    return rgb


def write_padded_material(src_obj, dst_obj, mtl_files):
    """Write <dst>.mtl + <dst>_tex.jpg with padded textures; return the new mtllib name."""
    out_mtl = dst_obj.with_suffix(".mtl")
    lines = []
    for m in mtl_files:
        for line in open(src_obj.parent / m, encoding="utf-8"):
            if line.startswith("map_Kd"):
                tex = src_obj.parent / line.split(maxsplit=1)[1].strip()
                padded = pad_texture(np.asarray(Image.open(tex).convert("RGB")))
                name = f"{dst_obj.stem}_{tex.stem}.jpg"
                Image.fromarray(padded).save(dst_obj.parent / name, quality=95)
                line = f"map_Kd {name}\n"
            lines.append(line)
    out_mtl.write_text("".join(lines), encoding="utf-8")
    return out_mtl.name


def components(n_vertices, tris):
    parent = np.arange(n_vertices)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for a, b, c in tris:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    return np.array([find(t[0]) for t in tris])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--max-edge", type=float, default=1.5)
    ap.add_argument("--min-component", type=int, default=500)
    ap.add_argument("--empty-tolerance", type=int, default=40, help="colour distance counted as empty")
    ap.add_argument("--stats", action="store_true", help="print edge-length statistics and exit")
    ap.add_argument("--inside-main", type=float, default=0.0, metavar="MARGIN",
                    help="also drop pieces whose centre is outside the largest piece's box (+MARGIN m)")
    o = ap.parse_args()

    v, vt, faces, header, mtl_files = parse(o.src)
    tri = np.array([f[0][:3] for f in faces])
    e = np.stack([np.linalg.norm(v[tri[:, i]] - v[tri[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=1)
    longest = e.max(axis=1)
    if o.stats:
        for q in (50, 90, 99, 99.9):
            print(f"longest edge p{q}: {np.percentile(longest, q):.2f} m")
        for t in (0.5, 1, 1.5, 2, 3, 5):
            print(f"faces with an edge > {t} m: {(longest > t).mean() * 100:.1f}%")
    keep = longest <= o.max_edge

    empty = np.zeros(len(faces), bool)
    maps = texture_for_material(o.src, mtl_files)
    if vt is not None and maps:
        for k, (vi, ti, mtl) in enumerate(faces):
            img = maps.get(mtl)
            if img is None or min(ti) < 0:
                continue
            uv = vt[ti[:3]]
            samples = np.vstack([uv, uv.mean(axis=0), (uv + uv.mean(axis=0)) / 2])   # corners, centre, midpoints
            x = (np.clip(samples[:, 0], 0, 1) * (img.shape[1] - 1)).astype(int)
            y = ((1 - np.clip(samples[:, 1], 0, 1)) * (img.shape[0] - 1)).astype(int)
            empty[k] = (np.abs(img[y, x].astype(int) - EMPTY).sum(axis=1) < o.empty_tolerance).any()
    if o.stats:
        print(f"untextured (empty colour) faces: {empty.mean() * 100:.1f}%")
        return
    keep &= ~empty

    comp = components(len(v), tri[keep])
    ids, counts = np.unique(comp, return_counts=True)
    big = set(ids[counts >= o.min_component])
    if o.inside_main:
        # Keep the largest piece plus pieces whose centre lies inside its bounding box
        # (+ margin): drops large floating fragments, keeps separate masts/cranes on the ship.
        tri_kept = tri[keep]
        main = ids[np.argmax(counts)]
        mv = v[np.unique(tri_kept[comp == main])]
        lo, hi = mv.min(axis=0) - o.inside_main, mv.max(axis=0) + o.inside_main
        for c in list(big):
            centre = v[np.unique(tri_kept[comp == c])].mean(axis=0)
            if c != main and not np.all((centre >= lo) & (centre <= hi)):
                big.discard(c)
    kept_idx = np.nonzero(keep)[0]
    final = np.zeros(len(faces), bool)
    final[kept_idx[[c in big for c in comp]]] = True

    new_mtl = write_padded_material(o.src, o.dst, mtl_files) if mtl_files else None
    with open(o.src, encoding="utf-8") as fi, open(o.dst, "w", encoding="utf-8") as fo:
        k = 0
        for line in fi:
            if line.startswith("mtllib") and new_mtl:
                fo.write(f"mtllib {new_mtl}\n")
            elif line.startswith("f "):
                if final[k]:
                    fo.write(line)
                k += 1
            else:
                fo.write(line)
    print(f"{len(faces)} faces -> {final.sum()} kept "
          f"(long edges {(~(longest <= o.max_edge)).sum()}, untextured {empty.sum()}, "
          f"small pieces {keep.sum() - final.sum()})")
    print(f"Wrote {o.dst}")


if __name__ == "__main__":
    main()
