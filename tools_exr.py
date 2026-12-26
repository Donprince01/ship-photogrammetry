"""Small reader and writer for the single-channel depth pictures RealityScan uses (<photo>.jpg.depth.exr); scan lines, no / ZIPS / ZIP compression."""
import struct, zlib
import numpy as np

SIZE = {0: 4, 1: 2, 2: 4}; TYPE = {0: "<u4", 1: "<f2", 2: "<f4"}


def read(path):
    """header (dict) and channels (dict name -> array)"""
    b = open(path, "rb").read(); assert b[:4] == b"\x76\x2f\x31\x01", "no EXR"; p, H = 8, {}
    while b[p]:
        q = b.index(0, p); n = b[p:q].decode(); r = b.index(0, q + 1); t = b[q + 1:r].decode(); s, = struct.unpack_from("<i", b, r + 1); v = b[r + 5:r + 5 + s]; p = r + 5 + s; H[n] = (t, v)
    p += 1; x0, y0, x1, y1 = struct.unpack("<4i", H["dataWindow"][1]); W, h = x1 - x0 + 1, y1 - y0 + 1; comp = H["compression"][1][0]; ch, c = [], H["channels"][1]; q = 0
    while c[q]: r = c.index(0, q); ch.append((c[q:r].decode(), struct.unpack_from("<i", c, r + 1)[0])); q = r + 17
    lines = {0: 1, 2: 1, 3: 16}[comp]; n = -(-h // lines); off = struct.unpack_from(f"<{n}Q", b, p); out = {k: np.zeros((h, W), TYPE[t]) for k, t in ch}; row = sum(SIZE[t] for _, t in ch) * W
    for o in off:
        y, s = struct.unpack_from("<2i", b, o); d = b[o + 8:o + 8 + s]; m = min(lines, h - (y - y0))
        if comp and s < row * m:
            a = np.frombuffer(zlib.decompress(d), np.uint8).astype(np.int64); a = (np.cumsum(a - 128) + 128) % 256 if False else ((np.cumsum(np.r_[a[0], a[1:] - 128])) & 255); a = a.astype(np.uint8); k = (len(a) + 1) // 2; z = np.empty(len(a), np.uint8); z[0::2], z[1::2] = a[:k], a[k:]; d = z.tobytes()
        q = 0
        for j in range(m):
            for k, t in ch: out[k][y - y0 + j] = np.frombuffer(d, TYPE[t], W, q); q += SIZE[t] * W
    return {k: v for k, v in H.items()}, out


def write(path, D, name="Y", half=False):
    """one float channel, ZIP compressed by 16 lines"""
    D = np.asarray(D, np.float16 if half else np.float32); h, W = D.shape; a = lambda n, t, v: n.encode() + b"\0" + t.encode() + b"\0" + struct.pack("<i", len(v)) + v; box = struct.pack("<4i", 0, 0, W - 1, h - 1)
    H = b"\x76\x2f\x31\x01\x02\0\0\0" + a("channels", "chlist", name.encode() + b"\0" + struct.pack("<iB3xii", 1 if half else 2, 0, 1, 1) + b"\0") + a("compression", "compression", b"\x03") + a("dataWindow", "box2i", box) + a("displayWindow", "box2i", box) + a("lineOrder", "lineOrder", b"\0") + a("pixelAspectRatio", "float", struct.pack("<f", 1)) + a("screenWindowCenter", "v2f", struct.pack("<2f", 0, 0)) + a("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0"
    B, n = [], -(-h // 16); p = len(H) + 8 * n; off = []
    for y in range(0, h, 16):
        d = np.frombuffer(D[y:y + 16].tobytes(), np.uint8); z = np.r_[d[0::2], d[1::2]].astype(np.int16); z = np.r_[z[0], (z[1:] - z[:-1] + 128 + 256) & 255].astype(np.uint8); c = zlib.compress(z.tobytes(), 6); c = c if len(c) < len(d) else d.tobytes(); off.append(p); s = struct.pack("<2i", y, len(c)) + c; B.append(s); p += len(s)
    open(path, "wb").write(H + struct.pack(f"<{n}Q", *off) + b"".join(B))
