"""Render the BigRoom example from the publisher's point clouds and point labels.

Usage:
    python3 make_hsr_bigroom.py ObChange.zip [--check-clocks]

The optional clock check reads three small prefixes of the original BigRoom.zip
over HTTP. It verifies the first ROS message time of each run. A complete
55-GiB BigRoom download is unnecessary. NumPy and Matplotlib are required.

Source: Edith Langer (2022), ObChange Dataset, TU Wien Research Data,
https://doi.org/10.48436/y3ggy-hxp10. License: CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/. The figure derives its own
orthographic projection, highlighted centers, old-grid bounds and labels.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PANEL_DIR = Path(__file__).resolve().parent
SOURCE_MD5 = "76b5f6e899fe30d2d7830507e6d05410"
BIGROOM_URL = "https://researchdata.tuwien.ac.at/api/records/y3ggy-hxp10/files/BigRoom.zip/content"
ARCHIVE_BYTES = 59178834498
LABEL = "001_chips_can"
# Independent first-message UTC seconds and SHA-256 of the first 128 KiB
# starting at each member's local ZIP header. Derived from the actual ROS data.
CLOCKS = {
    2: (8415649882, "a2c874be5e6b68ad68c170c79714de19287c00dfd852f5b0a4cb67dfe07758a4", "2019-08-15T14:45:25"),
    3: (16897592197, "1662d7a6395895391b1dc373f683d565b7b494ca9d4553e87e4f23d4269f9695", "2019-08-15T14:56:28"),
    4: (25254454200, "dbfcc5257fc014c2ec5ac29b9320433c5774d32039d708f9b2312b5a7b68b3b8", "2019-08-15T15:06:31"),
}
INK = "#222D34"
MUTED = "#4C5961"
TEAL = "#006C70"
BAND = "#F2DFB2"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.55,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.55,
    "ytick.major.width": 0.55, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
})


def parse_record(stream):
    """Read a ROS bag v2 record from an in-memory prefix (data may be truncated)."""
    size = struct.unpack("<I", stream.read(4))[0]
    header = io.BytesIO(stream.read(size))
    fields = {}
    while header.tell() < size:
        length = struct.unpack("<I", header.read(4))[0]
        name, value = header.read(length).split(b"=", 1)
        fields[name] = value
    length = struct.unpack("<I", stream.read(4))[0]
    return fields, stream.read(length)


def verify_clocks():
    for visit, (start, digest, utc) in CLOCKS.items():
        end = start + 131071
        req = Request(f"{BIGROOM_URL}?range={start}-{end}", headers={"Range": f"bytes={start}-{end}"})
        with urlopen(req, timeout=30) as response:
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVE_BYTES}":
                raise ValueError("Unexpected range for BigRoom")
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Source prefix changed")
        *_, name_length, extra_length = struct.unpack("<4s5H3L2H", data[:30])
        assert data[30:30 + name_length].decode() == f"KennyLab/scene{visit}.bag"
        bag = io.BytesIO(zlib.decompressobj(-15).decompress(data[30 + name_length + extra_length:]))
        assert bag.readline() == b"#ROSBAG V2.0\n"
        parse_record(bag)
        chunk_header, payload = parse_record(bag)
        assert chunk_header[b"compression"] == b"none"
        chunk = io.BytesIO(payload)
        while chunk.tell() < len(payload):
            header, _ = parse_record(chunk)
            if header[b"op"] == b"\x02":
                seconds, _ = struct.unpack("<II", header[b"time"])
                assert datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") == utc
                break
        else:
            raise ValueError("First ROS data message missing")


def get_cloud(archive, visit):
    folder = f"BigRoom/scene{visit}/planes/"
    matched = []
    for name in archive.namelist():
        if name.startswith(folder) and name.endswith("_GT.anno"):
            for line in archive.read(name).decode().splitlines():
                fields = line.split()
                if fields and fields[0] == LABEL and "false" in fields:
                    indices = np.unique([int(token) for token in fields[1:] if token != "false"])
                    matched.append((name, indices))
    if len(matched) != 1:
        raise ValueError(f"Expected exactly one non-floor chips-can record on visit {visit}")
    annotation, indices = matched[0]
    member = annotation.replace("_GT.anno", ".pcd")
    data = archive.read(member)
    head, binary = data.split(b"DATA binary\n", 1)
    fields = dict(row.split(" ", 1) for row in head.decode().splitlines() if " " in row)
    assert fields["FIELDS"] == "x y z rgb normal_x normal_y normal_z curvature"
    assert fields["SIZE"].split() == ["4"] * 8 and fields["COUNT"].split() == ["1"] * 8
    assert fields["TYPE"].split() == ["F", "F", "F", "U", "F", "F", "F", "F"]
    n = int(fields["POINTS"])
    if len(binary) < n * 32 or any(binary[n * 32:]):
        raise ValueError(f"PCD payload damaged in {member}")
    records = np.frombuffer(binary, dtype="<f4", count=n * 8).reshape(n, 8)
    xyz = records[:, :3].astype(float)
    packed = records[:, 3].view("<u4")
    rgb = np.column_stack([(packed >> shift) & 255 for shift in (16, 8, 0)]).astype("uint8")
    if not np.isfinite(xyz).all() or indices.min() < 0 or indices.max() >= n:
        raise ValueError("Unexpected coordinate or point index")
    assert len(indices) >= 32
    return xyz, rgb, indices, member


def render_surface(points, rgb, indices):
    """Orthographic frontmost-point rendering, preserving original packed RGB."""
    front = np.array([-0.55, 1., .9])
    front /= np.linalg.norm(front)
    right = np.array([-front[1], front[0], 0.])
    right /= np.linalg.norm(right)
    up = np.cross(front, right)
    projected = points @ np.column_stack([right, up, front])
    xy = projected[:, :2]
    origin = xy.min(axis=0) - .025
    pitch = .002
    width, height = np.ceil((xy.max(axis=0) + .025 - origin) / pitch).astype(int)
    col, row = np.floor((xy - origin) / pitch).astype(int).T
    order = np.argsort(projected[:, 2], kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    frontmost = np.full(width * height, -1)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        np.maximum.at(frontmost, (row + dy) * width + col + dx, rank)
    image = np.full((width * height, 3), 255, dtype="uint8")
    seen = frontmost >= 0
    image[seen] = rgb[order[frontmost[seen]]]
    extent = [origin[0], origin[0] + width * pitch, origin[1], origin[1] + height * pitch]
    return image.reshape(height, width, 3), extent, np.median(xy[indices], axis=0)


def old_grid_distances(old, new):
    lower = np.floor(old / .5) * .5
    upper = lower + .5
    nearest = np.maximum(np.maximum(lower - new, new - upper), 0.)
    farthest = np.maximum(np.abs(new - lower), np.abs(new - upper))
    return 100 * np.array([np.linalg.norm(nearest), np.linalg.norm(farthest)])


def title(fig, x, letter, text):
    fig.text(x, .945, letter, fontsize=11, weight="bold")
    fig.text(x + .029, .945, text, fontsize=8.5, weight="bold")


def make_figure(clouds, outdir):
    positions = np.array([np.median(p[ix, :2], axis=0) for p, _, ix, _ in clouds])
    distances = 100 * np.linalg.norm(np.diff(positions, axis=0), axis=1)
    limits = np.array([old_grid_distances(old, new) for old, new in zip(positions, positions[1:])])
    # Independent preregistered replay values; stop on a changed input interpretation.
    np.testing.assert_allclose(distances, [31.0347, 12.8946], atol=.0001, rtol=0)
    np.testing.assert_allclose(limits, [[20.8927, 77.6108], [0, 47.7085]], atol=.0001, rtol=0)
    fig = plt.figure(figsize=(6.5, 2.53))
    title(fig, .008, "a", "A recorded support surface")
    title(fig, .356, "b", "Three dated positions")
    title(fig, .698, "c", "Did the can shift?")
    fig.text(.009, .873, "BigRoom · visit 3 · surface 5", fontsize=7.3, color=MUTED)
    fig.text(.357, .873, "Can points in the published map frame", fontsize=7.3, color=MUTED)
    fig.text(.698, .873, "25 cm threshold, ±5 cm allowance", fontsize=7.3, color=MUTED)

    surface = fig.add_axes([.000, .224, .344, .613])
    image, extent, can = render_surface(*clouds[1][:3])
    surface.imshow(image, extent=extent, origin="lower", interpolation="antialiased")
    surface.annotate("Chips can", xy=can, xycoords="data", xytext=(.81, .88), textcoords="axes fraction",
                     fontsize=7.6, weight="bold", ha="center", color=INK,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1.1),
                     arrowprops=dict(arrowstyle="-", color=INK, lw=.85, shrinkB=3, shrinkA=2))
    surface.axis("off")
    fig.text(.009, .162, "Toyota HSR · oblique RGB point-cloud view", fontsize=7, color=MUTED)

    top = fig.add_axes([.411, .525, .248, .237])
    for visit, (p, _, ix, _), pos in zip(CLOCKS, clouds, positions):
        top.scatter(p[ix, 0], p[ix, 1], s=.16, c="#759C9C", linewidths=0, rasterized=True)
        top.plot(*pos, marker="+", mew=1.1, ms=5.8, color=INK)
        top.annotate(str(visit), pos, xytext=(0, 11), textcoords="offset points",
                     fontsize=7.4, weight="bold", ha="center", color=INK)
    top.set(xlim=(.59, 1.16), ylim=(-2.952, -2.735), aspect="equal",
            xticks=(.6, .8, 1.), yticks=(-2.9, -2.8), xlabel="x (m)", ylabel="y (m)")
    top.xaxis.labelpad = 0
    top.yaxis.labelpad = 1
    top.tick_params(pad=1.8)
    left, mid, right = .359, .426, .532
    for x, text in ((left, "Visit"), (mid, "UTC"), (right, "(x, y) in metres")):
        fig.text(x, .343, text, fontsize=7.1, weight="bold")
    for row, (visit, pos) in enumerate(zip(CLOCKS, positions)):
        y = .280 - row * .062
        clock = CLOCKS[visit][2][11:16]
        for x, value in ((left, str(visit)), (mid, clock), (right, f"({pos[0]:.3f}, {pos[1]:.3f})".replace("-", "−"))):
            fig.text(x, y, value, fontsize=7.1)
    fig.text(.359, .082, "Run starts on 15 August 2019", fontsize=6.9, color=MUTED)

    dist = fig.add_axes([.745, .394, .234, .403])
    dist.axvspan(20, 30, color=BAND, lw=0, zorder=0)
    dist.axvline(25, color="#936C2F", lw=.65, ls=(0, (2, 1.5)), zorder=1)
    for y, bounds, value in zip([1, 0], limits, distances):
        dist.plot(bounds, [y, y], color=MUTED, lw=1.1, marker="|", ms=5.5, mew=.85)
        dist.plot(value, y, marker="o", color=TEAL, mec="white", mew=.7, ms=6.0)
        status = "large" if value - 5 >= 25 else "small" if value + 5 < 25 else "unresolved"
        dist.annotate(f"{value:.1f} · {status}", (value, y), xytext=(1, 6), textcoords="offset points",
                      color=TEAL, fontsize=7, weight="bold")
    dist.set(xlim=(-1, 81), ylim=(-.60, 1.65), xticks=(0, 25, 50, 75), yticks=(0, 1),
             yticklabels=("3→4", "2→3"), xlabel="Horizontal distance (cm)")
    dist.xaxis.labelpad = 2
    dist.spines["left"].set_visible(False)
    dist.tick_params(axis="y", length=0, pad=2)
    dist.tick_params(axis="x", pad=2)
    legend = fig.add_axes([.707, .142, .278, .115])
    legend.set(xlim=(0, 1), ylim=(0, 1))
    legend.axis("off")
    legend.plot([.02, .16], [.77, .77], color=MUTED, lw=1.1, marker="|", ms=4.5)
    legend.text(.215, .77, "Prior 0.5 m cell", va="center", fontsize=7.1)
    legend.plot(.09, .15, "o", color=TEAL, ms=4.7)
    legend.text(.215, .15, "Prior fine position", va="center", fontsize=7.1)

    source = "Adapted from Edith Langer, ObChange Dataset (TU Wien, 2022), CC BY 4.0 · doi.org/10.48436/y3ggy-hxp10"
    fig.text(.009, .013, source, fontsize=6, color=MUTED, url="https://doi.org/10.48436/y3ggy-hxp10")
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "hsr_bigroom.pdf", dpi=320, metadata={
        "Title": "BigRoom chips-can revisit evidence", "Subject": source, "CreationDate": None, "ModDate": None})
    fig.savefig(outdir / "hsr_bigroom.png", dpi=300, metadata={"Description": source})
    plt.close(fig)
    for visit, (points, _, indices, member), pos in zip(CLOCKS, clouds, positions):
        print(f"Visit {visit} | {CLOCKS[visit][2]} UTC | {member} | {len(indices)}/{len(points)} | {pos}")
    print("Fine distances (cm):", distances, "\nPrevious-cell ranges (cm):", limits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Publisher's ObChange.zip")
    parser.add_argument("--outdir", type=Path, default=PANEL_DIR)
    parser.add_argument("--check-clocks", action="store_true", help="Verify embedded UTC seconds from original ROS messages")
    args = parser.parse_args()
    md5 = hashlib.md5()
    with args.archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            md5.update(block)
    if md5.hexdigest() != SOURCE_MD5:
        raise ValueError("Archive disagrees with publisher MD5")
    if args.check_clocks:
        verify_clocks()
    with ZipFile(args.archive) as z:
        scans = [get_cloud(z, s) for s in CLOCKS]
    make_figure(scans, args.outdir)
