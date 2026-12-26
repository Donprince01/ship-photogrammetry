"""Mark Turva control points on original photo pixels."""
import argparse
from collections import Counter
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime
import json
import ntpath
import os
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SHARE = WORK.parent.parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ORIGINAL = HERE / "clicks_t9b.csv"
OUTPUT = HERE / "clicks_manual.csv"
SETTINGS = HERE / "points_tool_settings.json"
RENDERS = HERE / "review_renders"   # <image name>.png per photo, from tools_review_renders.py
NONE = "(none)"   # no active point: select / move / delete markers, add points from a menu
# deck-view remarks: switched on/off per photo with one click (or the key), for photos that show deck surfaces.
# "Top deck" is the compass deck on top of the wheelhouse.
DECK_REMARKS = (("Bow deck", "F5"), ("Rear deck", "F6"), ("Top deck", "F7"))


def file_key(path):
    return ntpath.basename(str(path)).casefold()


def blocked_folder(path):
    return any(part.casefold() == "do not use" or
               (i and path.parts[i-1].casefold() == "by_angle" and
                part.casefold() in {"_doubles", "unplaced"})
               for i, part in enumerate(path.parts))


@dataclass
class Photo:
    path: Path
    camera: dict | None = None

    @property
    def key(self):
        return file_key(self.path)

    @property
    def host_path(self):
        return ntpath.join(r"C:\Projects", *self.path.relative_to(SHARE).parts)


def catalog():
    blocked, paths = set(), {}
    priorities = {"by_angle": 1}
    for folder, _, names in os.walk(WORK):
        path = Path(folder)
        relative = path.relative_to(WORK)
        if not relative.parts:
            continue
        excluded = blocked_folder(relative)
        priority = priorities.get(relative.parts[0].casefold())
        if not excluded and priority is None:
            continue
        for name in names:
            if Path(name).suffix.casefold() not in IMAGE_TYPES or ".mask." in name.casefold():
                continue
            key = file_key(name)
            if excluded:
                blocked.add(key)
            elif key not in paths or (priority, str(path).casefold()) < paths[key][:2]:
                paths[key] = (priority, str(path).casefold(), path / name)
    cameras = json.loads((HERE / "cameras_merged.json").read_text(encoding="utf-8-sig"))["cameras"]
    photos = {}
    for camera in cameras:
        key = file_key(camera["image"])
        # only the user's sorted by_angle folders are listed; a camera is attached to its by_angle copy
        if key in blocked or key in photos or key not in paths or paths[key][0] != 1:
            continue
        photos[key] = Photo(paths[key][2], camera)
    for key in sorted(paths):
        if key not in blocked and key not in photos and paths[key][0] == 1:
            photos[key] = Photo(paths[key][2])
    return photos, blocked


def read_points():
    with (HERE / "points_rhino.csv").open(newline="", encoding="utf-8-sig") as file:
        return {row[0].strip(): np.array(row[1:4], dtype=float) for row in csv.reader(file)
                if row and row[0].strip().startswith("point ")}


def point_labels():
    return sorted(read_points(), key=lambda label: int(label.split()[1]))


def read_notes():
    """what each point marks (points_new_notes.csv; the last line of a point counts)"""
    try:
        with (HERE / "points_new_notes.csv").open(newline="", encoding="utf-8-sig") as file:
            return {row[0].strip(): row[1].strip() for row in csv.reader(file) if len(row) > 1 and row[0].strip().startswith("point ")}
    except OSError:
        return {}


def read_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def split_remarks(value):
    """photo remarks as a list: accepts a list or a ';'-separated string, drops blanks and repeats"""
    items = value if isinstance(value, list) else str(value or "").split(";")
    out = []
    for item in items:
        item = str(item).strip()
        if item and item not in out:
            out.append(item)
    return out


def import_remarks(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        sample = file.read(4096)
        file.seek(0)
        delimiter = ";" if sample.splitlines() and ";" in sample.splitlines()[0] else ","
        rows = csv.DictReader(file, skipinitialspace=True, delimiter=delimiter)
        names = {name.strip().casefold(): name for name in rows.fieldnames or []}
        if "remark" not in names or not ({"image", "filename", "point"} & names.keys()):
            raise ValueError("CSV needs image,remark or point,remark headers.")
        images, points = {}, {}
        for row in rows:
            def value(column):
                return (row.get(names.get(column), "") or "").strip()

            remark = value("remark")
            image = value("image") or value("filename")
            point = value("point").casefold()
            if not remark:
                continue
            if image:   # several rows (or 'a; b') per photo add several remarks
                entry = images.setdefault(file_key(image), [])
                entry += [r for r in split_remarks(remark) if r not in entry]
            if point:
                if point.isdecimal():
                    point = f"point {int(point)}"
                if point not in set(point_labels()):
                    raise ValueError(f"Unknown point {point} (CSV line {rows.line_num}).")
                points[point] = remark
    return images, points


def read_clicks(path, blocked):
    clicks = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for path, label, u, v in csv.reader(file, skipinitialspace=True):
            key = file_key(path)
            if key not in blocked:
                clicks.setdefault(key, {})[label.strip()] = (path, float(u), float(v))
    return clicks


def save_clicks(path, clicks):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.writer(file)
            for key in sorted(clicks):
                for label, (original, u, v) in sorted(clicks[key].items()):
                    writer.writerow((original, label, f"{u:.2f}", f"{v:.2f}"))
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def project(photo, points):
    c = photo.camera
    if c is None:
        return {}
    result = {}
    for label, point in points.items():
        x, y, z = np.asarray(c["R_world_to_cam"]) @ (point - c["C"])
        if z <= 0:
            continue
        a, b = x / z, y / z
        r = 1 + c["k1"] * (a*a + b*b)
        u, v = c["f"]*a*r + c["cx"], c["f"]*b*r + c["cy"]
        if 0 <= u < c["w"] and 0 <= v < c["h"]:
            result[label] = (u, v)
    return result


class MouseNavigation:
    """Map native mouse XButtons and mapped browser back/forward commands."""
    def __init__(self, window, canvas, enabled, navigate):
        self.hooks = []
        self.pending = []
        self.enabled = enabled.get()
        enabled.trace_add("write", lambda *_: setattr(self, "enabled", enabled.get()))
        self.timer = None
        if os.name != "nt":
            return
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        pointer = ctypes.c_ssize_t
        callback_type = ctypes.WINFUNCTYPE(pointer, wintypes.HWND, wintypes.UINT,
                                          wintypes.WPARAM, wintypes.LPARAM)
        self.set_proc = (user32.SetWindowLongPtrW if ctypes.sizeof(ctypes.c_void_p) == 8
                         else user32.SetWindowLongW)
        self.set_proc.argtypes = [wintypes.HWND, ctypes.c_int, pointer]
        self.set_proc.restype = pointer
        user32.CallWindowProcW.argtypes = [pointer, wintypes.HWND, wintypes.UINT,
                                           wintypes.WPARAM, wintypes.LPARAM]
        user32.CallWindowProcW.restype = pointer
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND

        def attach(handle):
            @callback_type
            def procedure(hwnd, msg, wparam, lparam):
                if self.enabled:
                    if msg in (0x020B, 0x020C) and ((wparam >> 16) & 0xFFFF) in (1, 2):
                        if msg == 0x020C:
                            self.pending.append(1 if ((wparam >> 16) & 0xFFFF) == 2 else -1)
                        return 1
                    if msg == 0x0319:
                        command = (lparam >> 16) & 0x0FFF
                        if command in (1, 2):
                            self.pending.append(1 if command == 2 else -1)
                            return 1
                return user32.CallWindowProcW(previous, hwnd, msg, wparam, lparam)

            previous = self.set_proc(handle, -4, ctypes.cast(procedure, ctypes.c_void_p).value)
            if previous:
                self.hooks.append((handle, previous, procedure))

        window.update_idletasks()
        handles = {canvas.winfo_id()}
        handle = window.winfo_id()
        handles.add(handle)
        parent = user32.GetParent(handle)
        if parent:
            handles.add(parent)
        for handle in handles:
            attach(handle)

        def poll():
            for direction in self.pending[:]:
                navigate(direction)
            self.pending.clear()
            self.timer = window.after(25, poll)

        self.timer = window.after(25, poll)

    def close(self, window):
        if self.timer:
            window.after_cancel(self.timer)
        for handle, previous, _ in self.hooks:
            self.set_proc(handle, -4, previous)
        self.hooks.clear()


class App:
    def __init__(self, root, photos, blocked, points):
        self.root, self.photos = root, photos
        self.points = points
        self.predictions = {key: project(photo, points) for key, photo in photos.items()}
        self.clicks = read_clicks(OUTPUT if OUTPUT.is_file() else ORIGINAL, blocked)
        self.point = tk.StringVar(value=next(iter(points)))
        self.notes, self.note = read_notes(), tk.StringVar()
        self.point.trace_add("write", lambda *_: self.show_note())
        self.query = tk.StringVar()
        settings = read_settings()
        # photo remarks: a list per photo (older settings stored one string)
        self.image_remarks = {key: split_remarks(value) for key, value in settings.get("image_remarks", {}).items()}
        # default remark = the user's angle folder (by_angle/<folder>), so photos can be selected by angle
        for key, photo in photos.items():
            if key not in self.image_remarks:
                try:
                    self.image_remarks[key] = [photo.path.relative_to(WORK / "by_angle").parts[0]]
                except ValueError:
                    pass
        self.point_remarks = settings.get("point_remarks", {})
        self.view_zoom = float(settings.get("zoom", 1.0))
        self.view_center = np.asarray(settings.get("center", [.5, .5]), dtype=float)
        self.folder = None
        self.group = tk.StringVar(value="All remarks")
        self.folder_text = tk.StringVar()
        self.predicted_only = tk.BooleanVar()
        self.show_predictions = tk.BooleanVar(value=True)
        self.side_buttons = tk.BooleanVar(value=True)
        self.overlay = tk.BooleanVar(value=False)
        self.overlay_alpha = tk.DoubleVar(value=0.5)
        self.render = None
        self.status = tk.StringVar()
        self.image = self.bitmap = None
        self.current = None
        self.selection = None
        self.visible = []
        self.drag_origin = None
        self.drag_point = None
        self.drag_prediction = False
        self.pan_origin = None
        self.render_job = None

        root.title("Turva Control Points")
        root.geometry("1360x850")
        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Previous", command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(toolbar, text="Next", command=lambda: self.step(1)).pack(side="left", padx=(4, 12))
        ttk.Label(toolbar, text="Active point").pack(side="left")
        labels = [NONE] + point_labels()
        self.point_box = combo = ttk.Combobox(toolbar, values=labels, textvariable=self.point, state="readonly", width=11)
        combo.pack(side="left", padx=5)
        combo.bind("<<ComboboxSelected>>", self.filter)
        ttk.Checkbutton(toolbar, text="Only predicted images", variable=self.predicted_only,
                        command=self.filter).pack(side="left", padx=6)
        ttk.Checkbutton(toolbar, text="Show predictions", variable=self.show_predictions,
                        command=self.schedule_draw).pack(side="left", padx=6)
        ttk.Checkbutton(toolbar, text="Mouse Back / Forward", variable=self.side_buttons).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Fit", command=self.fit).pack(side="left", padx=6)
        # review overlay: the mesh rendered from this photo's solved camera (review_renders/, made by
        # tools_review_renders.py), blended over the photo. F2 toggles it.
        ttk.Checkbutton(toolbar, text="Mesh overlay (F2)", variable=self.overlay,
                        command=self.schedule_draw).pack(side="left", padx=(12, 4))
        ttk.Scale(toolbar, from_=0.0, to=1.0, variable=self.overlay_alpha, length=140,
                  command=lambda _: self.schedule_draw()).pack(side="left")

        footer = ttk.Frame(root, padding=(8, 4))
        footer.pack(side="bottom", fill="x")
        ttk.Label(footer, textvariable=self.note, font=("Segoe UI", 10, "bold")).pack(anchor="w")   # what the active point marks
        ttk.Label(footer, textvariable=self.status).pack(anchor="w")
        ttk.Label(footer, textvariable=self.folder_text).pack(anchor="w")
        ttk.Label(footer, text="Click to mark · Drag a marker to move · Ctrl-click / right-click to delete · "
                  "Wheel to zoom · Middle-drag or Shift-drag to pan · Esc = no active point (none): "
                  "click a marker to select it, click a grey cross to place it there, click elsewhere to add a point "
                  "from a menu · F5 / F6 / F7 = Bow / Rear / Top (compass) deck remark on/off").pack(anchor="w")
        left = ttk.Frame(root, padding=(8, 0, 6, 0))
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Filter by filename").pack(anchor="nw")
        ttk.Entry(left, textvariable=self.query, width=35).pack(anchor="nw", pady=(0, 5))
        self.query.trace_add("write", lambda *_: self.filter())
        self.group_box = ttk.Combobox(left, width=35, textvariable=self.group, state="readonly")
        self.group_box.pack(anchor="w", pady=(0, 4))
        self.group_box.bind("<<ComboboxSelected>>", self.group_changed)
        actions = ttk.Frame(left)
        actions.pack(fill="x", pady=(0, 5))
        ttk.Button(actions, text="Import CSV", command=self.import_groups).pack(side="left")
        ttk.Button(actions, text="Photo remark", command=lambda: self.edit_remark(False)).pack(side="left")
        ttk.Button(actions, text="Point remark", command=lambda: self.edit_remark(True)).pack(side="left")
        ttk.Button(actions, text="New point", command=self.new_point).pack(side="left")
        # deck view: switch a deck remark on/off for this photo (count = photos that have it)
        decks = ttk.LabelFrame(left, text="Deck view remarks  (F5 / F6 / F7)", padding=(4, 0, 4, 2))
        decks.pack(fill="x", pady=(0, 5))
        deck_row = ttk.Frame(decks)
        deck_row.pack(anchor="w")
        self.deck_vars, self.deck_buttons = {}, {}
        for name, key in DECK_REMARKS:
            var = tk.BooleanVar()
            button = ttk.Checkbutton(deck_row, text=name, variable=var, command=lambda n=name: self.toggle_deck(n))
            button.pack(side="left", padx=(0, 6))
            self.deck_vars[name], self.deck_buttons[name] = var, button
            root.bind(f"<{key}>", lambda _, n=name: self.toggle_deck(n, flip=True))
        self.deck_counts = tk.StringVar()
        ttk.Label(decks, textvariable=self.deck_counts).pack(anchor="w")
        self.answer = tk.StringVar()
        ttk.Label(left, textvariable=self.answer).pack(anchor="w")
        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="both", expand=True)
        photo_tab, folder_tab = ttk.Frame(self.tabs), ttk.Frame(self.tabs)
        self.tabs.add(photo_tab, text="Photos")
        self.tabs.add(folder_tab, text="Folders")
        self.folder_tree = ttk.Treeview(folder_tab, show="tree", selectmode="browse", height=12)
        folder_scroll = ttk.Scrollbar(folder_tab, orient="vertical", command=self.folder_tree.yview)
        folder_scroll.pack(side="right", fill="y")
        self.folder_tree.configure(yscrollcommand=folder_scroll.set)
        self.folder_tree.pack(fill="both", expand=True)
        self.folders = {"all": None}
        self.folder_tree.insert("", "end", iid="all", text="All folders", open=True)
        nodes = {(): "all"}
        for path in sorted({photo.path.parent.relative_to(WORK).parts for photo in photos.values()}):
            for depth in range(1, len(path) + 1):
                prefix = path[:depth]
                if prefix not in nodes:
                    node = self.folder_tree.insert(nodes[prefix[:-1]], "end", text=prefix[-1])
                    nodes[prefix] = node
                    self.folders[node] = WORK.joinpath(*prefix)
        self.folder_tree.bind("<Double-1>", self.choose_folder)
        self.folder_tree.bind("<Return>", self.choose_folder)
        scrollbar = ttk.Scrollbar(photo_tab, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        self.listbox = tk.Listbox(photo_tab, width=43, exportselection=False, yscrollcommand=scrollbar.set)
        self.listbox.pack(fill="both", expand=True)
        scrollbar.config(command=self.listbox.yview)
        self.listbox.bind("<<ListboxSelect>>", self.list_selected)
        # quick point column (right): pick the active point while staying on this image.
        # "✓" = clicked in this image, "·" = predicted inside this image
        right = ttk.Frame(root, padding=(4, 4))
        right.pack(side="right", fill="y")
        ttk.Label(right, text="Points").pack(anchor="n")
        self.point_list = tk.Listbox(right, width=13, exportselection=False, activestyle="none")
        self.point_list.pack(fill="y", expand=True)
        self.point_list.bind("<<ListboxSelect>>", self.point_column_selected)
        self.canvas = tk.Canvas(root, bg="#1c2026", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        for name, handler in {
            "<Configure>": self.resize, "<MouseWheel>": self.zoom,
            "<Button-1>": self.press, "<B1-Motion>": self.move_point, "<ButtonRelease-1>": self.release,
            "<Control-Button-1>": self.delete_at, "<Button-3>": self.delete_at,
            "<Button-2>": self.pan_start, "<B2-Motion>": self.pan,
            "<Shift-Button-1>": self.pan_start, "<Shift-B1-Motion>": self.pan,
        }.items():
            self.canvas.bind(name, handler)
        for key in ("Left", "Right", "Prior", "Next", "BackSpace", "space", "Delete"):
            root.bind(f"<{key}>", self.keypress)
        root.bind("<Control-s>", lambda _: self.save())
        root.bind("<Escape>", self.no_point)
        root.bind("<F2>", lambda _: (self.overlay.set(not self.overlay.get()), self.schedule_draw()))
        self.mouse = MouseNavigation(root, self.canvas, self.side_buttons, self.step)
        if not self.mouse.hooks:
            self.side_buttons.set(False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_groups()
        self.filter()

    def choose_folder(self, event):
        node = (self.folder_tree.identify_row(event.y) if event.type == tk.EventType.ButtonPress
                else self.folder_tree.focus())
        if node in self.folders:
            self.folder = self.folders[node]
            self.tabs.select(0)
            self.filter()

    def refresh_groups(self):
        groups = ["All remarks"]
        photo_values = {r for remarks in self.image_remarks.values() for r in remarks}
        for kind, values in (("Photos", photo_values), ("Points", set(self.point_remarks.values()))):
            groups += [f"{kind} · {value}" for value in sorted(values, key=str.casefold)]
        self.group_box["values"] = groups
        if self.group.get() not in groups:
            self.group.set("All remarks")

    def group_changed(self, _=None):
        group = self.group.get()
        labels = point_labels()
        if group.startswith("Points · "):
            labels = [label for label in labels if self.point_remarks.get(label) == group[9:]]
        self.point_box["values"] = labels
        if labels and self.point.get() not in labels:
            self.point.set(labels[0])
        self.filter()

    def import_groups(self):
        file = filedialog.askopenfilename(parent=self.root, title="Import remark groups",
                                          filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not file:
            return
        try:
            images, points = import_remarks(Path(file))
            matched = {key: value for key, value in images.items() if key in self.photos}
            for key, value in matched.items():   # added to the photo's remarks, existing ones kept
                entry = self.image_remarks.setdefault(key, [])
                entry += [r for r in value if r not in entry]
            self.point_remarks.update(points)
            self.save_settings()
        except (OSError, ValueError, csv.Error) as error:
            messagebox.showerror("Could not import remarks", str(error))
            return
        self.refresh_groups()
        self.group_changed()
        self.sync_deck_buttons()
        messagebox.showinfo("Remarks imported", f"{len(matched)} photos and {len(points)} points. "
                            f"{len(images) - len(matched)} photo filenames were unavailable.")

    def edit_remark(self, point):
        key = self.point.get() if point else self.current
        if key is None:
            return
        entries = self.point_remarks if point else self.image_remarks
        if point:
            value = simpledialog.askstring("Group remark", "Enter a group title. Leave blank to clear it.",
                                           initialvalue=entries.get(key, ""), parent=self.root)
        else:
            value = simpledialog.askstring(
                "Photo remarks", "Remarks for this photo, separated by ;\n"
                "(add one by typing  ; new remark  at the end). Leave blank to clear all.",
                initialvalue="; ".join(entries.get(key, [])), parent=self.root)
        if value is None:
            return
        if not value.strip():
            entries.pop(key, None)
        elif point:
            entries[key] = value.strip()
        else:
            entries[key] = split_remarks(value)
        self.refresh_groups()
        self.group_changed()
        self.sync_deck_buttons()
        try:
            self.save_settings()
        except OSError as error:
            messagebox.showerror("Could not save remarks", str(error))

    def toggle_deck(self, name, flip=False):
        """switch one deck remark on/off for the current photo (check button, or F5/F6/F7 with flip)"""
        if self.current is None:
            self.sync_deck_buttons()
            return "break"
        var = self.deck_vars[name]
        if flip:
            var.set(not var.get())
        entry = self.image_remarks.setdefault(self.current, [])
        if var.get() and name not in entry:
            entry.append(name)
        elif not var.get() and name in entry:
            entry.remove(name)
        if not entry:
            self.image_remarks.pop(self.current, None)
        self.refresh_groups()
        self.refresh_row()
        self.sync_deck_buttons()
        try:
            self.save_settings()
        except OSError as error:
            messagebox.showerror("Could not save remarks", str(error))
        return "break"

    def sync_deck_buttons(self):
        """tick the deck buttons that this photo has; show how many photos have each"""
        remarks = self.image_remarks.get(self.current, []) if self.current else []
        counts = []
        for name, var in self.deck_vars.items():
            var.set(name in remarks)
            counts.append(f"{name.split()[0].lower()} {sum(name in entry for entry in self.image_remarks.values())}")
        self.deck_counts.set("photos marked: " + " · ".join(counts))

    def new_point(self):
        """Create the next free point number. It has no 3D position yet (nan), so no predictions."""
        number = max((int(label.split()[1]) for label in read_points()), default=-1) + 1
        description = simpledialog.askstring(
            "New point", f"Create point {number}.\nDescribe what it marks (for Claude):", parent=self.root)
        if description is None:
            return
        label = f"point {number}"
        try:
            path = HERE / "points_rhino.csv"
            data = path.read_bytes()
            prefix = b"" if not data or data.endswith(b"\n") else b"\r\n"
            with path.open("ab") as file:
                file.write(prefix + f"{label},nan,nan,nan,0.1\r\n".encode())
            notes = HERE / "points_new_notes.csv"
            with notes.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow([label, description.strip(), datetime.now().isoformat(timespec="seconds")])
            self.notes[label] = description.strip()
        except OSError as error:
            messagebox.showerror("Could not add point", str(error))
            return
        self.points[label] = np.full(3, np.nan)
        if self.group.get().startswith("Points · "):
            self.group.set("All remarks")
        self.point_box["values"] = [NONE] + point_labels()
        self.point.set(label)
        self.show_note()
        self.predicted_only.set(False)  # a new point has no predictions yet
        self.filter()
        self.refresh_point_column()
        self.update_status()

    def save_settings(self):
        data = {"zoom": self.view_zoom, "center": self.view_center.tolist(),
                "image_remarks": self.image_remarks, "point_remarks": self.point_remarks}
        temporary = SETTINGS.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(SETTINGS)

    def filter(self, _=None):
        point = self.point.get()
        query = self.query.get().strip().casefold()
        group = self.group.get()
        self.visible = [key for key, photo in self.photos.items() if query in key
                        and (self.folder is None or photo.path.is_relative_to(self.folder))
                        and (not group.startswith("Photos · ") or group[9:] in self.image_remarks.get(key, []))
                        and (not self.predicted_only.get() or point == NONE or point in self.predictions[key])]
        self.listbox.delete(0, "end")
        for key in self.visible:
            self.listbox.insert("end", self.row_text(key))
        self.answer.set(f"{len(self.visible)} images")
        if self.visible:
            if self.current in self.visible:
                self.select_row()
                self.schedule_draw()
                self.update_status()
            else:
                self.open_image(self.visible[0])
        else:
            self.current = self.image = None
            self.schedule_draw()
            self.update_status()
            self.sync_deck_buttons()

    def row_text(self, key):
        photo = self.photos[key]
        remarks = self.image_remarks.get(key)
        suffix = f"  · {', '.join(remarks)}" if remarks else ""
        return photo.path.name + ("" if photo.camera else "  · unplaced") + suffix

    def refresh_row(self):
        """rewrite the current photo's line in the list (its remarks changed), keeping it selected"""
        if self.current in self.visible:
            i = self.visible.index(self.current)
            self.listbox.delete(i)
            self.listbox.insert(i, self.row_text(self.current))
            self.select_row()

    def select_row(self):
        i = self.visible.index(self.current)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(i)
        self.listbox.activate(i)
        self.listbox.see(i)

    def list_selected(self, _):
        selected = self.listbox.curselection()
        if selected and self.visible[selected[0]] != self.current:
            self.open_image(self.visible[selected[0]])

    def step(self, direction):
        if self.current in self.visible:
            i = self.visible.index(self.current)
            target = min(max(i + direction, 0), len(self.visible) - 1)
            if target != i:
                self.open_image(self.visible[target])

    def open_image(self, key):
        self.current = key
        self.selection = None
        self.select_row()
        try:
            raw = np.fromfile(self.photos[key].path, dtype=np.uint8)
            self.image = cv2.imdecode(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        except (OSError, ValueError, cv2.error):
            self.image = None
        self.render = None
        render_path = RENDERS / f"{key}.png"
        if self.image is not None and render_path.is_file():
            try:
                render = cv2.imdecode(np.fromfile(render_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.render = cv2.resize(render, (self.image.shape[1], self.image.shape[0]))
            except (OSError, ValueError, cv2.error):
                self.render = None
        self.apply_view()
        self.update_status()
        self.sync_deck_buttons()

    def show_note(self):
        """line above the status: what the active point marks"""
        label = self.point.get()
        note = self.notes.get(label, "")
        self.note.set(f"{label} = {note}" if note else "" if label == NONE else label)

    def update_status(self):
        if self.current is None:
            self.folder_text.set(str(self.folder.relative_to(WORK)) if self.folder else "")
            self.status.set(f"No matching images for {self.point.get()}")
            return
        i = self.visible.index(self.current) + 1
        self.folder_text.set(self.photos[self.current].host_path.rsplit("\\", 1)[0])
        status = "Image could not be opened" if self.image is None else (
            "Marked" if self.point.get() in self.clicks.get(self.current, {}) else "Ready to mark")
        if self.point.get() == NONE:
            status = (f"selected: {self.selection}" if self.selection else "nothing selected") + \
                " · click marker = select/move · right-click = delete · click empty = add"
        elif self.point.get() not in self.points:
            status += " (manual only)"
        overlay = "mesh overlay ready" if self.render is not None else "no mesh overlay (no solved camera)"
        self.status.set(f"{i}/{len(self.visible)}   {self.photos[self.current].path.name}   "
                        f"{self.point.get()} · {status}   |   {overlay}   |   Autosave: {OUTPUT.name}")

    def resize(self, _):
        self.apply_view()

    def fit(self):
        self.view_zoom = 1.0
        self.view_center = np.array([.5, .5])
        self.apply_view()

    def view_dimensions(self):
        h, w = self.image.shape[:2]
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        return np.array([w, h]), np.array([cw, ch]), min(cw/w, ch/h)

    def apply_view(self):
        if self.image is not None:
            image, canvas, fit_scale = self.view_dimensions()
            self.scale = fit_scale * self.view_zoom
            self.offset = canvas/2 - self.view_center*image*self.scale
        self.schedule_draw()

    def remember_view(self):
        image, canvas, fit_scale = self.view_dimensions()
        self.view_zoom = self.scale/fit_scale
        self.view_center = (canvas/2 - self.offset)/(image*self.scale)

    def zoom(self, event):
        if self.image is None:
            return
        cursor = np.array([event.x, event.y])
        old = self.scale
        self.scale = float(np.clip(old * 1.22**(event.delta/120), .025, 20))
        self.offset = cursor - (cursor - self.offset)*self.scale/old
        self.remember_view()
        self.schedule_draw()

    def pan_start(self, event):
        self.drag_point = None
        self.pan_origin = None
        self.drag_origin = None
        self.pan_origin = np.array([event.x, event.y])
        return "break"

    def pan(self, event):
        if self.image is not None and self.pan_origin is not None:
            cursor = np.array([event.x, event.y])
            self.offset += cursor - self.pan_origin
            self.pan_origin = cursor
            self.remember_view()
            self.schedule_draw()
        return "break"

    def refresh_point_column(self):
        if not hasattr(self, "point_list"):
            return
        labels = list(self.point_box["values"]) or [NONE] + point_labels()
        done = self.clicks.get(self.current, {}) if self.current else {}
        pred = self.predictions.get(self.current, {}) if self.current else {}
        self.point_list.delete(0, "end")
        for label in labels:
            mark = " " if label == NONE else "✓" if label in done else ("·" if label in pred else " ")
            self.point_list.insert("end", f"{mark} {label}")
            if label in done:
                self.point_list.itemconfig("end", foreground="#1a7f37")
        if self.point.get() in labels:
            i = labels.index(self.point.get())
            self.point_list.selection_set(i)
            self.point_list.see(i)

    def point_column_selected(self, _=None):
        sel = self.point_list.curselection()
        if not sel:
            return
        label = self.point_list.get(sel[0])[2:]
        if label != self.point.get():
            self.point.set(label)
            self.update_status()
            self.schedule_draw()

    def schedule_draw(self):
        if self.render_job is None:
            self.render_job = self.root.after_idle(self.draw)

    def draw(self):
        self.render_job = None
        self.refresh_point_column()
        self.canvas.delete("all")
        if self.image is None:
            self.canvas.create_text(24, 24, anchor="nw", text="No image available", fill="white")
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        matrix = np.array([[self.scale, 0, self.offset[0]], [0, self.scale, self.offset[1]]])
        frame = cv2.warpAffine(self.image, matrix, (max(w, 1), max(h, 1)),
                               borderValue=(38, 32, 28))
        if self.overlay.get() and self.render is not None:
            alpha = float(self.overlay_alpha.get())
            layer = cv2.warpAffine(self.render, matrix, (max(w, 1), max(h, 1)), borderValue=(38, 32, 28))
            frame = cv2.addWeighted(frame, 1 - alpha, layer, alpha, 0)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.bitmap = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes(), format="PPM")
        self.canvas.create_image(0, 0, anchor="nw", image=self.bitmap)
        markers = self.clicks.get(self.current, {})
        if self.show_predictions.get():
            for label, xy in self.predictions[self.current].items():
                if label not in markers:
                    self.marker(label, xy, "#c3c6cb", True)
        for label, (_, u, v) in markers.items():
            self.marker(label, (u, v), "#80ffa5", False)

    def marker(self, label, xy, color, prediction):
        x, y = np.asarray(xy)*self.scale + self.offset
        active = label == self.point.get()
        size = 8 if active else 5
        if prediction:
            self.canvas.create_line(x-size, y, x+size, y, fill=color, width=2 if active else 1)
            self.canvas.create_line(x, y-size, x, y+size, fill=color, width=2 if active else 1)
        else:
            self.canvas.create_oval(x-size, y-size, x+size, y+size, outline=color, width=2)
        if active or label == self.selection:
            self.canvas.create_oval(x-size-3, y-size-3, x+size+3, y+size+3, outline="#ffcc57")
        self.canvas.create_text(x+size+4, y-size, text=label, anchor="sw", fill="#101214")
        self.canvas.create_text(x+size+3, y-size-1, text=label, anchor="sw", fill=color)

    def pixel(self, event):
        if self.image is None:
            return None
        u, v = (np.array([event.x, event.y]) - self.offset)/self.scale
        h, w = self.image.shape[:2]
        return (u, v) if 0 <= u < w and 0 <= v < h else None

    def nearest(self, event):
        nearest, distance = None, 12
        if self.image is None:
            return None
        for label, (_, u, v) in self.clicks.get(self.current, {}).items():
            d = np.linalg.norm(np.array([u, v])*self.scale + self.offset - [event.x, event.y])
            if d <= distance:
                nearest, distance = label, d
        return nearest

    def nearest_prediction(self, event):
        if self.image is None or not self.show_predictions.get():
            return None
        done = self.clicks.get(self.current, {})
        best, distance = None, 12
        for label, (u, v) in self.predictions.get(self.current, {}).items():
            d = np.linalg.norm(np.array([u, v])*self.scale + self.offset - [event.x, event.y])
            if label not in done and d <= distance:
                best, distance = label, d
        return best

    def no_point(self, _=None):
        if isinstance(self.root.focus_get(), (ttk.Combobox, ttk.Entry)):
            return
        self.point.set(NONE)
        self.filter()
        return "break"

    def press(self, event):
        self.canvas.focus_set()
        self.drag_origin = (event.x, event.y)
        self.drag_point = self.nearest(event)
        self.drag_prediction = False
        if self.drag_point is None and self.point.get() == NONE:
            self.drag_point = self.nearest_prediction(event)
            self.drag_prediction = self.drag_point is not None
        self.selection = self.drag_point
        if self.point.get() == NONE:
            self.update_status()
            self.schedule_draw()

    def move_point(self, event):
        pixel = self.pixel(event)
        if self.drag_point and pixel and self.drag_origin is not None:
            if np.linalg.norm(np.asarray(self.drag_origin) - [event.x, event.y]) >= 3:
                self.place(self.drag_point, pixel, autosave=False)

    def release(self, event):
        if self.drag_origin is None:
            return
        moved = np.linalg.norm(np.asarray(self.drag_origin) - [event.x, event.y]) >= 3
        pixel = self.pixel(event)
        if self.drag_point and moved:
            if pixel:
                self.place(self.drag_point, pixel, autosave=False)
            self.save()
        elif not moved and pixel and self.point.get() == NONE:
            if self.drag_prediction:
                self.place(self.drag_point, pixel)            # clicked on a grey cross: put that point here
            elif self.drag_point is None:
                self.add_menu(event, pixel)
        elif not moved and pixel:
            self.place(self.point.get(), pixel)
        self.drag_origin = self.drag_point = None

    def add_menu(self, event, pixel):
        """Menu of the points this photo does not have yet; predicted ones first, nearest first."""
        done = self.clicks.get(self.current, {})
        pred = self.predictions.get(self.current, {})
        missing = [p for p in point_labels() if p not in done]
        near = sorted((l for l in missing if l in pred), key=lambda l: np.hypot(*(np.asarray(pred[l]) - pixel)))[:15]
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Add point here:", state="disabled")
        for label in near:
            menu.add_command(label=f"{label}   (predicted)", command=lambda l=label: self.place(l, pixel))
        others = tk.Menu(menu, tearoff=0)
        for label in missing:
            if label not in near:
                others.add_command(label=label, command=lambda l=label: self.place(l, pixel))
        if near:
            menu.add_separator()
        menu.add_cascade(label="Other points", menu=others)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def place(self, label, pixel, autosave=True):
        photo = self.photos[self.current]
        self.clicks.setdefault(self.current, {})[label] = (photo.host_path, *pixel)
        self.selection = label
        self.update_status()
        self.schedule_draw()
        if autosave:
            self.save()

    def delete_at(self, event):
        self.drag_origin = self.drag_point = None
        self.delete(self.nearest(event))
        return "break"

    def delete(self, label):
        if label and label in self.clicks.get(self.current, {}):
            del self.clicks[self.current][label]
            self.selection = None
            self.update_status()
            self.schedule_draw()
            self.save()

    def keypress(self, event):
        if isinstance(event.widget, (ttk.Combobox, ttk.Entry)):
            return
        if event.keysym == "Delete":
            self.delete(self.selection if self.point.get() == NONE else (self.selection or self.point.get()))
        else:
            self.step(-1 if event.keysym in {"Left", "Prior", "BackSpace"} else 1)
        return "break"

    def save(self):
        try:
            save_clicks(OUTPUT, self.clicks)
        except OSError as error:
            messagebox.showerror("Could not save clicks", str(error))
            return False
        return True

    def close(self):
        if self.save():
            try:
                self.save_settings()
            except OSError as error:
                messagebox.showerror("Could not save view settings", str(error))
                return
            self.mouse.close(self.root)
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate the input catalog without opening the editor")
    args = parser.parse_args()
    photos, blocked = catalog()
    points = read_points()
    if args.check:
        known = sum(photo.camera is not None for photo in photos.values())
        clicks = read_clicks(OUTPUT if OUTPUT.is_file() else ORIGINAL, blocked)
        counts = Counter(label for markers in clicks.values() for label in markers)
        print(f"{len(photos)} photos ({known} calibrated), {len(blocked)} excluded filenames, "
              f"{len(points)} points, {sum(counts.values())} existing clicks")
        return
    root = tk.Tk()
    App(root, photos, blocked, points)
    root.mainloop()


if __name__ == "__main__":
    main()
