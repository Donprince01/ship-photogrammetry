import sys, json, shutil, hashlib
from pathlib import Path
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
import points_tool as T
S = Path("C:/Projects/Turva-Photogrammetry/scratch")
real = T.SETTINGS
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
before = {p: md5(p) for p in (real, T.OUTPUT)}
tmp = S / "settings_test.json"; shutil.copyfile(real, tmp); T.SETTINGS = tmp
photos, blocked = T.catalog(); points = T.read_points()
root = T.tk.Tk(); root.withdraw()
app = T.App(root, photos, blocked, points)
root.update()
k = app.current
print("first photo:", k, "remarks:", app.image_remarks.get(k))
print("buttons:", app.deck_counts.get(), [v.get() for v in app.deck_vars.values()])
app.deck_vars["Bow deck"].set(True); app.toggle_deck("Bow deck")           # like a click on the check button
app.toggle_deck("Top deck", flip=True)                                      # like F7
print("after Bow + Top:", app.image_remarks.get(k), app.deck_counts.get())
print("list row:", app.listbox.get(app.visible.index(k)))
print("groups:", [g for g in app.group_box["values"] if "deck" in g])
saved = json.load(open(tmp, encoding="utf-8"))["image_remarks"].get(k)
print("saved in temp settings:", saved)
app.toggle_deck("Bow deck", flip=True)
print("after F5 again:", app.image_remarks.get(k), [v.get() for v in app.deck_vars.values()])
app.step(1); root.update(); k2 = app.current
print("next photo:", k2, [v.get() for v in app.deck_vars.values()])
app.step(-1); root.update()
print("back:", app.current == k, [v.get() for v in app.deck_vars.values()])
app.group.set("Photos · Top deck"); app.group_changed(); root.update()
print("group 'Top deck' shows:", app.visible)
app.toggle_deck("Top deck", flip=True)
print("cleared:", app.image_remarks.get(k), app.deck_counts.get())
app.mouse.close(root); root.destroy()
print("real files unchanged:", all(md5(p) == h for p, h in before.items()))
