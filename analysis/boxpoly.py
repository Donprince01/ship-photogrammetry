import sys
def box(x0, x1, y0, y1, z0, z1):
    c = lambda x, y, z: f"{x},{y},{z}"
    return "|".join([";".join([c(x0, y0, z), c(x1, y0, z), c(x1, y1, z), c(x0, y1, z), c(x0, y0, z)]) for z in (z0, z1)] +
                    [";".join([c(x, y, z0), c(x, y, z1)]) for x in (x0, x1) for y in (y0, y1)])
out = []
for a in sys.argv[1:]:
    out.append(box(*map(float, a.split(","))))
print("|".join(out))
