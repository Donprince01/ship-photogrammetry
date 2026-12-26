import sys
# side <y> : vertical lines at x=54..62 (0.5 m), horizontals at z levels, on plane y ; front <x> : lines at y=-4..4 on plane x
kind, c = sys.argv[1], float(sys.argv[2]); what = sys.argv[3]
zs = (22.88, 23.5, 24.0, 24.5, 25.0, 25.66)
if kind == "side":
    xs = [54 + 0.5 * i for i in range(19)]
    if what == "poly":
        P = [f"{x},{c},22.88;{x},{c},25.66" for x in xs] + [f"53.5,{c},{z};63,{c},{z}" for z in zs]
        print("|".join(P))
    else:
        print(";".join(f"{x:g}={x},{c},22.88" for x in xs if x == int(x)))
else:
    ys = [-4 + 0.5 * i for i in range(17)]
    if what == "poly":
        P = [f"{c},{y},22.88;{c},{y},25.66" for y in ys] + [f"{c},-4.5,{z};{c},4.5,{z}" for z in zs]
        print("|".join(P))
    else:
        print(";".join(f"{y:g}={c},{y},22.88" for y in ys if y == int(y)))
