import json, os, sys
d = os.path.dirname(os.path.abspath(__file__))
t = open(f"{d}/template.html").read()
fill = json.load(open(f"{d}/fill.json")) if os.path.exists(f"{d}/fill.json") else {}
pc = open(f"{d}/partc.html").read().replace("__VROWS__", open(f"{d}/vrows.html").read() if os.path.exists(f"{d}/vrows.html") else "")
pc = pc.replace("__VPROWS__", open(f"{d}/vprows.html").read() if os.path.exists(f"{d}/vprows.html") else "")
for k_, v_ in fill.items():
    pc = pc.replace(k_, v_)
js = open(f"{d}/partc.js").read().replace("__TDATA__", open(f"{d}/tdata.json").read())
anchor = '<section class="band" id="next">'
assert anchor in t and "charts();table();view();aview();" in t
t = t.replace(anchor, pc + "\n" + anchor, 1)
t = t.replace("charts();table();view();aview();", "charts();table();view();aview();\n" + js, 1)
t = t.replace('<a href="#next">Status and next steps</a>', '<a href="#partC">Part C · Diffusion Twigs</a><a href="#next">Status and next steps</a>', 1)
t = t.replace("__DATA__", open(f"{d}/data.json").read()).replace("__IDATA__", open(f"{d}/idata.json").read())
open(f"{d}/index.html", "w").write(t)
print("ok", len(t))
