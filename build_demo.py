"""Assemble a portable browser build from the local model and demo geometry."""
import base64
import json
from pathlib import Path
from safetensors.numpy import load_file


def build(root):
    web = root / "web"
    data = json.loads((web / "geometry.json").read_text())
    data["grasps"] = json.loads((web / "grasps.json").read_text())
    for side, folder in [("right", root), ("left", root / "left")]:
        weights = load_file(str(folder / "model.safetensors"))
        data[side] = {name: base64.b64encode(x.astype("<f4").tobytes()).decode()
                      for name, x in weights.items()}
    html = (web / "page.html").read_text(encoding="utf-8-sig")
    html = html.replace("/*SOLVER*/", (web / "surface.js").read_text(encoding="utf8"))
    html = html.replace("/*ASSETS*/", json.dumps(data, separators=(",", ":")))
    for path in (root / "NOTICE.md", root / "notices/ARDY-LICENSE"):
        html += "\n<!--\n" + path.read_text(encoding="utf8").replace("--", "- -") + "\n-->\n"
    (root / "ARDY.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)
