import { Vector3 } from "@glenzli/markdown-book/three";

const svgNS = "http://www.w3.org/2000/svg";
function node(parent, name, attributes = {}) {
  const child = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attributes))
    child.setAttribute(key, value);
  parent.append(child);
  return child;
}

// Labels stay at reading size while the leader follows a local point on the
// moving part. Place them on the two margins, keeping their left-to-right order.
export function partLabels(stage, t) {
  const overlay = node(stage, "svg", { class: "labels", "aria-hidden": true });
  const point = new Vector3();
  const slots = [];
  function makeSlot() {
    const group = node(overlay, "g");
    const path = node(group, "path", { class: "leader" });
    const pin = node(group, "circle", { r: 3.3, class: "pin" });
    const tag = node(group, "g");
    const pad = node(tag, "rect", { rx: 5, height: 23, y: -11.5 });
    const text = node(tag, "text", { "text-anchor": "middle", y: "0.35em" });
    return { group, path, pin, tag, pad, text };
  }

  function layout(items, width, y, direction) {
    // The most important label comes first in the study's list. Omit a
    // secondary one if a particularly narrow or zoomed view has no room.
    let total = 11;
    const row = [];
    for (const item of items) {
      const space = item.width + 7;
      if (total + space > width) continue;
      total += space;
      row.push(item);
    }
    row.sort((a, b) => a.x - b.x);
    let edge = 9;
    for (const item of row) {
      item.cx = Math.max(edge + item.width / 2, item.x + item.offset);
      edge = item.cx + item.width / 2 + 7;
    }
    edge = width - 9;
    for (let i = row.length - 1; i >= 0; i--) {
      const item = row[i];
      const cx = Math.min(item.cx, edge - item.width / 2);
      edge = cx - item.width / 2 - 7;
      const shoulder =
        y + direction * Math.min(24, Math.abs(item.y - y) * 0.52);
      item.group.style.display = "";
      item.tag.setAttribute("transform", `translate(${cx} ${y})`);
      item.pin.setAttribute("cx", item.x);
      item.pin.setAttribute("cy", item.y);
      item.path.setAttribute(
        "d",
        `M${cx} ${y}V${shoulder}L${item.x} ${item.y}`,
      );
    }
  }

  return (camera, labels) => {
    const width = stage.clientWidth;
    const height = stage.clientHeight;
    const top = [],
      bottom = [];
    for (const item of slots) item.group.style.display = "none";
    if (!width || !height) return;
    const small = width < 420;
    for (const [
      i,
      [name, part, x, y, z, edge, shift = 0],
    ] of labels.entries()) {
      // Reserve even offscreen slots so the next frame can clear every group.
      const item = (slots[i] ??= makeSlot());
      point.set(x, y, z).applyMatrix4(part.matrixWorld).project(camera);
      if (
        Math.abs(point.z) >= 1 ||
        Math.abs(point.x) > 0.98 ||
        Math.abs(point.y) > 0.97
      )
        continue;
      item.x = ((1 + point.x) * width) / 2;
      item.y = ((1 - point.y) * height) / 2;
      item.offset = shift * Math.min(1, width / 570);
      const label = t(name);
      if (item.text.textContent !== label || item.small !== small) {
        item.group.style.display = "";
        item.text.textContent = label;
        item.small = small;
        item.width = Math.ceil(item.text.getComputedTextLength()) + 16;
        item.group.style.display = "none";
        item.pad.setAttribute("width", item.width);
        item.pad.setAttribute("x", -item.width / 2);
      }
      const above = edge ? edge === "top" : item.y < height * 0.5;
      (above ? top : bottom).push(item);
    }
    layout(top, width, 22, 1);
    layout(bottom, width, height - 22, -1);
  };
}
