import {
  BufferAttribute,
  BufferGeometry,
  Mesh,
} from "@glenzli/markdown-book/three";

/** Each section is [x, half width, underside height, roof height] in meters. */
export function sectionAt(outline, x) {
  const first = outline[0];
  if (x <= first[0]) return first;
  for (let i = 1; i < outline.length; i++) {
    const after = outline[i];
    if (x <= after[0]) {
      const before = outline[i - 1];
      const t = (x - before[0]) / (after[0] - before[0]);
      return before.map((value, index) => value + t * (after[index] - value));
    }
  }
  return outline.at(-1);
}

export function streamlinedShell(
  parent,
  outline,
  finish,
  {
    from = outline[0][0],
    to = outline.at(-1)[0],
    angles = [-Math.PI, Math.PI],
    exponent = 0.76,
    offset = 0,
    caps = [],
  } = {},
) {
  // Include the authored section stations so a livery patch traces the same skin.
  const stations = [
    from,
    ...outline.map(([x]) => x).filter((x) => x > from && x < to),
    to,
  ];
  const cols = Math.ceil((angles[1] - angles[0]) * 12);
  const stride = cols + 1;
  const xyz = [];
  const indices = [];
  for (const x of stations) {
    const [, width, bottom, top] = sectionAt(outline, x);
    for (let col = 0; col <= cols; col++) {
      const angle = angles[0] + ((angles[1] - angles[0]) * col) / cols;
      const breadth = Math.sin(angle);
      const height = Math.cos(angle);
      xyz.push(
        x,
        (bottom + top) / 2 +
          ((top - bottom) / 2 + offset) *
            Math.sign(height) *
            Math.abs(height) ** exponent,
        (width + offset) * Math.sign(breadth) * Math.abs(breadth) ** exponent,
      );
    }
  }
  for (let row = 0; row < stations.length - 1; row++) {
    for (let col = 0; col < cols; col++) {
      const a = row * stride + col;
      const b = a + stride;
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  for (const end of caps) {
    const first = end === 0;
    const x = first ? from : to;
    const [, , bottom, top] = sectionAt(outline, x);
    const center = xyz.length / 3;
    xyz.push(x, (bottom + top) / 2, 0);
    const row = first ? 0 : (stations.length - 1) * stride;
    for (let col = 0; col < cols; col++) {
      const i = row + col;
      if (first) indices.push(center, i + 1, i);
      else indices.push(center, i, i + 1);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute(
    "position",
    new BufferAttribute(new Float32Array(xyz), 3),
  );
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new Mesh(geometry, finish);
  mesh.castShadow = offset === 0;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}
