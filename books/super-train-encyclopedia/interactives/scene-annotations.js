import {
  ConeGeometry,
  Mesh,
  MeshBasicMaterial,
  TubeGeometry,
  Vector3,
} from "@glenzli/markdown-book/three";
import { group } from "./geometry.js";

export function movingTrace(
  parent,
  curve,
  { color, radius, arrowSize, opacity = 0.66, count = 4 },
) {
  const container = group(parent);
  const stroke = new MeshBasicMaterial({
    color,
    opacity,
    transparent: opacity < 1,
    toneMapped: false,
  });
  const marker = new MeshBasicMaterial({ color, toneMapped: false });
  container.add(
    new Mesh(new TubeGeometry(curve, 90, radius, 6, false), stroke),
  );
  const shape = new ConeGeometry(arrowSize, arrowSize * 2.7, 12);
  const arrows = Array.from({ length: count }, () => {
    const arrow = new Mesh(shape, marker);
    container.add(arrow);
    return arrow;
  });
  const up = new Vector3(0, 1, 0);
  const direction = new Vector3();
  return {
    container,
    advance(phase) {
      for (const [i, arrow] of arrows.entries()) {
        const t = (phase + (i + 0.35) / count) % 1;
        curve.getPointAt(t, arrow.position);
        curve.getTangentAt(t, direction);
        arrow.quaternion.setFromUnitVectors(up, direction);
      }
    },
  };
}
