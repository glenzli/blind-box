import { Vector3 } from "@glenzli/markdown-book/three";
import {
  bevelBox,
  studs,
  rim,
  pipeThrough,
  tau,
  box,
  connect,
  cylinder,
  disc,
  enamel,
  glazing,
  group,
  rubber,
  steel,
  surface,
} from "./geometry.js";

export const railGauge = 1.435 + 0.075;
export const carLength = 19.8;
export const mainPivots = [-6.25, 6.25];
export const roofHeight = 3.73;
export const wheelRadius = 0.43;

export function carShell(
  parent,
  { length = carLength, color = 0x154c82, bottom = 1.06 } = {},
) {
  const width = 2.91;
  const top = bottom + 2.67;
  const body = group(parent);
  const metal = surface(0xa5b1b8, { metalness: 0.39, roughness: 0.4 });
  const skin = enamel(0xc8d3de);
  const stripe = enamel(color);
  const dark = surface(0x353e46);
  const glass = glazing();
  const lamp = surface(0xffebb8, {
    emissive: 0xf5cb89,
    emissiveIntensity: 0.24,
  });
  bevelBox(body, skin, length, 2.4, width, 0, bottom + 1.2, 0, 0.128);
  bevelBox(
    body,
    skin,
    length - 0.2,
    0.29,
    width - 0.1,
    0,
    top - 0.145,
    0,
    0.069,
  );
  bevelBox(body, dark, length - 0.46, 0.193, width - 0.12, 0, bottom - 0.09);
  // Rounded corner posts, cab mask, recessed lights and the working doors.
  const edge = surface(0x24313e, { metalness: 0.53, roughness: 0.32 });
  const highlight = enamel(0xe5a14a);
  for (const end of [-1, 1]) {
    const x = end * (length / 2 + 0.012);
    bevelBox(body, dark, 0.083, 1.21, width * 0.81, x, bottom + 1.51, 0, 0.016);
    box(
      body,
      glass,
      0.061,
      0.963,
      width * 0.751,
      x + end * 0.04,
      bottom + 1.59,
    );
    const mask = group(body, x, bottom, 0);
    if (end < 0) mask.rotation.y = Math.PI;
    bevelBox(mask, stripe, 0.072, 0.51, 2.74, 0.018, 0.5, 0, 0.032);
    bevelBox(mask, edge, 0.065, 0.207, 2.49, 0.008, 0.169);
    box(mask, metal, 0.028, 1.01, 0.04, 0.083, 1.58);
    bevelBox(mask, edge, 0.071, 0.185, 1.1, 0.019, 2.213);
    for (const side of [-1, 1]) {
      bevelBox(mask, edge, 0.081, 0.249, 0.501, 0.042, 0.535, side * 0.933);
      const wiper = box(
        mask,
        dark,
        0.015,
        0.573,
        0.024,
        0.084,
        1.4,
        side * 0.502,
      );
      wiper.rotation.x = -0.65;
      box(mask, highlight, 0.035, 0.08, 0.118, 0.086, 0.54, side * 0.824);
      bevelBox(mask, metal, 0.132, 0.086, 0.397, 0, -0.162, side * 0.988);
    }
    for (const z of [-1.01, 1.01]) {
      const light = cylinder(
        body,
        lamp,
        0.083,
        0.032,
        x + end * 0.087,
        bottom + 0.53,
        z,
      );
      light.rotation.z = Math.PI / 2;
    }
    const z = end * (width / 2 + 0.012);
    box(body, stripe, length - 0.295, 0.156, 0.02, 0, bottom + 0.64, z);
    box(body, highlight, length - 0.32, 0.038, 0.024, 0, bottom + 0.777, z);
    box(body, stripe, length - 0.29, 0.082, 0.024, 0, bottom + 2.226, z);
    box(body, metal, length - 0.25, 0.066, 0.034, 0, bottom + 0.106, z);
    const panel = group(body, 0, bottom, z);
    if (end < 0) panel.rotation.y = Math.PI;
    const step = length > 16 ? 1.85 : 1.32;
    const count = Math.floor((length * 0.7 - 1.68) / step);
    const windows = Array.from({ length: count }, (_, i) => [
      (i - (count - 1) / 2) * step,
      step * 0.77,
    ]);
    for (const side of [-1, 1])
      windows.push([
        side * length * 0.436,
        Math.max(0.35, length * 0.12 - 0.65),
      ]);
    for (const [x, w] of windows) {
      bevelBox(panel, dark, w, 0.958, 0.059, x, 1.49, 0, 0.028);
      bevelBox(panel, glass, w - 0.082, 0.858, 0.039, x, 1.495, 0.027);
      box(panel, metal, w - 0.12, 0.012, 0.013, x, 1.785, 0.049);
    }
    for (const x of [-length * 0.35, length * 0.35]) {
      const w = Math.min(1.32, length * 0.135);
      bevelBox(panel, dark, w + 0.045, 2.021, 0.05, x, 1.105, 0.013);
      for (const d of [-1, 1]) {
        const dx = x + d * w * 0.25;
        bevelBox(panel, stripe, w / 2 - 0.021, 1.959, 0.039, dx, 1.105, 0.039);
        bevelBox(panel, glass, w * 0.328, 0.779, 0.022, dx, 1.5, 0.066);
        box(panel, metal, 0.034, 0.22, 0.025, x + d * 0.071, 0.932, 0.071);
      }
      box(panel, metal, w + 0.1, 0.067, 0.143, x, 0.088, 0.035);
    }
    if (length > 13) {
      for (const x of [-2.74, -0.63, 1.28, 3.11]) {
        bevelBox(
          body,
          edge,
          1.52,
          0.449,
          0.422,
          x,
          bottom - 0.386,
          end * 0.918,
        );
        for (let j = 0; j < 5; j++)
          box(
            body,
            metal,
            1.25,
            0.025,
            0.016,
            x,
            bottom - 0.23 - 0.06 * j,
            end * 1.134,
          );
      }
    }
  }
  return body;
}

export function steelBogie(
  parent,
  pivot,
  { gauge = railGauge, wheelbase = 2.04 } = {},
) {
  const truck = group(parent, pivot);
  const tire = surface(rubber);
  const metal = surface(steel, { metalness: 0.56, roughness: 0.38 });
  const hub = surface(0x677780, { metalness: 0.43 });
  bevelBox(truck, hub, wheelbase + 0.54, 0.141, gauge - 0.25, 0, 0.804);
  const polished = surface(0xb5c4ca, { metalness: 0.72, roughness: 0.24 });
  const spring = surface(0xb98b4f, { metalness: 0.47, roughness: 0.38 });
  for (const side of [-1, 1]) {
    const z = side * (gauge / 2 + 0.149);
    bevelBox(truck, hub, wheelbase + 0.47, 0.149, 0.167, 0, 0.702, z);
    bevelBox(truck, tire, 0.79, 0.279, 0.166, 0, 0.62, z);
    for (const dx of [-0.24, 0.24]) {
      pipeThrough(
        truck,
        spring,
        0.015,
        Array.from({ length: 57 }, (_, i) => {
          const a = (tau * i) / 14;
          return [
            dx + 0.082 * Math.cos(a),
            0.478 + i * 0.004,
            z + side * (0.084 + 0.082 * Math.sin(a)),
          ];
        }),
      );
    }
  }
  cylinder(truck, metal, 0.266, 0.192, 0, 0.94);
  const wheels = [];
  for (const x of [-wheelbase / 2, wheelbase / 2]) {
    disc(truck, metal, 0.069, gauge, x, wheelRadius, 0);
    for (const z of [-gauge / 2, gauge / 2]) {
      const wheel = group(truck, x, wheelRadius, z);
      disc(wheel, tire, wheelRadius, 0.145, 0, 0, 0);
      disc(wheel, metal, 0.345, 0.161, 0, 0, 0);
      disc(wheel, hub, 0.125, 0.175, 0, 0, 0);
      bevelBox(truck, hub, 0.247, 0.29, 0.24, x, 0.6, z * 0.92);
      cylinder(truck, metal, 0.096, 0.214, x, 0.712, z * 0.94);
      const side = Math.sign(z);
      rim(wheel, polished, wheelRadius - 0.027, 0.018, side * 0.069);
      studs(wheel, polished, 0.221, side * 0.103, 7, 0.021);
      disc(wheel, polished, 0.273, 0.019, 0, 0, side * 0.084);
      disc(wheel, hub, 0.211, 0.022, 0, 0, side * 0.085);
      box(wheel, spring, 0.036, 0.124, 0.021, 0, 0.325, side * 0.094);
      bevelBox(truck, hub, 0.278, 0.258, 0.142, x, 0.496, z + side * 0.154);
      disc(truck, tire, 0.114, 0.073, x, wheelRadius, z + side * 0.224);
      disc(truck, polished, 0.077, 0.08, x, wheelRadius, z + side * 0.228);
      wheels.push(wheel);
    }
  }
  return {
    truck,
    roll(distance) {
      for (const wheel of wheels) wheel.rotation.z = -distance / wheelRadius;
    },
  };
}

export function coupler(parent, x, y) {
  const joint = group(parent, x, y, 0);
  const metal = surface(0x4e5c62, { metalness: 0.58, roughness: 0.42 });
  const dark = surface(0x2a3036);
  const face = group(joint);
  if (x < 0) face.rotation.y = Math.PI;
  const brass = surface(0xd29243, { metalness: 0.47, roughness: 0.35 });
  bevelBox(face, dark, 0.45, 0.19, 0.186, -0.134);
  bevelBox(face, metal, 0.31, 0.126, 0.14, 0.135);
  for (const dx of [-0.08, 0.046, 0.097])
    bevelBox(face, brass, 0.031, 0.215, 0.192, dx);
  bevelBox(face, metal, 0.173, 0.212, 0.345, 0.216);
  bevelBox(face, dark, 0.169, 0.178, 0.145, 0.339, 0, 0.086);
  cylinder(face, brass, 0.065, 0.247, 0.288, 0, 0.091);
  for (const side of [-1, 1])
    disc(face, brass, 0.029, 0.028, 0.211, 0, side * 0.176);
  return joint;
}

export function pantograph(parent, x) {
  const mechanism = group(parent, x);
  const metal = surface(0x697c86, { metalness: 0.56, roughness: 0.35 });
  const insulator = surface(0x6c4a32, { roughness: 0.59 });
  const shoe = surface(0x353a40, { roughness: 0.38 });
  const lower = 0.95;
  const upper = 1.12;
  const baseY = 0.15;
  const topX = -0.04;
  bevelBox(mechanism, metal, 1.56, 0.084, 0.97, 0, 0.07);
  for (const z of [-0.36, 0.36]) {
    cylinder(mechanism, insulator, 0.094, 0.188, -0.345, 0.087, z);
    for (const y of [0.041, 0.091, 0.143])
      cylinder(mechanism, insulator, 0.124, 0.022, -0.345, y, z);
  }
  const baseRod = cylinder(mechanism, metal, 0.064, 0.74, 0, baseY, 0);
  baseRod.rotation.x = Math.PI / 2;
  const upperArms = [];
  const lowerArms = [];
  for (const z of [-0.36, 0.36]) {
    const arm = cylinder(mechanism, metal, 0.044, 1);
    const arm2 = cylinder(mechanism, metal, 0.031, 1);
    lowerArms.push({ arm, z });
    upperArms.push({ arm: arm2, z: z * 0.88 });
  }
  const elbowBar = cylinder(mechanism, metal, 0.052, 0.83);
  elbowBar.rotation.x = Math.PI / 2;
  const head = group(mechanism, topX);
  bevelBox(head, shoe, 0.186, 0.047, 1.71, 0, 0);
  box(head, metal, 0.076, 0.032, 1.46, 0, -0.03);
  for (const side of [-1, 1]) {
    pipeThrough(head, metal, 0.021, [
      [0, 0, side * 0.73],
      [0, -0.018, side * 0.87],
      [0, -0.14, side * 1.018],
    ]);
    disc(mechanism, shoe, 0.084, 0.051, 0, baseY, side * 0.39);
  }
  const trim = surface(0xcc8538, { metalness: 0.3 });
  const pivot = group(mechanism);
  for (const side of [-1, 1])
    disc(pivot, trim, 0.069, 0.053, 0, 0, side * 0.405);
  const a = new Vector3();
  const b = new Vector3();

  return {
    mechanism,
    head,
    pose(angle) {
      const ex = Math.cos(angle) * lower;
      const ey = Math.sin(angle) * lower + baseY;
      const topY = ey + Math.sqrt(upper ** 2 - (ex - topX) ** 2);
      for (const { arm, z } of lowerArms)
        connect(arm, a.set(0, baseY, z), b.set(ex, ey, z));
      for (const { arm, z } of upperArms)
        connect(arm, a.set(ex, ey, z), b.set(topX, topY - 0.031, z));
      elbowBar.position.set(ex, ey, 0);
      pivot.position.copy(elbowBar.position);
      head.position.y = topY;
      return topY + 0.024;
    },
  };
}
