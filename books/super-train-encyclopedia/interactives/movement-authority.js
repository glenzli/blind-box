import { MeshBasicMaterial } from "@glenzli/markdown-book/three";
import { railGauge, steelBogie } from "./electric-car.js";
import {
  bevelBox,
  box,
  disc,
  enamel,
  glazing,
  ground,
  group,
  straightTrack,
  surface,
} from "./geometry.js";
import { streamlinedShell } from "./streamlined-shell.js";
import { mountMechanism } from "./viewport.js";

const release = 0.49;
const initialLimit = -11;
const startingNose = -16.5;
const parkingNose = initialLimit - 0.61;
const startingTail = -2.3;
const carLength = 19.5;

export function mount(context) {
  return mountMechanism(context, createDemo);
}

function leadTail(progress) {
  return startingTail + 19.2 * progress;
}

function rearNose(progress) {
  if (progress < 0.25) {
    const brake = 1 - (1 - progress / 0.25) ** 2;
    return startingNose + (parkingNose - startingNose) * brake;
  }
  const depart = Math.max(0, (progress - release) / (1 - release));
  return parkingNose + 14.0 * depart ** 1.72;
}

function createDemo(scene) {
  ground(scene);
  straightTrack(scene, 94, railGauge);
  const departing = group(scene);
  departing.rotation.y = Math.PI;
  const waiting = group(scene);
  const prior = makeMetroEnd(departing, true);
  const next = makeMetroEnd(waiting);

  const limit = group(scene);
  const amber = new MeshBasicMaterial({ color: 0xfad39d, toneMapped: false });
  const surfaceAmber = new MeshBasicMaterial({
    color: 0xfacb8d,
    opacity: 0.36,
    transparent: true,
    depthWrite: false,
    toneMapped: false,
  });
  const granted = new MeshBasicMaterial({
    color: 0x81d8f0,
    opacity: 0.83,
    transparent: true,
    depthWrite: false,
    toneMapped: false,
  });
  box(limit, surfaceAmber, 0.032, 1.24, 3.48, 0, 0.67, 0);
  box(limit, amber, 0.048, 0.045, 3.55, 0, 1.29, 0);
  for (const z of [-1.75, 1.75])
    box(limit, amber, 0.047, 1.29, 0.039, 0, 0.65, z);
  const permitted = box(scene, granted, 1, 0.015, 0.52, 0, 0.045, 1.21);

  return {
    title: "后车走到哪里，要看它收到的行车许可",
    seconds: 9.3,
    stops: [0.25, 0.47, 0.62],
    scale: 0.42,
    views: [
      {
        name: "看间隔",
        from: [4.8, 12.1, 23.6],
        follow: (p) => [(leadTail(p) + rearNose(p)) / 2, 1.25, 0],
      },
      {
        name: "俯看",
        from: [0.04, 29.7, 2.7],
        follow: (p) => [(leadTail(p) + rearNose(p)) / 2, 0.63, 0],
      },
    ],
    conditions:
      "借燕房线车辆外形展示两车追踪。以车载行车许可表示可行驶范围，只画相邻的端车和一个教学间隔；许可位置、更新时刻和制动曲线均为示意。",
    labels(p) {
      return [
        ["前车", departing, 8.3, 3.38, -0.2, "top", 34],
        ["后车", waiting, 8.3, 3.38, 0.25, "top", -28],
        [
          p < release ? "许可终点" : "新的许可终点",
          limit,
          0,
          1.29,
          1.45,
          "bottom",
          22,
        ],
      ];
    },
    draw(progress) {
      const front = leadTail(progress);
      const back = rearNose(progress);
      const end = progress >= release ? front - 7.8 : initialLimit;
      departing.position.x = front + carLength / 2;
      waiting.position.x = back - carLength / 2;
      for (const truck of prior) truck.roll(startingTail - front);
      for (const truck of next) truck.roll(back - startingNose);
      limit.position.x = end;
      permitted.position.x = (end + back) / 2;
      permitted.scale.x = end - back;
    },
    caption(progress) {
      if (progress < 0.25) return "前车继续开，后车在本次许可的终点前减速。";
      if (progress < release)
        return "后车停下等候。前车已经往前走，后车还要等新的行车许可。";
      return "收到新许可，终点往前移，后车才再次起步。两列车之间仍留着距离。";
    },
  };
}

function makeMetroEnd(car, tail = false) {
  const skin = surface(0xb5bec3, { metalness: 0.51, roughness: 0.37 });
  const roof = surface(0x9fa9af, { metalness: 0.42, roughness: 0.46 });
  const orange = enamel(0xce6627);
  const face = enamel(0x243139);
  const glass = glazing();
  glass.color.setHex(0x263b48);
  const light = surface(tail ? 0xc45045 : 0xf4efe4, {
    emissive: tail ? 0x9c2119 : 0xffe1b6,
    emissiveIntensity: 0.52,
  });
  const profile = [
    [-9.75, 1.4, 0.99, 3.78],
    [-7.9, 1.4, 0.99, 3.78],
    [7.9, 1.4, 0.99, 3.78],
    [9.25, 1.39, 1.02, 3.72],
    [9.61, 1.32, 1.08, 3.57],
    [9.75, 1.24, 1.18, 3.39],
  ];
  streamlinedShell(car, profile, skin, { exponent: 0.45, to: 9.36, caps: [0] });
  streamlinedShell(car, profile, face, {
    exponent: 0.45,
    from: 9.36,
    caps: [1],
  });
  bevelBox(car, glass, 0.035, 1.26, 2.18, 9.77, 2.64, 0, 0.012);
  bevelBox(car, orange, 0.031, 0.24, 2.29, 9.77, 1.48, 0, 0.012);
  bevelBox(car, face, 0.24, 0.46, 2.46, 9.53, 0.87, 0, 0.07);
  for (const side of [-1, 1]) {
    const z = side * 1.401;
    for (const x of [-6.87, -2.34, 2.18, 6.71]) {
      bevelBox(car, face, 1.41, 2.02, 0.032, x, 2.03, z, 0.014);
      for (const dx of [-0.34, 0.34]) {
        bevelBox(car, skin, 0.661, 1.988, 0.039, x + dx, 2.03, z, 0.014);
        bevelBox(
          car,
          glass,
          0.31,
          0.79,
          0.033,
          x + dx,
          2.47,
          z + side * 0.019,
          0.009,
        );
      }
    }
    for (const [x, width] of [
      [-8.59, 0.91],
      [-4.61, 2.73],
      [-0.09, 2.73],
      [4.44, 2.73],
      [8.52, 0.91],
    ]) {
      bevelBox(car, face, width, 0.95, 0.042, x, 2.51, z, 0.014);
      bevelBox(
        car,
        glass,
        width - 0.085,
        0.86,
        0.041,
        x,
        2.51,
        z + side * 0.011,
        0.013,
      );
    }
    box(car, orange, 18.89, 0.196, 0.022, -0.23, 1.53, z + side * 0.021);
    const beam = disc(car, light, 0.073, 0.024, 9.8, 1.52, side * 0.88);
    beam.rotation.set(0, 0, Math.PI / 2);
  }
  for (const x of [-5.2, 4.63]) {
    bevelBox(car, roof, 3.18, 0.25, 1.35, x, 3.84, 0, 0.082);
  }
  bevelBox(car, face, 5.1, 0.35, 1.75, -0.32, 0.81, 0, 0.042);
  return [-6.31, 6.31].map((x) => steelBogie(car, x, { wheelbase: 2.16 }));
}
