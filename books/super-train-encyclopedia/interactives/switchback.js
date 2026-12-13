import { Vector3 } from "@glenzli/markdown-book/three";
import {
  ballastSurface,
  bevelBox,
  box,
  cylinder,
  ease,
  ground,
  group,
  marker,
  railStrip,
  steel,
  surface,
  woodSleepers,
} from "./geometry.js";
import { carShell, railGauge, steelBogie } from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createSwitchback);
}

// One level reversing spur, with two curved approaches. s is horizontal
// distance along the chosen centerline, positive towards the buffer stop.
// Grade begins beyond the turnout. The two tracks share a level throat.
const radius = 54,
  half = railGauge / 2,
  stop = 10.5,
  start = -33;
function path(s, upper, offset = 0) {
  const side = upper ? -1 : 1;
  const run = Math.max(0, -s);
  const a = Math.min(run, 21) / radius;
  const tail = Math.max(0, run - 21);
  const x = Math.max(0, s) - radius * Math.sin(a) - tail * Math.cos(a);
  const z = side * (radius * (1 - Math.cos(a)) + tail * Math.sin(a));
  const hill = Math.max(0, run - 15);
  const rise = hill < 4 ? (hill * hill) / 8 : hill - 2;
  return new Vector3(
    x + side * offset * Math.sin(a),
    -side * rise * 0.13,
    z + offset * Math.cos(a),
  );
}

function track(scene) {
  const metal = surface(steel, { metalness: 0.63, roughness: 0.32 });
  const ties = woodSleepers(),
    bed = ballastSurface();
  const edge = surface(0x66788b),
    band = marker(0xffcf7a);
  const rail = (upper, off, a, b) =>
    railStrip(
      scene,
      metal,
      Array.from({ length: 110 }, (_, i) => {
        const v = path(a + ((b - a) * i) / 109, upper, off);
        return [v.x, v.z, 0.0375, v.y];
      }),
    );
  for (const edge of [-half, half]) rail(false, edge, 0, 20);
  for (const upper of [false, true]) {
    const sign = upper ? -1 : 1;
    rail(upper, sign * half, -42, 0);
    // Point tips move only while the complete car is on the spur.
    rail(upper, -sign * half, -42, -5.6);
  }
  const blade = (upper, p) => {
    const side = upper ? -1 : 1;
    return Array.from({ length: 21 }, (_, i) => {
      const t = i / 20;
      const gap = 0.051 + 0.15 * (upper ? 1 - p : p);
      const point = path(
        -5.6 * (1 - t),
        upper,
        -side * half + side * gap * t * t,
      );
      return [point.x, point.z, 0.0375 - 0.026 * t, 0.006];
    });
  };
  const points = [false, true].map((upper) =>
    railStrip(scene, band, blade(upper, 0)),
  );
  const link = box(scene, edge, 0.14, 0.08, 1.2, -0.43, -0.08);
  // One long sleeper crosses both sets of rails until the roadbeds separate.
  for (let i = -69; i <= 32; i++) {
    const s = i * 0.6;
    const shared = s >= -11.4;
    for (const upper of shared ? [false] : [true, false]) {
      const a = path(s, upper),
        dir = path(s + 0.05, upper).sub(path(s - 0.05, upper));
      const span = 2.47 + (shared ? 2 * a.z : 0);
      const base = group(scene, a.x, a.y, shared ? 0 : a.z);
      if (!shared)
        base.rotation.set(
          0,
          -Math.atan2(dir.z, dir.x),
          Math.atan2(dir.y, Math.hypot(dir.x, dir.z)),
          "YXZ",
        );
      box(base, bed, 0.64, 0.28, span + 0.28, 0, -0.32);
      box(base, ties, 0.227, 0.103, span, 0, -0.135);
      for (const side of [-1, 1])
        box(
          base,
          metal,
          0.17,
          0.025,
          0.183,
          0,
          -0.083,
          side * (span / 2 - 0.48),
        );
      if (!shared && i % 6 === 0) {
        const h = a.y + 4.11;
        box(scene, edge, 1.09, h, 1.69, a.x, a.y - 0.45 - h / 2, a.z);
        box(scene, metal, 1.44, 0.22, 2.57, a.x, a.y - 0.54, a.z);
      }
    }
  }
  box(scene, edge, 30.7, 4.05, 2.1, 4.3, -2.46);
  for (const side of [-1, 1])
    box(scene, edge, 0.24, 0.91, 0.18, 19.1, 0.405, side * half);
  bevelBox(scene, band, 0.196, 0.28, 2.17, 19.1, 0.84);
  let last;
  return (p) => {
    if (p === last) return;
    points.forEach((update, i) => update(blade(Boolean(i), p)));
    link.position.z = (p - 0.5) * 0.15;
    last = p;
  };
}

const station = (p) =>
  start + (stop - start) * (ease(p, 0, 0.385) - ease(p, 0.595, 1));
function createSwitchback(scene) {
  ground(scene, -4.57);
  const movePoints = track(scene);
  const body = group(scene);
  const shell = carShell(body, { length: 13.72, color: 0xb32927 });
  const red = surface(0xa61f1b, { roughness: 0.32 });
  const steelwork = surface(0x586575, { metalness: 0.38 });
  for (const side of [-1, 1]) {
    box(shell, red, 13.51, 0.33, 0.022, 0, 1.467, side * 1.472);
    bevelBox(shell, red, 0.159, 0.278, 2.74, side * 6.81, 3.46, 0, 0.059);
  }
  bevelBox(shell, steelwork, 5.91, 0.169, 1.91, 0, 3.79, 0, 0.055);
  for (let i = -11; i <= 11; i++)
    box(shell, red, 0.07, 0.043, 1.69, 0.24 * i, 3.89);
  const gold = marker(0xffbb32),
    blue = marker(0x48cbff);
  cylinder(body, steelwork, 1.03, 0.083, 5.36, 3.772);
  cylinder(body, gold, 0.868, 0.093, 5.36, 3.811);
  bevelBox(body, steelwork, 1.89, 0.071, 1.89, -5.36, 3.78);
  bevelBox(body, blue, 1.61, 0.084, 1.61, -5.36, 3.814);
  const trucks = [-1, 1].map(() => steelBogie(scene, 0));
  const arrows = Array.from({ length: 8 }, () => {
    const a = group(scene);
    for (const side of [-1, 1])
      box(a, blue, 0.77, 0.072, 0.156, 0, 0, side * 0.209).rotation.y =
        side * 0.68;
    return a;
  });
  const first = new Vector3(),
    second = new Vector3();
  return {
    title: "箱根的列车怎样折返上山",
    seconds: 12,
    stops: [0.23, 0.4, 0.57, 0.8],
    scale: 0.276,
    // Keep both ends and the buffer stop in frame during the reversal.
    fitAspect: 1.78,
    views: [
      { name: "山坡全景", target: [-11, 1, 0], from: [3.2, 33.8, 42.8] },
      {
        name: "跟拍",
        from: [3.02, 13.7, 14.02],
        follow: (p) => {
          const pt = path(station(p), p > 0.49);
          return [pt.x, pt.y + 1.94, pt.z];
        },
      },
      { name: "俯看", target: [-11, 0.8, 0], from: [0, 55.72, 0.01] },
    ],
    conditions:
      "以箱根登山电车为例，只画一次折返。坡度和道岔开度放大，车辆、线路和停车时长均为示意。圆点与方块用来认车的两端。",
    labels(p, c, v) {
      const labels = [
        ["蓝方块", body, -5.36, 3.88, 0, "bottom", -26],
        ["金圆点", body, 5.36, 3.88, 0, "top", 28],
      ];
      if (v !== 1)
        labels.push(
          ["上山路", scene, ...path(-30, true).toArray(), "top", -36],
          ["来路", scene, ...path(-30, false).toArray(), "bottom", 16],
        );
      if (p > 0.38 && p < 0.615 && v !== 1)
        labels.push(["道岔", scene, -1.1, 0.04, 0, "top", 0]);
      return labels;
    },
    draw(p) {
      const s = station(p),
        upper = p >= 0.5;
      movePoints(ease(p, 0.43, 0.55));
      // Solve for two pivot centers one rigid wheelbase apart in 3D.
      let d = 4.31;
      for (let i = 0; i < 4; i++) {
        first.copy(path(s - d, upper));
        second.copy(path(s + d, upper));
        d *= 8.62 / first.distanceTo(second);
      }
      const axis = second.clone().sub(first);
      body.position.lerpVectors(first, second, 0.5);
      body.rotation.set(
        0,
        -Math.atan2(axis.z, axis.x),
        Math.atan2(axis.y, Math.hypot(axis.x, axis.z)),
        "YXZ",
      );
      trucks.forEach(({ truck, roll }, i) => {
        const t = s + (i ? d : -d);
        const dir = path(t + 0.1, upper).sub(path(t - 0.1, upper));
        truck.position.copy(i ? second : first);
        truck.rotation.set(
          0,
          -Math.atan2(dir.z, dir.x),
          Math.atan2(dir.y, Math.hypot(dir.x, dir.z)),
          "YXZ",
        );
        roll(t - (i ? 4.31 : -4.31) - start);
      });
      arrows.forEach((a, i) => {
        const leave = p >= 0.55;
        const u = leave ? 1 - i * 5.2 : -32 + i * 5.2;
        a.visible = leave ? u < s - 7.5 : p < 0.385 && u > s + 7.5;
        const dir = path(u + 0.05, leave).sub(path(u - 0.05, leave));
        a.position.copy(path(u, leave));
        a.position.y += 0.135;
        a.rotation.y = (leave ? Math.PI : 0) - Math.atan2(dir.z, dir.x);
      });
    },
    caption(p) {
      if (p < 0.385) return "金圆点在前。等整辆车开过道岔，看看它在哪里停下。";
      if (p < 0.55) return "车停稳了。看看两端的记号，它们交换位置了吗？";
      if (p < 0.68) return "道岔接通了上山路。这一回，蓝方块在前。";
      return "车厢没有转身。刚才的车尾领着车，沿另一条坡道往上爬。";
    },
  };
}
