import {
  ExtrudeGeometry,
  Mesh,
  Shape,
  TorusGeometry,
} from "@glenzli/markdown-book/three";
import {
  cylinder,
  marker,
  ease,
  ballastSurface,
  bevelBox,
  box,
  ground,
  group,
  railStrip,
  steel,
  surface,
  woodSleepers,
} from "./geometry.js";
import { carShell, steelBogie } from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createFunicular);
}

const grade = Math.atan(0.38);
const halfGauge = 0.75;
const merge = 16.58;
const full = 4.95;

function route(x) {
  const r = Math.max(0, Math.min(1, (Math.abs(x) - full) / (merge - full)));
  return 1.93 * (1 - r * r * (3 - 2 * r));
}

function samples(start, end, f) {
  const n = Math.ceil((end - start) * 4);
  return Array.from({ length: n + 1 }, (_, i) =>
    f(start + ((end - start) * i) / n),
  );
}

function railPair(parent, material, start, end, side) {
  for (const offset of [-halfGauge, halfGauge]) {
    railStrip(
      parent,
      material,
      samples(start, end, (x) => [x, side * route(x) + offset]),
    );
  }
}

function createFunicular(scene) {
  ground(scene, -8.1);
  const incline = group(scene);
  incline.rotation.z = grade;
  const earth = surface(0x56605c, { roughness: 0.94 });
  const slate = ballastSurface();
  const timber = woodSleepers();
  const metal = surface(steel, { roughness: 0.36, metalness: 0.56 });
  const cable = marker(0xeabb65);
  for (let x = -19.9; x <= 19.9; x += 0.58) {
    const width = 2 * route(x) + 2.37;
    box(incline, slate, 0.599, 0.21, width + 0.27, x, -0.27);
    bevelBox(incline, timber, 0.193, 0.124, width, x, -0.143, 0, 0.021);
  }
  const hillside = new Shape();
  const endX = 20 * Math.cos(grade);
  const rise = 20 * Math.sin(grade);
  hillside.moveTo(-endX, -8.1);
  hillside.lineTo(endX, -8.1);
  hillside.lineTo(endX, rise - 0.36);
  hillside.lineTo(-endX, -rise - 0.36);
  hillside.closePath();
  const cutSlope = new Mesh(
    new ExtrudeGeometry(hillside, {
      depth: 6.62,
      bevelEnabled: false,
    }),
    earth,
  );
  cutSlope.position.z = -3.31;
  cutSlope.castShadow = true;
  cutSlope.receiveShadow = true;
  scene.add(cutSlope);
  railPair(incline, metal, -20.1, -merge, 0);
  railPair(incline, metal, merge, 20.1, 0);
  for (const side of [-1, 1]) {
    railPair(incline, metal, -merge, merge, side);
    const rope = group(incline, 0, 0.04);
    railStrip(
      rope,
      cable,
      samples(-19.95, 19.95, (x) => [
        x,
        side * (route(x) + 0.32),
        0.025,
        -0.022,
      ]),
    );
  }
  const sheave = new Mesh(
    new TorusGeometry(0.32, 0.026, 8, 48, Math.PI),
    cable,
  );
  sheave.rotation.set(Math.PI / 2, 0, -Math.PI / 2);
  sheave.position.set(19.95, 0.009, 0);
  incline.add(sheave);
  cylinder(incline, metal, 0.31, 0.089, 19.95, 0, 0);
  const bogies = [];
  const cars = [0xab4938, 0x3b6f82].map((paint) => {
    const car = group(incline);
    carShell(car, { length: 9.85, color: paint });
    const band = surface(paint);
    for (const side of [-1, 1]) {
      bevelBox(car, band, 9.62, 0.404, 0.072, 0, 1.414, side * 1.459);
      bevelBox(car, band, 9.75, 0.242, 2.89, 0, 3.719);
      bevelBox(car, band, 0.08, 0.356, 2.659, 4.93 * side, 1.524);
    }
    bogies.push([-3.02, 3.02].map((x) => steelBogie(car, x)));
    bevelBox(car, metal, 0.72, 0.287, 0.221, 3.42, 0.136);
    return car;
  });

  // A rigid car spans a chord. Fit the pivot separation on each branch,
  // then turn each bogie along its own local tangent.
  function followBranch(i, x) {
    const side = i === 0 ? 1 : -1;
    const car = cars[i];
    let dx = 3.02;
    for (let n = 0; n < 6; n++) {
      const dz = 0.5 * (route(x + dx) - route(x - dx));
      dx = Math.sqrt(3.02 ** 2 - dz ** 2);
    }
    const front = route(x + dx) * side,
      back = route(x - dx) * side;
    car.position.set(x, 0, (front + back) / 2);
    car.rotation.y = -Math.atan2(front - back, 2 * dx);
    for (const { truck } of bogies[i]) {
      const u = x + Math.sign(truck.position.x) * dx;
      const slope = (route(u + 0.01) - route(u - 0.01)) / 0.02;
      truck.rotation.y = -Math.atan(side * slope) - car.rotation.y;
    }
  }
  const pulse = [-1, 1].map((side) =>
    Array.from({ length: 11 }, () => {
      const arrow = group(incline);
      for (const d of [-1, 1])
        box(arrow, cable, 0.36, 0.05, 0.084, 0, 0, d * 0.091).rotation.y =
          d * 0.52;
      return arrow;
    }),
  );
  return {
    title: "为什么两辆缆车会在中间会车",
    seconds: 8,
    stops: [0.28, 0.5, 0.72],
    scale: 0.34,
    views: [
      {
        name: "整段坡道",
        target: [0, 0.25, 0],
        from: [1.6, 35, 25],
        dolly: (p) => 1 - 0.29 * ease(p, 0.14, 0.46) * ease(1 - p, 0.14, 0.46),
      },
      {
        name: "会车段",
        target: [0, 0.36, 0],
        from: [0.17, 33.8, 4.8],
        dolly: (p) => 1.32 - 0.42 * ease(p, 0.1, 0.5) * ease(1 - p, 0.1, 0.5),
      },
    ],
    conditions:
      "以等长的对称支路展示缆索连接与会车。两车位移相等、方向相反，会车段轨道简化。",
    labels(p) {
      return [
        ["上山", cars[0], 0, 3.82, 0.4, "bottom", -31],
        ["下山", cars[1], 0, 3.82, -0.32, "top", 33],
      ];
    },
    draw(p) {
      const first = -14.9 + 29.8 * p;
      for (const i of cars.keys()) {
        const sign = i === 0 ? 1 : -1;
        const x = first * sign;
        followBranch(i, x);
        for (const [j, arrow] of pulse[i].entries()) {
          const a = (((3.6 * j + first + 19.8) % 39.6) - 19.8) * sign;
          arrow.position.set(a, 0.095, sign * (route(a) + 0.32));
          arrow.rotation.y =
            (i ? Math.PI : 0) -
            Math.atan((sign * (route(a + 0.01) - route(a - 0.01))) / 0.02);
        }
        for (const bogie of bogies[i]) bogie.roll(29.8 * p * sign);
      }
    },
    caption(p) {
      return Math.abs(p - 0.5) < 0.19
        ? "两车在中段分走两条轨道，从彼此身边通过。"
        : "两辆车沿同一套缆索运动，一辆上山时，另一辆下山。";
    },
  };
}
