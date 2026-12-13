import {
  amber,
  ease,
  marker,
  ballastSurface,
  bevelBox,
  box,
  disc,
  enamel,
  glazing,
  ground,
  group,
  ivory,
  railStrip,
  rubber,
  scatterBallast,
  steel,
  surface,
  teal,
  woodSleepers,
} from "./geometry.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createTurnout);
}

// Distances in metres. The parallel rail-head centres allow for a 1.435 m gauge.
const halfGauge = (1.435 + 0.074) / 2;
const toe = -6.9;
const heel = 0.45;
const radius = 86;
const leftEnd = -16;
const rightEnd = 29.1;
const waitingX = -11.6;

function branch(x, offset = 0) {
  const u = Math.max(0, x - toe);
  const slope = u / radius;
  const normal = Math.hypot(1, slope);
  return [
    x - (offset * slope) / normal,
    (u * u) / (2 * radius) + offset / normal,
  ];
}

function samples(start, end, point) {
  const segments = Math.max(2, Math.ceil((end - start) * 4));
  return Array.from({ length: segments + 1 }, (_, i) =>
    point(start + ((end - start) * i) / segments),
  );
}

function buildTrack(scene, track, gold) {
  const ties = woodSleepers();
  const ballast = ballastSurface();
  const poses = [];
  for (let x = leftEnd + 0.28; x < rightEnd; x += 0.59) {
    const near = branch(x, halfGauge)[1];
    const width = near + halfGauge + 0.77;
    const middle = (near - halfGauge) / 2;
    box(scene, ballast, 0.608, 0.165, width + 0.32, x, -0.258, middle);
    bevelBox(scene, ties, 0.22, 0.12, width, x, -0.15, middle, 0.019);
    for (const z of [-halfGauge, near]) {
      box(scene, track, 0.15, 0.028, 0.2, x, -0.078, z);
    }
    poses.push([x, middle, 0, width + 0.17]);
  }
  scatterBallast(scene, poses);

  let lo = heel;
  let hi = rightEnd;
  for (let i = 0; i < 22; i++) {
    const middle = (lo + hi) / 2;
    if (branch(middle, -halfGauge)[1] < halfGauge) lo = middle;
    else hi = middle;
  }
  const crossing = (lo + hi) / 2;
  const crossingX = branch(crossing, -halfGauge)[0];
  railStrip(scene, track, [
    [leftEnd, -halfGauge],
    [rightEnd, -halfGauge],
  ]);
  railStrip(
    scene,
    track,
    samples(leftEnd, rightEnd, (x) => branch(x, halfGauge)),
  );
  railStrip(scene, track, [
    [heel, halfGauge],
    [crossingX - 0.23, halfGauge],
  ]);
  railStrip(scene, track, [
    [crossingX + 0.17, halfGauge],
    [rightEnd, halfGauge],
  ]);
  railStrip(
    scene,
    track,
    samples(heel, crossing - 0.21, (x) => branch(x, -halfGauge)),
  );
  railStrip(
    scene,
    track,
    samples(crossing + 0.17, rightEnd - 0.45, (x) => branch(x, -halfGauge)),
  );
  // The two approaches converge at the steel crossing nose.
  railStrip(scene, track, [
    [crossingX + 0.11, halfGauge, 0.012],
    [crossingX + 0.31, halfGauge, 0.04],
    [crossingX + 0.86, halfGauge, 0.04],
  ]);
  railStrip(scene, track, [
    [crossingX - 1.08, -halfGauge + 0.16, 0.021],
    [crossingX - 0.72, -halfGauge + 0.105, 0.027],
    [crossingX + 0.72, -halfGauge + 0.105, 0.027],
    [crossingX + 1.08, -halfGauge + 0.16, 0.021],
  ]);
  box(scene, track, 1.14, 0.057, 0.53, crossingX, -0.115, halfGauge);

  function blade(side, position) {
    return samples(toe, heel, (x) => {
      const along = (x - toe) / (heel - toe);
      const throwAt = (1 - along) ** 1.65;
      const width = 0.012 + along * 0.025;
      if (side > 0)
        return [x, halfGauge - (0.051 + 0.11 * position) * throwAt, width];
      const [railX, z] = branch(x, -halfGauge);
      return [railX, z + (0.051 + 0.11 * (1 - position)) * throwAt, width];
    });
  }
  const steadyPoint = railStrip(scene, gold, blade(1, 0));
  const curvePoint = railStrip(scene, gold, blade(-1, 0));
  const rod = box(scene, gold, 0.073, 0.049, 1.25, toe + 0.23, -0.087);
  const motor = surface(0x4f5556, { metalness: 0.36 });
  bevelBox(scene, motor, 0.78, 0.18, 0.43, toe + 0.24, -0.01, -1.27);
  box(scene, track, 0.13, 0.045, 0.68, toe + 0.23, -0.093, -0.9);
  let previous;
  return (position) => {
    if (position === previous) return;
    steadyPoint(blade(1, position));
    curvePoint(blade(-1, position));
    rod.position.z = (0.5 - position) * 0.113;
    previous = position;
  };
}

function tram(scene) {
  const body = group(scene);
  const paint = enamel(teal);
  const roof = surface(ivory);
  const window = glazing();
  const metal = surface(steel);
  const dark = surface(rubber);
  const lamp = surface(0xffedc2, {
    emissive: 0xffd689,
    emissiveIntensity: 0.31,
  });
  bevelBox(body, metal, 7.6, 0.31, 2.17, 0, 0.92);
  bevelBox(body, paint, 7.95, 1.9, 2.32, 0, 2.012, 0, 0.13);
  bevelBox(body, roof, 7.79, 0.225, 2.34, 0, 3.04, 0, 0.052);
  bevelBox(body, metal, 2.36, 0.15, 1.29, -0.23, 3.2, 0, 0.031);
  for (const side of [-1, 1]) {
    const z = side * 1.168;
    box(body, roof, 7.7, 0.064, 0.02, 0, 1.717, z);
    for (const x of [-3.05, -1.84, -0.625, 0.6, 1.82, 3.04]) {
      box(body, dark, 1.01, 0.756, 0.019, x, 2.36, z);
      box(body, window, 0.923, 0.667, 0.024, x, 2.369, z * 1.014);
    }
    for (const x of [-2.54, -1.11, 2.54]) {
      box(body, metal, 0.023, 1.69, 0.022, x, 1.99, z);
    }
    box(body, dark, 0.025, 0.803, 1.78, side * 3.988, 2.36);
    box(body, window, 0.025, 0.69, 1.65, side * 4.012, 2.398);
    for (const z of [-0.69, 0.69]) {
      box(body, lamp, 0.028, 0.112, 0.148, side * 4.018, 1.53, z);
    }
  }
  const wheels = [];
  for (const x of [-1.47, 1.47]) {
    disc(body, metal, 0.063, 2 * halfGauge, x, 0.335, 0);
    for (const z of [-halfGauge, halfGauge]) {
      const wheel = group(body, x, 0.335, z);
      disc(wheel, dark, 0.335, 0.116, 0, 0, 0);
      disc(wheel, metal, 0.234, 0.13, 0, 0, 0);
      disc(wheel, metal, 0.076, 0.159, 0, 0.058, 0);
      bevelBox(body, metal, 0.27, 0.44, 0.16, x, 0.641, z * 0.83);
      wheels.push(wheel);
    }
  }
  return { body, wheels };
}

function createTurnout(scene) {
  ground(scene);
  const track = surface(steel, { metalness: 0.57, roughness: 0.35 });
  const gold = surface(amber, { metalness: 0.36, roughness: 0.35 });
  gold.emissive.setHex(0xff9920);
  gold.emissiveIntensity = 0.27;
  const setPoints = buildTrack(scene, track, gold);
  const route = group(scene);
  // Short chevrons show the chosen path only once the blades have settled.
  const paint = marker(0x8edffb);
  const arrows = Array.from({ length: 10 }, (_, i) => {
    const arrow = group(route);
    for (const side of [-1, 1])
      box(arrow, paint, 0.42, 0.015, 0.09, 0, 0, side * 0.13).rotation.y =
        side * 0.68;
    return arrow;
  });
  const { body, wheels } = tram(scene);

  const opening = (p) => ease(p, 0.29, 0.55);
  return {
    title: "道岔先换轨，列车再出发",
    seconds: 11,
    stops: [0.18, 0.33, 0.62],
    scale: 0.34,
    previousViews: [2, 1],
    views: [
      {
        name: "跟拍",
        from: [2.2, 32.5, 24.8],
        follow: (p) => [
          toe + 1.23 + 11.19 * opening(p),
          0.125 + 0.39 * opening(p),
          2.78 * opening(p),
        ],
        dolly: (p) => 0.148 + 0.985 * opening(p),
      },
      { name: "尖轨俯视", target: [toe + 0.78, 0, 0], from: [0, 4.35, 0.015] },
      { name: "全景", target: [6.5, 0.6, 2.77], from: [4.3, 32.1, 32.5] },
    ],
    choices: ["直行", "走岔路"],
    choicesLabel: "线路",
    restartOnChoice: true,
    conditions:
      "按标准轨距和缓分岔比例绘制的教学道岔。尖轨到位后列车移动，辙叉和联锁简化。",
    labels(p, c, v) {
      if (p >= 0.4 && p < 0.55 && v === 0)
        return [["列车", body, 0, 3.17, 0, "top"]];
      if ((p < 0.4 && v === 0) || v === 1) {
        const blade = c ? ease(p, 0, 0.3) : 1 - ease(p, 0, 0.3);
        if (
          p > 0.39 &&
          v === 1 &&
          body.position.x < toe + 4.2 &&
          body.position.x > toe - 4.1
        )
          return [];
        return [
          [
            "尖轨",
            scene,
            toe + 0.29,
            0.01,
            -halfGauge + 0.056 + 0.102 * (1 - blade),
            "top",
            -61,
          ],
          [
            "尖轨",
            scene,
            toe + 0.29,
            0.01,
            halfGauge - 0.056 - 0.102 * blade,
            "bottom",
            -61,
          ],
        ];
      }
      return [
        ["直行", scene, 19, 0.025, -halfGauge, "top", -16],
        ["走岔路", scene, 17, 0.025, branch(17, halfGauge)[1], "bottom", 38],
      ];
    },
    draw(progress, choice) {
      const change = Math.min(1, progress / 0.3);
      const eased = change * change * (3 - 2 * change);
      setPoints(choice ? eased : 1 - eased);
      const travel = ease(progress, 0.38, 1);
      route.visible = progress >= 0.3;
      const x = waitingX + (24.6 - waitingX) * travel;
      for (const [i, arrow] of arrows.entries()) {
        const along = toe + 2.7 + i * 3.18;
        const [cx, cz] = choice ? branch(along) : [along, 0];
        arrow.position.set(cx, 0.075, cz);
        arrow.rotation.y = choice ? -Math.atan((along - toe) / radius) : 0;
        arrow.visible = along > x + 4;
      }
      const tangent = Math.max(0, x - toe) / radius;
      const [cx, cz] = choice ? branch(x) : [x, 0];
      body.position.set(cx, 0, cz);
      body.rotation.y = choice ? -Math.atan(tangent) : 0;
      const arc =
        ((tangent * Math.hypot(1, tangent) + Math.asinh(tangent)) * radius) / 2;
      const distance = choice
        ? Math.min(x, toe) - waitingX + arc
        : x - waitingX;
      for (const wheel of wheels) wheel.rotation.z = -distance / 0.335;
    },
    caption(progress, choice) {
      if (progress < 0.3) return "火车先等一等。找找看，哪两根尖轨在动？";
      if (progress < 0.38) return "尖轨到位了，火车准备出发。";
      return choice
        ? "车轮顺着连好的钢轨走上岔路。"
        : "车轮顺着连好的钢轨继续直行。";
    },
  };
}
