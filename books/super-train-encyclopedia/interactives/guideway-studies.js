import { streamlinedShell } from "./streamlined-shell.js";
import {
  amber,
  ease,
  marker,
  studs,
  rim,
  bevelBox,
  box,
  concreteSurface,
  cylinder,
  disc,
  enamel,
  glazing,
  ground,
  group,
  rubber,
  steel,
  surface,
} from "./geometry.js";
import { carShell } from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, (scene, { type }) =>
    type === "rubber" ? rubberGuideway(scene) : maglev(scene),
  );
}

function rubberGuideway(scene) {
  ground(scene);
  const concrete = concreteSurface();
  const metal = surface(steel, { metalness: 0.49, roughness: 0.4 });
  const rubberMat = surface(rubber);
  const gold = surface(amber, { metalness: 0.31 });
  const runZ = 0.975;
  const guideZ = 1.27;
  const wheelRadius = 0.41;
  const guideRadius = 0.156;
  const car = group(scene);
  const body = carShell(car, { length: 9.8, color: 0x526f99, bottom: 1.04 });
  const wheels = [];
  const guide = [];
  box(scene, concrete, 18.5, 0.171, 3.08, 0, -0.24);
  for (const side of [-1, 1]) {
    bevelBox(scene, concrete, 18, 0.15, 0.39, 0, -0.075, side * runZ);
    box(scene, metal, 18, 0.097, 0.077, 0, -0.093, side * 0.717);
    box(scene, metal, 18, 0.128, 0.089, 0, 0.359, side * (guideZ + 0.047));
    for (let x = -8; x < 8.5; x += 1.02) {
      box(scene, metal, 0.131, 0.139, 0.205, x, 0.275, side * 1.409);
      box(scene, concrete, 0.131, 0.263, 0.101, x, 0.106, side * 1.45);
    }
    for (const x of [-1.05, 1.05]) {
      const wheel = group(car, x, wheelRadius, side * runZ);
      disc(wheel, rubberMat, wheelRadius, 0.243, 0, 0, 0);
      disc(wheel, metal, 0.259, 0.267, 0, 0, 0);
      disc(wheel, gold, 0.066, 0.281, 0.09, 0);
      studs(wheel, metal, 0.139, side * 0.142, 6, 0.025);
      for (const offset of [-0.07, 0, 0.07])
        rim(wheel, rubberMat, 0.402, 0.012, offset);
      box(wheel, marker(), 0.034, 0.117, 0.012, 0, 0.322, side * 0.126);
      wheels.push(wheel);
      const safety = group(car, x, wheelRadius, side * 0.717);
      disc(safety, metal, 0.344, 0.104, 0, 0, 0);
      wheels.push(safety);
      const guideX = x + Math.sign(x) * 0.62;
      const steer = group(car, guideX, 0.361, side * (guideZ - guideRadius));
      cylinder(steer, gold, guideRadius, 0.105);
      cylinder(steer, metal, 0.054, 0.134, 0.024, 0);
      box(steer, rubberMat, 0.109, 0.016, 0.022, 0.094, 0.052);
      guide.push(steer);
      bevelBox(car, metal, 0.235, 0.536, 0.15, x, 0.652, side * 0.822);
      bevelBox(car, metal, 0.19, 0.43, 0.132, guideX, 0.656, side * 0.98);
      cylinder(
        car,
        metal,
        0.052,
        0.17,
        guideX,
        0.494,
        side * (guideZ - guideRadius),
      );
    }
  }
  for (const x of [-1.05, 1.05]) {
    disc(car, metal, 0.079, 2.14, x, wheelRadius, 0);
    bevelBox(car, metal, 0.21, 0.164, 1.985, x, 0.83);
  }
  for (const z of [-0.6, 0.6])
    bevelBox(car, metal, 3.64, 0.17, 0.147, 0, 0.87, z);
  const advance = (p) => 5.4 * (p - 0.5);
  return {
    title: "胶轮列车有几种轮子",
    seconds: 6,
    stops: [0.32, 0.65],
    views: [
      {
        name: "轮组近景",
        from: [1.625, 3.79, 4.06],
        follow: (p) => [advance(p) + 0.208, 0.317, 0.533],
        dolly: (p, c) => (c ? 1.83 : 1),
      },
      {
        name: "正面",
        from: [5.524, 0.12, 0.25],
        follow: (p) => [advance(p), 0.58, 0],
        dolly: (p, c) => (c ? 1.82 : 1),
      },
    ],
    choices: ["看轮组", "看车壳"],
    choicesLabel: "车身",
    conditions:
      "胶轮地铁转向架教学示意。橡胶走行轮承重，横放的橡胶轮导向，内侧钢轮作辅助。",
    labels(p, c, v) {
      if (c)
        return [
          ["走行轮", car, 1.05, 0.54, 1.086, "bottom", -51],
          ["导向轮", car, 1.67, 0.442, 1.116, "top", 68],
        ];
      if (v)
        return [
          ["辅助钢轮", car, 1.05, 0.412, -0.685, "top", 64],
          ["走行轮", car, 1.05, 0.175, 0.982, "bottom", -48],
          ["导向轮", car, 1.67, 0.418, 1.121, "top", -63],
        ];
      return [
        ["走行轮", car, -1.05, 0.523, 1.109, "bottom", -42],
        ["导向轮", car, 1.67, 0.412, 1.103, "bottom", 41],
        ["辅助钢轮", car, 1.05, 0.751, -0.716, "top", 64],
      ];
    },
    draw(p, choice) {
      const x = advance(p);
      car.position.x = x;
      body.visible = choice === 1;
      for (const wheel of wheels) wheel.rotation.z = -x / wheelRadius;
      for (const wheel of guide)
        wheel.rotation.y = (-Math.sign(wheel.position.z) * x) / guideRadius;
    },
    caption(p, c) {
      if (c) return "车身盖住了轮组。切到“看轮组”，找出横着转的小轮。";
      return "大胶轮向前滚，金色的侧轮贴着导向面。靠里面的轮子是辅助钢轮。";
    },
  };
}

const contour = [
  [-12.1, 1.47, 0.57, 3.33],
  [0.3, 1.47, 0.57, 3.33],
  [2.64, 1.46, 0.57, 3.26],
  [4.9, 1.42, 0.57, 3.13],
  [6.36, 1.39, 0.54, 2.98],
  [8.4, 1.34, 0.5, 2.62],
  [9.5, 1.21, 0.51, 2.25],
  [10.3, 0.98, 0.53, 1.85],
  [11.01, 0.741, 0.54, 1.51],
  [11.74, 0.43, 0.57, 1.33],
  [12.34, 0.147, 0.65, 1.03],
  [12.48, 0.036, 0.77, 0.94],
];

function maglev(scene) {
  ground(scene, -0.69);
  const concrete = concreteSurface();
  const rail = surface(0x65767d, { metalness: 0.45, roughness: 0.43 });
  const coilPlate = surface(0x4c6673, { metalness: 0.42, roughness: 0.52 });
  const actor = group(scene);
  const dark = surface(rubber);
  const nearWall = group(scene);
  bevelBox(scene, concrete, 39.1, 0.52, 4.13, 0, -0.307);
  for (const side of [-1, 1]) {
    const wall = side > 0 ? nearWall : scene;
    bevelBox(wall, concrete, 39.0, 1.43, 0.43, 0, 0.68, side * 1.94);
    box(scene, rail, 39.2, 0.102, 0.46, 0, -0.051, side * 1.054);
    for (let x = -19.1; x < 19.65; x += 1.11) {
      bevelBox(wall, coilPlate, 0.99, 0.56, 0.035, x, 0.768, side * 1.704);
    }
  }
  streamlinedShell(actor, contour, enamel(0xe4ecf7), {
    caps: [0, 1],
    exponent: 0.62,
  });
  const stripe = enamel(0x13589a);
  const glass = glazing();
  for (const side of [-1, 1]) {
    streamlinedShell(actor, contour, stripe, {
      from: -12.09,
      to: 12.22,
      exponent: 0.62,
      angles: side > 0 ? [1.67, 1.86] : [-1.86, -1.67],
      offset: 0.019,
    });
    for (let x = -11.15; x < 0.2; x += 1.31) {
      streamlinedShell(actor, contour, glass, {
        from: x - 0.42,
        to: x + 0.42,
        angles: side > 0 ? [1.35, 1.52] : [-1.52, -1.35],
        exponent: 0.62,
        offset: 0.02,
      });
    }
  }
  streamlinedShell(actor, contour, glass, {
    from: 5.58,
    to: 7.86,
    angles: [-0.47, 0.47],
    exponent: 0.62,
    offset: 0.02,
  });
  const wheels = [];
  for (const x of [-7.55, 4.92]) {
    bevelBox(actor, rail, 1.94, 0.36, 2.69, x, 0.74);
    for (const side of [-1, 1]) {
      bevelBox(actor, stripe, 1.54, 0.341, 0.26, x, 0.92, side * 1.48);
      const wheel = group(actor, x, 0.22, side * 1.054);
      const leg = bevelBox(actor, rail, 0.101, 1, 0.064, x, 0.42, side * 0.931);
      wheel.userData.leg = leg;
      disc(wheel, rail, 0.041, 0.278, 0, 0, 0);
      disc(wheel, dark, 0.22, 0.183, 0, 0, 0);
      disc(wheel, rail, 0.125, 0.192, 0, 0, 0);
      rim(wheel, rail, 0.174, 0.012, side * 0.093);
      studs(wheel, rail, 0.093, side * 0.103, 6, 0.017);
      box(wheel, marker(), 0.021, 0.088, 0.012, 0, 0.137, side * 0.113);
      wheels.push(wheel);
    }
  }
  const liftArrows = group(actor);
  const cyan = marker(0x7ceaff);
  for (const dx of [-0.58, 0.58]) {
    const arrow = group(liftArrows, 4.92 + dx, 0.638, 1.628);
    box(arrow, cyan, 0.021, 0.393, 0.016);
    for (const sign of [-1, 1])
      box(arrow, cyan, 0.022, 0.124, 0.016, sign * 0.035, 0.152).rotation.z =
        sign * 0.65;
  }
  const advance = (p) => 10.5 * (p - 0.5);

  return {
    title: "磁浮列车什么时候离开轮子",
    seconds: 7,
    stops: [0.26, 0.5, 0.76],
    scale: 0.44,
    previousViews: [1, 0],
    views: [
      {
        name: "间隙近景",
        from: [0.754, 0.12, 3.39],
        follow: (p) => [advance(p) + 4.92, 0.548, 1.073],
      },
      {
        name: "全景",
        follow: (p) => [advance(p) + 0.59, 1.46, 0],
        from: [10.3, 7.1, 25.3],
      },
    ],
    choices: ["看浮起", "低速用轮"],
    choicesLabel: "运行状态",
    conditions:
      "L0 原理示意。约 10 厘米悬浮间隙按尺度呈现。速度、悬浮力与收轮时序只作定性演示。",
    labels(p, c, v) {
      if (v)
        return [
          ["导轨侧壁", actor, 1, 0.99, 2.123, "bottom", -69],
          ["车身", actor, 4.93, 2.63, 1.216, "top", 37],
        ];
      return [
        ["橡胶轮", wheels[3], 0, 0, 0.111, "top", -78],
        [
          p < 0.31 || c ? "走行面" : "离开走行面",
          scene,
          advance(p) + 5.014,
          0,
          1.122,
          "bottom",
          77,
        ],
        ["车载磁体", actor, 5.08, 0.969, 1.621, "top", 79],
      ];
    },
    draw(p, choice, viewIndex) {
      const lift = choice ? 0 : ease(p, 0.31, 0.55);
      const retract = choice ? 0 : ease(p, 0.55, 0.83);
      liftArrows.visible = lift > 0 && !viewIndex;
      actor.position.x = advance(p);
      actor.position.y = 0.1 * lift;
      nearWall.visible = viewIndex === 1;
      for (const wheel of wheels) {
        wheel.position.y = 0.22 + 0.26 * retract;
        wheel.userData.leg.position.y = (wheel.position.y + 0.63) / 2;
        wheel.userData.leg.scale.y = 0.65 - wheel.position.y;
        const spin =
          choice || p <= 0.31
            ? p
            : 0.31 + 0.24 * (1 - (1 - Math.min(1, (p - 0.31) / 0.48)) ** 2);
        wheel.rotation.z = -advance(spin) / 0.22;
      }
    },
    caption(p, choice) {
      if (!choice && p >= 0.31 && p < 0.55)
        return "磁力先托起车身。看，轮子已经离开了走行面。";
      return choice || p < 0.31
        ? "低速时，橡胶轮压在走行面上。"
        : "车身浮起，橡胶轮逐步收起。轮子和走行面之间留出间隙。";
    },
  };
}
