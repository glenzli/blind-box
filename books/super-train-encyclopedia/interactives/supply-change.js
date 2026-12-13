import { CatmullRomCurve3, Vector3 } from "@glenzli/markdown-book/three";
import { coupler, pantograph, railGauge, steelBogie } from "./electric-car.js";
import {
  bevelBox,
  box,
  cylinder,
  disc,
  enamel,
  glazing,
  ground,
  group,
  straightTrack,
  surface,
} from "./geometry.js";
import { movingTrace } from "./scene-annotations.js";
import { streamlinedShell } from "./streamlined-shell.js";
import { mountMechanism } from "./viewport.js";

const roof = 3.79;
const pantographX = -4.4;
const neutralEdge = 2.52;
const isolationApproach = 3.93;
const acColor = 0x87dffe;
const dcColor = 0xffcb8c;
const outline = [
  [-11.08, 1.405, 0.99, roof],
  [-8.6, 1.405, 0.99, roof],
  [-5, 1.405, 0.99, roof],
  [2.8, 1.405, 0.99, roof],
  [4.7, 1.405, 0.99, 3.77],
  [6.1, 1.37, 1.02, 3.64],
  [7.52, 1.25, 1.07, 3.27],
  [8.72, 1.04, 1.1, 2.74],
  [9.88, 0.71, 1.17, 2.24],
  [10.67, 0.411, 1.29, 1.99],
  [11.07, 0.133, 1.5, 1.86],
];

export function mount(context) {
  return mountMechanism(context, createDemo);
}

function travel(progress) {
  return -9.8 + 25.9 * progress;
}

function supplyAt(progress) {
  const x = travel(progress) + pantographX;
  if (x < -isolationApproach) return "ac";
  if (x > isolationApproach) return "dc";
  return "neutral";
}

function createDemo(scene) {
  ground(scene);
  straightTrack(group(scene, 2.9), 65, railGauge);
  const car = group(scene);
  const section = group(car);
  const cover = makePowerCar(car);
  const trucks = [-7.5, 5.3].map((x) => steelBogie(car, x, { wheelbase: 3.0 }));
  const arm = pantograph(group(car, 0, roof), pantographX);
  const contact = roof + arm.pose(1.03);
  makeOverhead(scene, contact);
  const traces = makePowerBay(section, car);

  return {
    title: "Eurostar 换到另一种架空供电",
    seconds: 10.5,
    stops: [0.3, 0.55, 0.8],
    scale: 0.5,
    views: [
      {
        name: "剖视",
        from: [4.52, 4.009, 15.58],
        follow: (p) => [travel(p) + 0.37, 2.51, 0.37],
      },
      {
        name: "看分界",
        from: [6.7, 9.3, 30.6],
        follow: (p) => [0.61 * travel(p), 2.58, 0],
      },
    ],
    conditions:
      "外廓和供电制式参考 Eurostar Class 373。设备位置、可见线路和分界距离经过简化；用先断电再落弓的一个例子演示换制式，实际动作由线路和车辆要求决定。",
    labels(p, c, v) {
      const source = supplyAt(p);
      const wire = [
        source === "ac"
          ? "25 kV 交流"
          : source === "dc"
            ? "3 kV 直流"
            : "无电分界",
        scene,
        travel(p) + pantographX,
        contact,
        0,
        "top",
        58,
      ];
      if (v) return [wire, ["受电弓", arm.head, 0, 0, 0.36, "bottom", 97]];
      return [
        wire,
        [
          source === "dc" ? "绕开变压器" : "变压器",
          car,
          -4.67,
          1.75,
          0.873,
          "bottom",
          -51,
        ],
        ["变流器", car, 0.36, 1.72, 0.922, "bottom", 0],
        ["牵引电机", car, 4.63, 0.49, 0.451, "bottom", 39],
      ];
    },
    draw(progress, _choice, view) {
      const run = travel(progress);
      const x = run + pantographX;
      const lift = Math.min(
        1,
        Math.max(
          0,
          (Math.abs(x) - neutralEdge) / (isolationApproach - neutralEdge),
        ),
      );
      car.position.x = run;
      for (const truck of trucks) truck.roll(run + 9.8);
      arm.pose(0.17 + 0.86 * lift);
      const supply = supplyAt(progress);
      cover.visible = view === 1;
      section.visible = view === 0;
      for (const [kind, trace] of traces) {
        trace.container.visible = kind === supply;
        if (trace.container.visible) trace.advance(progress * 2.45);
      }
    },
    caption(progress) {
      const supply = supplyAt(progress);
      if (supply === "ac")
        return "交流电先经过变压器，再由车内设备送给牵引电机。";
      if (supply === "dc")
        return "换成直流时，电绕开变压器。处理后的电仍送给同一台牵引电机。";
      return "这里是供电分界。列车断开受电、滑行过去，车轮仍在滚。";
    },
  };
}

function makeOverhead(scene, contact) {
  const copper = surface(0xa87b59, { metalness: 0.65, roughness: 0.39 });
  const mast = surface(0x74828a, { metalness: 0.58 });
  const ceramic = surface(0x555e63, { metalness: 0.21 });
  const sectionY = contact + 0.012;
  for (const [x, color] of [
    [-14.8, acColor],
    [14.8, dcColor],
  ]) {
    const paint = surface(color, { emissive: color, emissiveIntensity: 0.62 });
    box(scene, paint, 24.41, 0.024, 0.025, x, sectionY + 0.01, 0.018);
  }
  box(scene, copper, 24.47, 0.024, 0.032, -14.837, sectionY, 0);
  box(scene, mast, 5.04, 0.024, 0.032, 0, sectionY, 0);
  box(scene, copper, 24.47, 0.024, 0.032, 14.837, sectionY, 0);
  for (const sign of [-1, 1]) {
    bevelBox(
      scene,
      ceramic,
      0.26,
      0.083,
      0.087,
      sign * neutralEdge,
      sectionY + 0.015,
      0,
      0.014,
    );
  }
  for (const x of [-20.9, -8.4, 8.9, 21.7]) {
    bevelBox(
      scene,
      mast,
      0.24,
      contact + 0.91,
      0.29,
      x,
      (contact + 0.91) / 2 - 0.2,
      -2.94,
      0.025,
    );
    box(scene, mast, 0.105, 0.086, 3.01, x, contact + 0.47, -1.46);
    cylinder(scene, ceramic, 0.043, 0.43, x, contact + 0.251, 0);
  }
}

function makePowerCar(car) {
  const skin = surface(0xd1d8dd, { metalness: 0.45, roughness: 0.34 });
  const navy = enamel(0x203854);
  const yellow = enamel(0xd8a740);
  const glass = glazing();
  glass.color.setHex(0x233642);
  const steel = surface(0x485763, { metalness: 0.49 });
  const gapFrom = -7.08;
  const gapTo = 3.98;
  streamlinedShell(car, outline, skin, { to: gapFrom, caps: [0] });
  streamlinedShell(car, outline, skin, { from: gapTo, to: 6.48 });
  streamlinedShell(car, outline, yellow, { from: 6.48, caps: [1] });
  for (const angles of [
    [-Math.PI, 0.64],
    [2.45, Math.PI],
  ]) {
    streamlinedShell(car, outline, skin, { from: gapFrom, to: gapTo, angles });
  }
  const cover = group(car);
  streamlinedShell(cover, outline, skin, {
    from: gapFrom,
    to: gapTo,
    angles: [0.64, 2.45],
  });
  for (const sign of [-1, 1]) {
    const bandAngles = sign === 1 ? [1.55, 1.76] : [-1.76, -1.55];
    for (const [from, to] of [
      [-11.08, gapFrom],
      [gapTo, 7.2],
    ]) {
      streamlinedShell(car, outline, navy, {
        from,
        to,
        angles: bandAngles,
        offset: 0.022,
      });
    }
    streamlinedShell(sign === 1 ? cover : car, outline, navy, {
      from: gapFrom,
      to: gapTo,
      angles: bandAngles,
      offset: 0.022,
    });
    for (const dx of [-8.57, 4.75]) {
      bevelBox(car, glass, 0.61, 0.81, 0.04, dx, 2.78, sign * 1.392, 0.013);
    }
  }
  streamlinedShell(car, outline, navy, {
    from: 5.12,
    to: 8.08,
    angles: [-1.06, 1.06],
    offset: 0.017,
  });
  streamlinedShell(car, outline, glass, {
    from: 6.29,
    to: 7.71,
    angles: [-0.79, 0.79],
    offset: 0.031,
  });
  const lamp = surface(0xf8f3da, {
    emissive: 0xf5ddab,
    emissiveIntensity: 0.35,
  });
  for (const angles of [
    [0.72, 1.26],
    [-1.26, -0.72],
  ]) {
    streamlinedShell(car, outline, lamp, {
      from: 9.51,
      to: 10.24,
      angles,
      offset: 0.029,
    });
  }
  for (const x of [-7.5, 5.3])
    bevelBox(car, steel, 3.95, 0.24, 2.68, x, 0.95, 0, 0.061);
  coupler(car, -10.95, 0.69);
  return cover;
}

function makePowerBay(section, car) {
  const rack = surface(0x5b666c, { metalness: 0.37 });
  const caseMetal = surface(0x8998a3, { metalness: 0.52, roughness: 0.41 });
  const core = surface(0x8e765b, { metalness: 0.52, roughness: 0.45 });
  bevelBox(section, rack, 10.96, 0.155, 2.49, -1.57, 1.13, 0, 0.031);
  for (const x of [-6.42, -2.78, 2.79])
    box(section, rack, 0.089, 2.32, 0.07, x, 2.26, -1.08);

  bevelBox(section, caseMetal, 2.35, 0.85, 1.59, -4.67, 1.66, 0.02, 0.074);
  for (const z of [-0.52, 0, 0.52]) {
    cylinder(section, core, 0.131, 0.207, -4.69, 2.183, z);
    bevelBox(
      section,
      rack,
      1.82,
      0.183,
      0.066,
      -4.67,
      1.73,
      z > 0 ? 0.843 : -0.81,
      0.015,
    );
  }
  bevelBox(section, caseMetal, 2.1, 1.12, 1.73, 0.36, 1.77, 0, 0.061);
  for (let x = -0.62; x < 1.34; x += 0.126) {
    box(section, rack, 0.047, 0.58, 0.053, x, 1.82, 0.88);
  }
  disc(car, rack, 0.256, 0.68, 4.63, 0.49, 0.089);
  disc(car, caseMetal, 0.188, 0.086, 4.63, 0.49, 0.447);
  const input = [
    [pantographX, 3.71, 0.13],
    [-5.63, 3.53, 0.72],
    [-6.5, 3.21, 1.02],
    [-6.37, 2.78, 1.04],
  ];
  const drive = [
    [1.3, 1.96, 1.02],
    [2.14, 1.96, 1.08],
    [2.96, 1.66, 1.29],
    [3.28, 1.03, 1.48],
    [3.59, 0.74, 1.46],
    [4.0, 0.57, 1.05],
    [4.63, 0.49, 0.46],
  ];
  const ac = [
    ...input,
    [-6.32, 2.33, 0.97],
    [-5.32, 2.22, 0.98],
    [-4.64, 2.24, 0.79],
    [-3.5, 2.17, 0.91],
    [-2.53, 2.01, 1.02],
    [-0.56, 2.0, 1.023],
    ...drive,
  ];
  const dc = [
    ...input,
    [-5.27, 2.75, 1.01],
    [-2.0, 2.76, 1.03],
    [-0.63, 2.64, 1.04],
    [-0.52, 2.03, 1.02],
    ...drive,
  ];
  return [
    ["ac", ac, acColor],
    ["dc", dc, dcColor],
  ].map(([kind, points, color]) => [
    kind,
    movingTrace(
      section,
      new CatmullRomCurve3(points.map((xyz) => new Vector3(...xyz))),
      {
        color,
        radius: 0.044,
        arrowSize: 0.138,
        opacity: 0.82,
        count: 7,
      },
    ),
  ]);
}
