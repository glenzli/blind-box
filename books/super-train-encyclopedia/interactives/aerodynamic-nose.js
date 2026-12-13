import {
  CatmullRomCurve3,
  DirectionalLight,
  Vector3,
} from "@glenzli/markdown-book/three";
import { railGauge, steelBogie } from "./electric-car.js";
import {
  bevelBox,
  enamel,
  glazing,
  ground,
  group,
  straightTrack,
  surface,
} from "./geometry.js";
import { movingTrace } from "./scene-annotations.js";
import { sectionAt, streamlinedShell } from "./streamlined-shell.js";
import { mountMechanism } from "./viewport.js";

const type500 = [
  [-18, 1.69, 0.73, 3.69],
  [-13, 1.69, 0.73, 3.69],
  [-6, 1.69, 0.73, 3.69],
  [-3.7, 1.628, 0.75, 3.63],
  [-1.28, 1.49, 0.78, 3.35],
  [0.82, 1.36, 0.82, 2.99],
  [2.79, 1.18, 0.87, 2.64],
  [4.78, 0.92, 0.94, 2.34],
  [6.4, 0.66, 1.01, 2.14],
  [7.74, 0.42, 1.11, 1.97],
  [8.75, 0.215, 1.24, 1.83],
  [9, 0.048, 1.49, 1.62],
];
const type700 = [
  [-18.35, 1.69, 0.73, 3.65],
  [-10, 1.69, 0.73, 3.65],
  [-0.2, 1.69, 0.73, 3.65],
  [1.47, 1.67, 0.77, 3.56],
  [3.06, 1.61, 0.82, 3.23],
  [4.42, 1.57, 0.85, 2.68],
  [5.71, 1.48, 0.92, 2.18],
  [7.15, 1.325, 1.01, 1.95],
  [8.22, 1.09, 1.13, 1.78],
  [8.79, 0.765, 1.245, 1.635],
  [9, 0.22, 1.375, 1.508],
];

export function mount(context) {
  return mountMechanism(context, createDemo);
}

function createDemo(scene) {
  ground(scene);
  const edgeLight = new DirectionalLight(0xfff1da, 1.05);
  edgeLight.position.set(12, 7, 3.5);
  scene.add(edgeLight);
  const tracks = [-3.1, 3.1].map((z) => group(scene, 0, 0, z));
  for (const lane of tracks) straightTrack(group(lane, -3), 55, railGauge);
  makeNose(tracks[0], type500, true);
  makeNose(tracks[1], type700, false);
  const traces = [
    ...flowPast(tracks[0], type500),
    ...flowPast(tracks[1], type700),
  ];

  return {
    title: "500 系和 700 系车头如何分开迎面的空气",
    seconds: 7.8,
    stops: [0.15, 0.43, 0.72],
    scale: 0.49,
    target: [2.83, 1.93, 0],
    views: [
      { name: "斜看", from: [9.3, 13.64, 16.2] },
      { name: "俯看", from: [0, 24.9, 0.18], target: [2.42, 1.4, 0] },
    ],
    conditions:
      "两辆车的模型采用相同尺度。流线只示意空气相对车辆绕行的大致方向。画面表现开阔地段，并未计算空气流动、阻力、噪声或隧道压力波。",
    labels(p, c, v) {
      return [
        ["500 系", tracks[0], 3.32, 2.43, 0.045, "top", -53],
        ["700 系", tracks[1], 5.31, 1.61, 1.326, "bottom", 78],
      ];
    },
    draw(progress) {
      for (const trace of traces) trace.advance(progress * 1.03);
    },
    caption(progress) {
      return progress < 0.16
        ? "两辆车头对齐。蓝色箭头是从正面吹来的风。"
        : "顺着箭头看，风从细长的 500 系和宽扁的 700 系两侧、上方绕过去。";
    },
  };
}

function makeNose(parent, outline, round) {
  const exponent = round ? 0.92 : 0.59;
  const shell = surface(round ? 0x8296a9 : 0xe8ebee, {
    metalness: round ? 0.52 : 0.29,
    roughness: 0.32,
  });
  const stripe = enamel(round ? 0x315187 : 0x265c9d);
  const glass = glazing();
  glass.color.setHex(0x202d3a);
  glass.roughness = 0.2;
  const sill = surface(0x3c4a55, { metalness: 0.48 });
  const lamp = surface(0xf3f4e7, {
    emissive: 0xe3e5d0,
    emissiveIntensity: 0.38,
  });
  streamlinedShell(parent, outline, shell, { exponent, caps: [0, 1] });
  for (const side of [-1, 1]) {
    const mirrored = (left, right) =>
      side === 1 ? [left, right] : [-right, -left];
    streamlinedShell(parent, outline, stripe, {
      from: outline[0][0],
      to: round ? 8.76 : 8.64,
      angles: mirrored(round ? 1.15 : 1.68, round ? 1.52 : 1.9),
      exponent,
      offset: 0.021,
    });
    for (const x of round
      ? [-16.2, -14.65, -13.07, -11.51, -9.95, -8.41]
      : [-16.2, -14.44, -12.69, -10.95, -9.22, -7.49, -5.74, -3.99]) {
      streamlinedShell(parent, outline, glass, {
        from: x - 0.4,
        to: x + 0.4,
        angles: mirrored(1.19, 1.5),
        exponent,
        offset: 0.023,
      });
    }
    streamlinedShell(parent, outline, lamp, {
      from: round ? 7.27 : 6.64,
      to: round ? 8.29 : 7.57,
      angles: mirrored(round ? 0.9 : 0.57, round ? 1.12 : 0.92),
      exponent,
      offset: 0.025,
    });
  }
  streamlinedShell(parent, outline, glass, {
    from: round ? -0.68 : 1.85,
    to: round ? 2.44 : 4.07,
    angles: round ? [-0.68, 0.68] : [-0.51, 0.51],
    exponent,
    offset: 0.029,
  });
  for (const pivot of [-13.82, 3.65]) {
    steelBogie(parent, pivot, { wheelbase: 2.5 });
    const width = sectionAt(outline, pivot)[1] * 1.96;
    bevelBox(parent, sill, 3.8, 0.25, width, pivot, 0.83, 0, 0.071);
  }
}

function flowPast(parent, outline) {
  const flow = [];
  // The offsets follow the envelope with a margin, including over the tallest part of the cab.
  for (const [side, lane] of [
    [-1, 0],
    [1, 0],
    [-1, 1],
    [1, 1],
    [0, 0],
  ]) {
    const samples = [];
    for (let x = 16.3; x >= -9.8; x -= 0.58) {
      const [, width, , roof] = sectionAt(outline, Math.min(9, x - 0.68));
      const up = side === 0;
      const z = up ? 0.14 : side * (width + 0.34 + lane * 0.69);
      const height = up ? roof + 0.39 : 1.84 + lane * 0.19;
      samples.push(new Vector3(x, height, z));
    }
    flow.push(
      movingTrace(parent, new CatmullRomCurve3(samples), {
        color: lane ? 0x9fc9e0 : 0x79ddf5,
        radius: lane ? 0.016 : 0.039,
        arrowSize: lane ? 0.072 : 0.146,
        opacity: lane ? 0.32 : 0.78,
        count: lane ? 3 : 4,
      }),
    );
  }
  return flow;
}
