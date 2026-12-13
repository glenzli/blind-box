import { LatheGeometry, Mesh, Vector2 } from "@glenzli/markdown-book/three";
import {
  box,
  ease,
  marker,
  rim,
  studs,
  disc,
  ground,
  group,
  steel,
  straightTrack,
  surface,
  tau,
} from "./geometry.js";
import { railGauge } from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createWheelDemo);
}

const radius = 0.455;

function wheels(parent) {
  const axle = group(parent, 0, radius);
  const metal = surface(steel, { roughness: 0.38, metalness: 0.64 });
  const cast = surface(0x58626b, { roughness: 0.5, metalness: 0.44 });
  const tracer = marker();
  const polish = surface(0xd1dfeb, { roughness: 0.24, metalness: 0.72 });
  const profile = [
    [0.08, -0.07],
    [radius + 0.026, -0.07],
    [radius + 0.027, -0.056],
    [radius + 0.012, -0.048],
    [radius, -0.0455],
    [radius, 0.054],
    [radius - 0.012, 0.067],
    [0.08, 0.067],
  ].map(([r, width]) => new Vector2(r, width));
  const tread = new LatheGeometry(profile, 64);
  disc(axle, cast, 0.068, railGauge + 0.12, 0, 0, 0);
  const rotors = [];
  for (const side of [-1, 1]) {
    const rotor = group(axle, 0, 0, (side * railGauge) / 2);
    const blank = new Mesh(tread, metal);
    blank.rotation.x = (side * Math.PI) / 2;
    blank.castShadow = true;
    blank.receiveShadow = true;
    rotor.add(blank);
    disc(rotor, cast, 0.367, 0.145, 0, 0, 0);
    disc(rotor, metal, 0.245, 0.151, 0, 0, 0);
    disc(rotor, polish, 0.128, 0.176, 0, 0, 0);
    disc(rotor, cast, 0.098, 0.201, 0, 0, 0);
    rim(rotor, polish, 0.414, 0.011, side * 0.067);
    rim(rotor, metal, 0.294, 0.014, side * 0.073);
    studs(rotor, polish, 0.189, side * 0.079, 8, 0.019);
    box(rotor, tracer, 0.029, 0.186, 0.009, 0, 0.336, side * 0.087);
    disc(rotor, tracer, 0.028, 0.013, 0, 0.416, side * 0.09);
    rotors.push(rotor);
  }
  return {
    axle,
    rotors,
    roll(angle) {
      for (const rotor of rotors) rotor.rotation.z = angle;
    },
  };
}

const profiles = {
  steel: {
    title: "钢轮沿着钢轨滚动",
    label: "轮轨近景",
    conditions:
      "标准轨距轮对的观察模型，钢轮和钢轨按通用比例绘制。着色点跟着钢轮转动。",
  },
  flange: {
    title: "轮缘什么时候会碰到轨道",
    label: "轮缘特写",
    conditions:
      "近景展示约厘米量级的横向间隙。省略轮轨踏面锥度造成的自导向过程。",
  },
  slip: {
    title: "轮子怎么会空转",
    label: "轮轨近景",
    conditions:
      "并列比较相同前进距离。空转状态用于观察车轮多转，未模拟具体牵引与黏着力。",
    choices: ["正常滚动", "轮子空转"],
    choicesLabel: "轮轨状态",
  },
};

function createWheelDemo(scene, { mode }) {
  ground(scene);
  straightTrack(scene, 8.3, railGauge);
  const { axle, roll, rotors } = wheels(scene);
  const { label, ...diagram } = profiles[mode];
  const flange = mode === "flange";
  const travel = (phase) => (flange ? 0 : (phase - 0.5) * tau * radius);
  const near = railGauge / 2;
  const edge = near - 0.075 / 2;
  const shift = (p) => 0.008 * ease(p, 0.08, 0.9);
  // The tread meets the rail head. The flange reaches the inside edge
  // only at maximum displacement. A cut line makes the small gap legible.
  const guide = group(scene);
  if (flange) {
    const gold = marker();
    const cyan = marker(0x99e5ff);
    box(guide, gold, 0.003, 0.031, 0.0015, 0.123, -0.009, edge - 0.008);
    box(scene, cyan, 0.003, 0.043, 0.0016, 0.124, -0.022, edge);
  } else {
    for (const x of [travel(0), travel(1)])
      box(scene, marker(), 0.022, 0.034, 0.007, x, -0.021, near + 0.039);
  }

  return {
    ...diagram,
    seconds: 6,
    stops: flange ? [0.5, 0.9] : [0.25, 0.5, 0.75],
    views: [
      {
        name: label,
        from: flange ? [0.42, 0.003, -0.011] : [1.37, 0.82, 2.69],
        follow: (phase) => [
          travel(phase),
          flange ? 0.032 : 0.39,
          flange ? edge : 0.29,
        ],
      },
      { name: "整组轮对", target: [0, 0.48, 0], from: [2.1, 2.15, 4.83] },
    ],
    labels(p, c, v) {
      if (flange && !v)
        return [
          ["轮缘", axle, 0.021, -radius - 0.021, near - 0.059, "top", 89],
          ["钢轨", scene, 0.135, -0.027, edge + 0.032, "bottom", -74],
        ];
      if (flange)
        return [
          ["轮缘", axle, 0.413, -0.21, near - 0.063, "top", 47],
          ["车轴", axle, 0, 0.043, 0, "top", -61],
        ];
      const turns = c ? 3 : 1;
      return [
        [c ? "空转" : "滚动", rotors[1], 0, 0.417, 0.104, "top", 48],
        [
          p === 1 ? (turns === 1 ? "转了 1 圈" : "转了 3 圈") : "轮轨接触处",
          axle,
          0,
          -radius,
          near + 0.033,
          "bottom",
          -58,
        ],
      ];
    },
    draw(progress, choice) {
      axle.position.x = travel(progress);
      axle.position.z = guide.position.z = flange ? shift(progress) : 0;
      const revolutions = choice === 1 ? 3 : 1;
      roll(-tau * progress * (flange ? 0 : revolutions));
    },
    caption(progress, choice) {
      if (flange)
        return progress < 0.9
          ? "车轮内侧有一圈凸边。靠得近时，轮缘才帮着限位。"
          : "看，缝隙消失了。轮缘贴到钢轨内侧，挡住了这次横移。";
      if (mode === "slip")
        return choice
          ? "车向前走的距离一样，轮上的标记却多转了几圈。"
          : "正常滚动时，车轮转一圈，车就向前走踏面一圈的长度。";
      return "钢轮的踏面压在钢轨头上。跟着轮面上的小标记，看轮子怎样滚。";
    },
  };
}
