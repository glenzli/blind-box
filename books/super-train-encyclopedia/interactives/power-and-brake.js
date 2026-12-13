import { CatmullRomCurve3, Vector3 } from "@glenzli/markdown-book/three";
import {
  amber,
  ease,
  marker,
  studs,
  pipeThrough,
  bevelBox,
  box,
  connect,
  cylinder,
  disc,
  enamel,
  ground,
  group,
  rubber,
  steel,
  straightTrack,
  surface,
} from "./geometry.js";
import { railGauge, steelBogie } from "./electric-car.js";
import { movingTrace } from "./scene-annotations.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, (scene, { type }) =>
    type === "diesel" ? diesel(scene) : brake(scene),
  );
}

function pipe(parent, finish, r, from, to) {
  const tube = cylinder(parent, finish, r, 1);
  connect(tube, new Vector3(...from), new Vector3(...to));
}

function diesel(scene) {
  ground(scene);
  straightTrack(scene, 20.72, railGauge);
  const car = group(scene);
  const dark = surface(rubber);
  const steelPaint = surface(steel, { metalness: 0.54, roughness: 0.37 });
  const skin = enamel(0xaebdc2);
  const brass = surface(amber, { metalness: 0.48, roughness: 0.38 });
  const enginePaint = enamel(0x774b38);
  const generatorPaint = enamel(0x517988);
  const cablePaint = surface(0x926a3b, { roughness: 0.47 });

  const trucks = [-5.71, 5.71].map((x) => steelBogie(car, x));
  bevelBox(car, dark, 17.3, 0.24, 2.76, 0, 1.12);
  bevelBox(car, skin, 17, 1.77, 0.17, 0, 2.17, -1.31);
  bevelBox(car, skin, 16.91, 0.19, 2.72, 0, 3.025, 0, 0.04);
  const panel = bevelBox(car, skin, 16.92, 1.72, 0.171, 0, 2.13, 1.28);
  for (const x of [-8.28, 8.28]) {
    bevelBox(car, skin, 0.74, 1.77, 2.6, x, 2.16, 0, 0.061);
  }
  bevelBox(car, enginePaint, 3.28, 0.78, 1.34, -2.46, 1.73);
  for (const x of [-3.74, -3.31, -2.88, -2.45, -2.02, -1.59, -1.16]) {
    cylinder(car, steelPaint, 0.158, 0.532, x, 2.232, 0.34);
    cylinder(car, enginePaint, 0.161, 0.533, x, 2.232, -0.34);
  }
  box(car, brass, 3.05, 0.073, 0.074, -2.47, 2.507, 0.35);
  const shaft = group(car, -0.49, 1.95, 0);
  cylinder(shaft, brass, 0.097, 1.09, -0.12).rotation.z = Math.PI / 2;
  box(shaft, steelPaint, 0.11, 0.084, 0.074, -0.27, 0.094, 0);
  const generator = group(car, 0.54, 1.94, 0);
  cylinder(generator, generatorPaint, 0.529, 1.63).rotation.z = Math.PI / 2;
  for (const x of [-0.76, 0, 0.76]) {
    cylinder(generator, steelPaint, 0.553, 0.065, x).rotation.z = Math.PI / 2;
  }
  box(generator, brass, 0.429, 0.212, 0.447, 0.425, 0.554, 0);
  const motor = group(car, 5.71, 0.488, 0.514);
  disc(motor, generatorPaint, 0.288, 0.695, 0, 0, 0);
  for (let i = 0; i < 6; i++)
    disc(motor, steelPaint, 0.302, 0.033, 0, 0, -0.25 + i * 0.082);
  const rotor = group(motor, 0, 0, 0.351);
  disc(rotor, brass, 0.19, 0.046, 0, 0, 0);
  studs(rotor, dark, 0.119, 0.028, 6, 0.024);
  box(rotor, brass, 0.19, 0.047, 0.019, 0.056, 0, 0.037);
  // Vent slats, cylinder covers and bent manifolds make each machine distinct.
  for (let i = 0; i < 7; i++) {
    const x = -3.74 + 0.43 * i;
    bevelBox(car, enginePaint, 0.35, 0.11, 0.47, x, 2.52, 0.352);
    box(car, steelPaint, 0.306, 0.39, 0.035, x, 1.734, 0.676);
    pipeThrough(car, brass, 0.028, [
      [x, 2.35, 0.434],
      [x, 2.29, 0.654],
      [x + 0.067, 2.12, 0.724],
      [x + 0.076, 1.91, 0.717],
    ]);
  }
  for (let i = 0; i < 11; i++) {
    const x = i * 0.141 - 0.175;
    cylinder(generator, steelPaint, 0.543, 0.026, x - 0.54).rotation.z =
      Math.PI / 2;
  }
  for (const x of [-7.5, 7.5]) {
    bevelBox(car, generatorPaint, 1.22, 0.93, 0.06, x, 2.22, 1.378);
    bevelBox(car, dark, 1.021, 0.78, 0.031, x, 2.24, 1.42);
  }
  for (const x of [-6.1, -4.8, 2.18, 3.65, 5.19]) {
    bevelBox(panel, dark, 1.12, 0.89, 0.036, x, 0.09, 0.102);
    for (let i = 0; i < 9; i++)
      box(panel, steelPaint, 1.09, 0.037, 0.035, x, i * 0.09 - 0.268, 0.136);
  }
  const cable = [
    [1.05, 2.42, 0.27],
    [1.47, 1.45, 0.81],
    [5.14, 1.45, 1.39],
    [5.47, 1.18, 1.48],
    [5.63, 0.783, 1.298],
    [5.71, 0.627, 0.887],
  ];
  pipeThrough(car, cablePaint, 0.055, cable);
  const current = movingTrace(
    car,
    new CatmullRomCurve3(
      cable.map(([x, y, z]) => new Vector3(x, y, z + 0.069)),
    ),
    { color: 0x83e9ff, radius: 0.033, arrowSize: 0.096, count: 5 },
  );
  const flywheel = group(car, -0.544, 1.953, 0);
  cylinder(flywheel, brass, 0.301, 0.107).rotation.z = Math.PI / 2;
  box(flywheel, dark, 0.126, 0.096, 0.051, 0, 0, 0.277);
  for (const x of [2.02, 3.88, 6.61]) {
    bevelBox(car, steelPaint, 0.86, 0.64, 0.79, x, 1.65, -0.62);
  }
  return {
    title: "柴油机怎样经电动机推动车轮",
    seconds: 7,
    stops: [0.19, 0.36, 0.67],
    scale: 0.51,
    views: [
      {
        name: "传动剖面",
        follow: (p) => [
          -1.56 + 4.79 * ease(p, 0.19, 0.61),
          1.871 - 0.68 * ease(p, 0.19, 0.61),
          0.62,
        ],
        from: [0.95, 1.08, 7.6],
        dolly: (p) =>
          0.88 + 0.43 * ease(p, 0.15, 0.4) - 0.58 * ease(p, 0.54, 0.88),
      },
      { name: "整车", target: [0, 1.37, 0], from: [5.65, 7.14, 19.7] },
    ],
    choices: ["剖开看", "看外观"],
    choicesLabel: "车身",
    conditions:
      "通用柴油电传动车的教学剖面。箭头表示电能传递方向。轮对原地转动，未模拟行车速度。",
    labels(p, choice, v) {
      if (choice)
        return [
          ["侧板", panel, -0.05, 0, 0.088, "top", -33],
          ["散热格栅", panel, p < 0.34 ? -4.8 : 3.65, 0.09, 0.15, "bottom", 42],
        ];
      const engine = ["柴油机", car, -2.5, 2.25, 0.52, "top", -44];
      const gen = ["发电机", generator, 0, 0.28, 0.46, "top", 64];
      const drive = ["电动机", motor, 0, 0, 0.37, "bottom", 48];
      if (v || (p >= 0.36 && p < 0.48)) return [engine, gen, drive];
      if (p < 0.36)
        return [engine, gen, ["传动轴", shaft, 0, 0, 0.14, "bottom", -51]];
      return [gen, drive, ["电缆", car, 3.72, 1.45, 0.88, "top", -10]];
    },
    draw(p, choice) {
      panel.visible = choice === 1;
      shaft.rotation.x = flywheel.rotation.x = -18 * p;
      const run = Math.max(0, p - 0.4) * 6.5;
      for (const truck of trucks) truck.roll(run);
      rotor.rotation.z = run * 6;
      current.container.visible = !choice && p >= 0.21;
      current.advance(Math.max(0, p - 0.21) * 1.61);
    },
    caption(p, choice) {
      if (choice) return "把侧板打开，找找车里哪两台机器连着同一根轴。";
      return p < 0.21
        ? "柴油机先带转青灰色的发电机。"
        : "发电机把电送到车轴旁的电动机，电动机带动车轮。";
    },
  };
}

function brake(scene) {
  ground(scene);
  straightTrack(scene, 33.3, railGauge);
  const dark = surface(rubber);
  const steelwork = surface(steel, { metalness: 0.49, roughness: 0.4 });
  const pipeMetal = surface(0x337cb6, { metalness: 0.38, roughness: 0.52 });
  const bright = surface(0xe1a646, { roughness: 0.45 });
  const pipeY = 0.533;
  const pipeZ = 1.08;
  const positions = [10.55, 0, -10.55];
  const line = marker(0x5bc5ff);
  const sent = marker(0xffc45a);
  pipe(scene, line, 0.046, [-16, pipeY, pipeZ], [16, pipeY, pipeZ]);
  const wake = box(scene, sent, 1, 0.038, 0.03, 0, pipeY, pipeZ + 0.044);
  const tags = [];
  const front = group(scene);
  bevelBox(front, sent, 0.218, 0.202, 0.223, 0, pipeY, pipeZ);
  const pistons = [];
  for (const [index, x] of positions.entries()) {
    const car = group(scene, x);
    const paint = enamel(index === 0 ? 0x7e403b : 0x5e6872);
    bevelBox(car, dark, 9.88, 0.214, 2.31, 0, 0.972);
    bevelBox(car, paint, 9.57, 1.164, 2.25, 0, 1.628, 0, 0.064);
    bevelBox(car, paint, 9.36, 0.172, 2.19, 0, 2.251, 0, 0.035);
    for (const tx of [-3.05, 3.05]) steelBogie(car, tx);
    for (let i = -4; i <= 4; i++)
      bevelBox(car, steelwork, 0.082, 1.095, 0.049, i * 1.112, 1.627, 1.138);
    for (const y of [1.155, 2.109])
      box(car, dark, 9.53, 0.071, 0.06, 0, y, 1.14);
    const indicator = box(car, sent, 9.37, 0.067, 0.041, 0, 1.271, 1.157);
    const reservoir = cylinder(car, pipeMetal, 0.148, 1.03, 0.72, 0.747, 0.7);
    reservoir.rotation.z = Math.PI / 2;
    for (const x of [0.397, 1.039])
      cylinder(car, steelwork, 0.157, 0.045, x, 0.747, 0.7).rotation.z =
        Math.PI / 2;
    bevelBox(car, pipeMetal, 0.186, 0.175, 0.27, -0.037, 0.696, 0.751);
    pipe(car, pipeMetal, 0.034, [-0.037, 0.696, 0.8], [-0.037, pipeY, pipeZ]);
    pipe(car, pipeMetal, 0.029, [0.2, 0.74, 0.7], [-0.36, 0.74, 0.7]);
    pipe(car, pipeMetal, 0.027, [0.76, 0.746, 0.7], [1.14, pipeY, pipeZ]);
    const actuator = cylinder(car, steelwork, 0.125, 0.55, -0.63, 0.741, 0.69);
    actuator.rotation.z = Math.PI / 2;
    const push = cylinder(car, bright, 0.044, 0.552, -0.98, 0.741, 0.69);
    push.rotation.z = Math.PI / 2;
    const linkage = bevelBox(
      car,
      steelwork,
      0.035,
      0.51,
      0.073,
      -1.25,
      0.615,
      0.69,
    );
    const shoe = bevelBox(
      car,
      bright,
      0.177,
      0.32,
      0.133,
      -1.486,
      0.438,
      railGauge / 2,
    );
    tags.push([car, shoe]);
    bevelBox(linkage, steelwork, 0.26, 0.062, 0.087, -0.11, -0.169, 0.015);
    pistons.push({ push, linkage, shoe, indicator });
  }
  const dropX = (p) => 16 - 32 * Math.max(0, (p - 0.07) / 0.93);
  return {
    title: "每一节车怎样接到刹车信号",
    seconds: 8,
    stops: [0.22, 0.5, 0.66],
    scale: 0.36,
    views: [
      { name: "三节车", target: [0, 0.96, 0], from: [3.6, 5.6, 31.84] },
      {
        name: "制动近景",
        target: [-0.62, 0.56, 0.84],
        from: [0.52, -0.16, 4.012],
      },
    ],
    conditions:
      "经典自动空气制动的教学剖面。黄色标记代表制动管降压消息的位置，不是气团的移动。",
    labels(p, c, v) {
      if (!v)
        return [
          ["降压信号", front, 0, pipeY, pipeZ + 0.1, "bottom", 0],
          [
            p < 0.23
              ? "车头"
              : p < 0.54
                ? "第一节制动"
                : p < 0.84
                  ? "第二节制动"
                  : "第三节制动",
            tags[p < 0.54 ? 0 : p < 0.84 ? 1 : 2][0],
            0,
            1.27,
            1.15,
            "top",
          ],
        ];
      return [
        ["刹车块", tags[1][1], 0, 0, 0.073, "bottom", -53],
        ["储气罐", tags[1][0], 0.72, 0.75, 0.847, "top", 44],
        ["制动管", tags[1][0], 0, pipeY, pipeZ + 0.04, "bottom", 38],
      ];
    },
    draw(p, c, v) {
      const x = dropX(p);
      front.visible = v === 0;
      wake.visible = x < 16;
      wake.position.x = (16 + x) / 2;
      wake.scale.x = 16 - x;
      front.position.x = x;
      for (const [
        index,
        { push, linkage, shoe, indicator },
      ] of pistons.entries()) {
        const apply = Math.max(0, Math.min(1, (positions[index] - x) / 2.45));
        indicator.visible = apply > 0;
        push.position.x = -0.98 - 0.106 * apply;
        linkage.position.x = -1.25 - 0.084 * apply;
        linkage.rotation.z = -0.12 * apply;
        shoe.position.x = -1.335 - 0.176 * apply;
      }
    },
    caption(p, c, v) {
      if (v)
        return p < 0.535
          ? "看中间这节车。刹车块和车轮之间还留着一道缝。"
          : "信号到了。储气罐里的空气推动活塞，把刹车块压向车轮。";
      return p < 0.23
        ? "车头让长管里的压力下降。"
        : "降压信号传到哪一节，那一节就用自己的储气罐压紧刹车块。";
    },
  };
}
