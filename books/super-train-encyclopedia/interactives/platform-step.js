import { railGauge, steelBogie } from "./electric-car.js";
import {
  bevelBox,
  box,
  concreteSurface,
  cylinder,
  ease,
  enamel,
  glazing,
  ground,
  group,
  marker,
  straightTrack,
  surface,
} from "./geometry.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createPlatform);
}

// Same centerline and platform for both bodies. Only the mini car has a
// sliding sill. The model leaves a visible clearance at full extension.
const edge = 1.78;
const floor = 1.24;
const halfWidths = [1.47, 1.69];
const stopAt = (p) => -5.6 * Math.pow(1 - Math.min(1, p / 0.39), 2);
const reach = (p) => 0.218 * ease(p, 0.425, 0.7);

function platform(scene) {
  const slab = concreteSurface(),
    granite = surface(0x778694);
  const ribs = surface(0xeeba51);
  for (let i = -8; i < 8; i++) {
    const x = 1.45 * (i + 0.5);
    box(scene, slab, 1.44, 0.27, 2.74, x, floor - 0.145, edge + 1.37);
    bevelBox(
      scene,
      granite,
      1.44,
      0.052,
      0.317,
      x,
      floor - 0.024,
      edge + 0.146,
      0.01,
    );
    box(scene, granite, 1.44, 1.31, 0.362, x, 0.325, edge + 0.786);
    box(scene, ribs, 1.44, 0.012, 0.192, x, floor, edge + 0.603);
    for (let j = 0; j < 4; j++)
      box(
        scene,
        ribs,
        1.43,
        0.011,
        0.019,
        x,
        floor + 0.009,
        edge + 0.54 + j * 0.042,
      );
    box(scene, slab, 1.44, 0.046, 0.028, x, floor - 0.296, edge + 0.014);
    if (i % 2 === 0)
      box(scene, granite, 0.21, 0.264, 1.11, x, floor - 0.405, edge + 0.586);
  }
  const line = marker(0xe6f4ff);
  for (let x = -11; x < 11; x += 0.38)
    box(scene, line, 0.235, 0.009, 0.044, x, floor - 0.005, edge + 0.296);
}

function coach(train, mini) {
  const half = halfWidths[mini ? 0 : 1];
  const car = group(train),
    nose = group(car);
  const shell = enamel(mini ? 0xb5c3ca : 0xf3f2ea),
    band = enamel(mini ? 0x366b7b : 0x24538d);
  const dark = surface(0x182735),
    metal = surface(0x85919a, { metalness: 0.53, roughness: 0.36 });
  const seal = surface(0x1a242e),
    window = glazing(),
    interior = surface(0xd3c2a4);
  const trim = surface(0xebaa35, { metalness: 0.34 });
  // Body section in front of the door can be removed, leaving the bogie and
  // sill on the same centerline. The moving panel slides into its own pocket.
  function section(parent, x, length) {
    bevelBox(
      parent,
      shell,
      length,
      0.276,
      half * 2 - 0.057,
      x,
      3.559,
      0,
      0.115,
    );
    bevelBox(
      parent,
      dark,
      length,
      0.21,
      half * 2 - 0.24,
      x,
      floor - 0.169,
      0,
      0.06,
    );
    box(parent, interior, length, 0.066, half * 2 - 0.115, x, floor - 0.035);
    for (const side of [-1, 1]) {
      box(parent, shell, length, 2.25, 0.087, x, 2.339, side * (half - 0.044));
      box(parent, band, length, 0.185, 0.016, x, 1.791, side * (half + 0.002));
      box(parent, band, length, 0.033, 0.015, x, 1.653, side * (half + 0.002));
      bevelBox(
        parent,
        metal,
        length,
        0.361,
        0.12,
        x,
        1.014,
        side * (half - 0.1),
        0.044,
      );
      box(
        parent,
        metal,
        length,
        0.084,
        0.037,
        x,
        floor + 0.042,
        side * (half - 0.1),
      );
      // Reserve the pocket along the doorway for the opened sliding panel.
      if (x < 0) {
        box(
          parent,
          interior,
          length - 1.3,
          2.22,
          0.054,
          x - 0.65,
          2.342,
          side * (half - 0.114),
        );
        bevelBox(
          parent,
          shell,
          length - 1.3,
          0.17,
          0.374,
          x - 0.65,
          3.326,
          side * (half - 0.286),
          0.067,
        );
        box(
          parent,
          marker(0xffefc7),
          length - 1.32,
          0.012,
          0.09,
          x - 0.65,
          3.238,
          side * (half - 0.359),
        );
        for (let row = 0; row < 11; row++) {
          const sx = -3.14 - row * 1.168,
            sz = side * (half - 0.637);
          bevelBox(parent, band, 0.14, 0.91, 0.877, sx, 2.036, sz, 0.058);
          bevelBox(parent, shell, 0.144, 0.172, 0.727, sx, 2.38, sz, 0.051);
          bevelBox(
            parent,
            band,
            0.521,
            0.15,
            0.859,
            sx - 0.216,
            1.645,
            sz,
            0.053,
          );
          box(parent, dark, 0.22, 0.33, 0.47, sx - 0.157, 1.404, sz);
        }
      }
      const n = Math.floor(length / 1.34);
      for (let i = 0; i < n; i++) {
        const center = x - length / 2 + ((i + 0.5) * length) / n;
        if (x < 0 && center < -2) {
          bevelBox(
            parent,
            metal,
            0.921,
            0.73,
            0.057,
            center,
            2.522,
            side * (half - 0.139),
            0.026,
          );
          bevelBox(
            parent,
            window,
            0.864,
            0.654,
            0.053,
            center,
            2.522,
            side * (half - 0.149),
            0.026,
          );
        }
        bevelBox(
          parent,
          seal,
          0.96,
          0.756,
          0.048,
          center,
          2.522,
          side * half,
          0.032,
        );
        bevelBox(
          parent,
          window,
          0.896,
          0.692,
          0.063,
          center,
          2.522,
          side * half,
          0.032,
        );
      }
    }
  }
  section(car, -8.805, 16.31);
  section(nose, 1.815, 2.33);
  box(car, shell, 0.092, 2.23, half * 2 - 0.134, -16.92, 2.339);
  box(car, metal, 0.132, 2.04, 1.16, -16.886, 2.26);
  box(car, window, 0.116, 1.12, 0.73, -16.835, 2.533);
  box(nose, dark, 0.123, 2.18, 2 * half - 0.092, 2.907, 2.33);
  bevelBox(nose, metal, 0.14, 2.03, 1.19, 2.955, 2.253);
  box(nose, window, 0.071, 1.84, 1, 3.042, 2.267);
  box(car, interior, 1.3, 0.075, half * 2 - 0.225, 0, floor - 0.038);
  box(car, dark, 1.3, 0.182, half * 2 - 0.287, 0, 1.062);
  box(car, shell, 1.3, 2.246, 0.108, 0, 2.341, -half + 0.057);
  box(car, window, 0.61, 0.755, 0.053, 0, 2.55, -half + 0.123);
  box(car, shell, 1.3, 0.277, half * 2 - 0.052, 0, 3.555);
  for (const sign of [-1, 1]) {
    const frame = sign > 0 ? nose : car;
    bevelBox(
      frame,
      metal,
      0.079,
      2.2,
      0.108,
      sign * 0.632,
      2.331,
      half - 0.045,
      0.018,
    );
    cylinder(frame, trim, 0.019, 2, sign * 0.577, 2.256, half - 0.334);
    box(frame, seal, 0.032, 2.172, 0.153, sign * 0.58, 2.329, half - 0.108);
  }
  const door = group(car, 0, 0, half - 0.114);
  bevelBox(door, band, 1.157, 2.1, 0.064, 0, 2.312, 0, 0.024);
  bevelBox(door, seal, 0.587, 0.869, 0.079, 0, 2.57, 0, 0.028);
  bevelBox(door, window, 0.528, 0.803, 0.088, 0, 2.57, 0, 0.026);
  box(door, metal, 1.136, 0.136, 0.08, 0, 1.354);
  box(door, trim, 0.036, 0.251, 0.093, 0.458, 2.062);
  const sill = group(car, 0, floor, half);
  bevelBox(sill, metal, 1.287, 0.067, 0.36, 0, -0.042, -0.173, 0.011);
  for (let i = 0; i < 8; i++)
    box(sill, dark, 1.258, 0.009, 0.011, 0, -0.005, -0.043 - 0.029 * i);
  box(sill, trim, 1.292, 0.036, 0.036, 0, -0.018, -0.012);
  box(car, metal, 1.277, 0.016, 0.324, 0, -0.001 + floor, half - 0.178);
  for (let i = 0; i < 7; i++)
    box(
      car,
      seal,
      1.252,
      0.003,
      0.011,
      0,
      floor + 0.008,
      half - 0.036 - 0.038 * i,
    );
  return {
    car,
    sill,
    draw(p, cut) {
      nose.visible = !cut;
      sill.position.z = half + (mini ? reach(p) : 0);
      door.position.x = -1.185 * ease(p, 0.733, 0.944);
    },
  };
}

function createPlatform(scene) {
  ground(scene);
  straightTrack(group(scene, -7), 36, railGauge);
  platform(scene);
  const train = group(scene);
  const trucks = [-14.47, -1.41].map((x) =>
    steelBogie(train, x, { wheelbase: 2.32 }),
  );
  const cars = [coach(train, true), coach(train, false)];
  const ruler = group(train, 0.85, 0.089);
  const cyan = marker(0x7ce8ff);
  box(ruler, cyan, 0.037, 0.036, 1.435);
  for (const side of [-1, 1])
    box(ruler, cyan, 0.052, 0.113, 0.025, 0, 0, side * 0.7175);
  return {
    title: "迷你新干线门下的小踏板",
    seconds: 8,
    stops: [0.41, 0.715],
    scale: 0.77,
    views: [
      {
        name: "门边",
        from: [0.79, 2.75, 2.58],
        follow: (p) => [
          stopAt(p),
          floor + 0.81 * (1 - ease(p, 0.26, 0.53)),
          1.64,
        ],
        dolly: (p) => 2.24 - 1.57 * ease(p, 0.21, 0.53),
      },
      {
        name: "横切面",
        from: [7.68, 0.53, 0.028],
        follow: (p) => [stopAt(p), 1.71, 0.422],
      },
    ],
    choices: ["迷你车", "宽车"],
    choicesLabel: "车体宽度",
    conditions:
      "以山形新干线为例。两车轨距都是 1,435 毫米。车体宽度、站台间隙与踏板行程按教学需要简化。剖面移开了一段车厢。",
    draw(p, c, v) {
      train.position.x = stopAt(p);
      for (const b of trucks) b.roll(train.position.x + 5.6);
      ruler.visible = v === 1;
      cars.forEach(({ car, draw }, i) => {
        car.visible = c === i;
        if (i === c) draw(p, v === 1);
      });
    },
    labels(p, c, v) {
      const half = halfWidths[c];
      const sill = [
        p > 0.436 && !c ? "伸缩踏板" : "门槛",
        cars[c].sill,
        0,
        -0.009,
        -0.025,
        "top",
        -73,
      ];
      if (v === 1)
        return [
          ["轨距", ruler, 0, 0, 0, "bottom", -32],
          [c ? "宽车" : "迷你车", train, -0.86, 2.92, -half, "top", -27],
          ["站台", scene, stopAt(p) + 0.71, floor, edge + 0.51, "bottom", 30],
          sill,
        ];
      return [
        sill,
        ["站台", scene, stopAt(p) + 0.41, floor, edge + 0.128, "bottom", 34],
      ];
    },
    caption(p, c, v) {
      if (v) return "切换两种车身。看浅蓝线，两根钢轨之间的距离变了吗？";
      if (p < 0.39) return "车快停了。找一找，车门下方和站台之间隔着多宽的缝？";
      if (c) return "宽车的门槛离站台近。在模型里，这辆车不用伸出踏板。";
      if (p < 0.425) return "车停稳了。门还关着，先找找门槛上的金边。";
      if (p < 0.705) return "车停稳了。看金色边条，它在往站台那边移。";
      return "小踏板伸出来，缝变窄了。换成宽车比较一下。";
    },
  };
}
