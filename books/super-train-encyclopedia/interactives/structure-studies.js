import {
  CatmullRomCurve3,
  Mesh,
  TubeGeometry,
  Vector3,
} from "@glenzli/markdown-book/three";
import {
  amber,
  ease,
  marker,
  rim,
  studs,
  ballastSurface,
  bevelBox,
  box,
  concreteSurface,
  cylinder,
  disc,
  enamel,
  ground,
  group,
  railStrip,
  rubber,
  scatterBallast,
  steel,
  straightTrack,
  surface,
  tau,
  woodSleepers,
} from "./geometry.js";
import { carShell, coupler, railGauge, steelBogie } from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

const studies = { layers, suspension, cant, coupling };

export function mount(context) {
  return mountMechanism(context, (scene, { type }) => studies[type](scene));
}

function smooth(x) {
  return x * x * (3 - 2 * x);
}

function layers(scene) {
  ground(scene, -1.2);
  const trackLength = 4.55;
  const subgrade = surface(0x775d47, { roughness: 0.94 });
  const formation = concreteSurface();
  const metal = surface(steel, { metalness: 0.48, roughness: 0.37 });
  const dark = surface(rubber);
  const sleepers = woodSleepers();
  bevelBox(scene, subgrade, trackLength + 0.09, 0.48, 3.13, 0, -0.953);
  const base = group(scene, 0, -0.633);
  bevelBox(base, formation, trackLength + 0.04, 0.16, 2.86, 0, 0);
  const bed = group(scene);
  bevelBox(bed, ballastSurface(), trackLength, 0.3, 2.61, 0, -0.415);
  const ties = group(scene);
  const stones = [];
  for (let x = -2.03; x <= 2.15; x += 0.56) {
    bevelBox(ties, sleepers, 0.217, 0.148, 2.36, x, -0.186, 0, 0.025);
    stones.push([x, 0, 0, 2.51]);
  }
  // Scatter uses the rail datum; move its stones down to the ballast surface.
  scatterBallast(group(bed, 0, -0.089), stones);
  const rails = group(scene);
  for (const z of [-railGauge / 2, railGauge / 2]) {
    box(rails, metal, trackLength, 0.046, 0.075, 0, -0.023, z);
    box(rails, metal, trackLength, 0.05, 0.032, 0, -0.071, z);
    box(rails, metal, trackLength, 0.023, 0.136, 0, -0.106, z);
    disc(rails, dark, 0.439, 0.122, -0.72, 0.439, z);
    disc(rails, metal, 0.339, 0.15, -0.72, 0.439, z);
    disc(rails, metal, 0.083, 0.19, -0.72, 0.439, z);
    const wheel = group(rails, -0.72, 0.439, z);
    rim(wheel, metal, 0.406, 0.023, 0.057);
    studs(wheel, dark, 0.204, 0.079, 8, 0.028);
  }
  disc(rails, metal, 0.059, railGauge, -0.72, 0.439, 0);
  return {
    title: "钢轨下面有几层",
    seconds: 5,
    stops: [0.32, 0.59, 0.79],
    views: [
      {
        name: "剖面",
        follow: (p) => [0, -0.24 + 0.56 * ease(p), 0],
        from: [4.48, 2.61, 7.26],
      },
      {
        name: "轨道正面",
        from: [8.36, 0.6, 0.13],
        follow: (p) => [0, -0.24 + 0.56 * ease(p), 0],
      },
    ],
    conditions:
      "典型碎石道床及地基的教学剖面。尺寸用于观察层次，无施工或载重含义。",
    labels(p, c, v) {
      if (v)
        return [
          ["钢轨", rails, 2.27, -0.01, 0.75, "top", -27],
          ["轨枕", ties, 1.91, -0.17, -0.86, "top", 34],
          ["碎石道砟", bed, 2.27, -0.41, 0.14, "bottom", -18],
          ["地基", scene, 2.29, -0.96, -1.02, "bottom", 55],
        ];
      if (p < 0.24)
        return [
          ["钢轨", rails, 0.76, 0, 0.755, "top", 52],
          ["轨枕", ties, -1.47, -0.129, 1.1, "bottom", -56],
        ];
      return [
        ["轨枕", ties, 1.33, -0.117, 1.12, "top", 64],
        ["钢轨", rails, -1.76, 0, 0.75, "top", -39],
        ["碎石道砟", bed, -1.36, -0.377, 1.31, "bottom", -38],
        ["地基", scene, 1.024, -0.958, 1.57, "bottom", 38],
      ];
    },
    draw(p) {
      // Open one interface at a time. Upper layers rise together.
      const t = ease(p, 0.68, 1);
      base.position.y = -0.633 + 0.18 * t;
      bed.position.y = 0.31 * ease(p, 0.41, 0.8) + 0.18 * t;
      ties.position.y = bed.position.y + 0.39 * ease(p, 0.21, 0.62);
      rails.position.y = ties.position.y + 0.48 * ease(p, 0, 0.36);
    },
    caption(p) {
      return p < 0.12
        ? "钢轮的重量先压到钢轨上。"
        : "从上往下找：钢轨、轨枕、碎石道砟、垫层和地基。";
    },
  };
}

function suspension(scene) {
  ground(scene);
  const steelwork = surface(steel, { metalness: 0.58, roughness: 0.39 });
  const deck = surface(0x456777);
  const gold = surface(amber, { metalness: 0.38, roughness: 0.4 });
  const tires = surface(rubber);
  const hump = (x) => Math.max(0, 1 - (x / 0.82) ** 2) ** 2 * 0.077;
  const sleepers = woodSleepers();
  box(scene, ballastSurface(), 13.08, 0.16, 2.53, 0, -0.26);
  for (let x = -6.2; x < 6.3; x += 0.58) {
    bevelBox(scene, sleepers, 0.204, 0.115, 2.15, x, hump(x) - 0.14);
  }
  for (const side of [-1, 1]) {
    railStrip(
      scene,
      steelwork,
      Array.from({ length: 163 }, (_, i) => {
        const x = -6.5 + (13 * i) / 162;
        return [x, (railGauge * side) / 2, 0.037, hump(x)];
      }),
    );
  }
  const underframe = group(scene);
  const suspendedBody = group(underframe);
  bevelBox(suspendedBody, deck, 7.15, 0.276, 2.73, 0, 1.181, 0);
  bevelBox(
    suspendedBody,
    enamel(0xc0cad0),
    6.92,
    1.42,
    2.73,
    0,
    2.01,
    0,
    0.096,
  );
  const glass = surface(0x3c5867, { metalness: 0.23, roughness: 0.39 });
  for (const z of [-1.376, 1.376]) {
    for (const x of [-2.46, -1.22, 0, 1.22, 2.46]) {
      box(suspendedBody, glass, 0.93, 0.451, 0.022, x, 2.25, z);
    }
  }
  const frame = group(underframe, 0, 0.75);
  bevelBox(frame, steelwork, 2.81, 0.142, 1.34);
  for (const z of [-0.913, 0.913])
    bevelBox(frame, deck, 2.63, 0.142, 0.124, 0, 0, z);
  for (const x of [-0.72, 0.72])
    bevelBox(frame, steelwork, 0.203, 0.097, 1.92, x, 0, 0);
  const springPath = new CatmullRomCurve3(
    Array.from({ length: 60 }, (_, i) => {
      const t = i / 59;
      return new Vector3(
        0.116 * Math.cos(t * 5 * tau),
        t,
        0.116 * Math.sin(t * 5 * tau),
      );
    }),
  );
  const coil = new TubeGeometry(springPath, 59, 0.024, 8);
  const springs = [];
  for (const x of [-0.73, 0.73]) {
    for (const z of [-0.63, 0.63]) {
      const spring = new Mesh(coil, gold);
      spring.position.set(x, 0.805, z);
      spring.castShadow = true;
      underframe.add(spring);
      springs.push(spring);
    }
  }
  const dark = surface(0x343c4a);
  const dampers = [];
  for (const side of [-1, 1]) {
    const x = side * 0.46,
      z = 0.79;
    cylinder(suspendedBody, steelwork, 0.031, 0.214, x, 0.96, z);
    const tube = cylinder(underframe, dark, 0.064, 0.169, x, 0.864, z);
    dampers.push(tube);
    if (side > 0)
      for (const y of [1.55, 1.68])
        box(suspendedBody, deck, 6.84, 0.039, 0.025, 0, y, 1.372);
  }
  const axles = [-1.02, 1.02].map((x) => {
    const axle = group(underframe, x, 0.425);
    disc(axle, steelwork, 0.061, railGauge, 0, 0, 0);
    const wheels = [-railGauge / 2, railGauge / 2].map((z) => {
      const wheel = group(axle, 0, 0, z);
      const boss = group(axle, 0, 0, z + Math.sign(z) * 0.14);
      bevelBox(boss, deck, 0.251, 0.382, 0.12, 0, 0.144, 0);
      disc(boss, dark, 0.124, 0.145, 0, 0, 0);
      disc(boss, steelwork, 0.088, 0.156, 0, 0, 0);
      disc(wheel, tires, 0.425, 0.127, 0, 0, 0);
      disc(wheel, steelwork, 0.311, 0.158, 0, 0, 0);
      disc(wheel, steelwork, 0.056, 0.177, 0.1, 0.13, 0);
      rim(wheel, steelwork, 0.382, 0.019, 0.054);
      studs(wheel, dark, 0.21, 0.085, 7, 0.021);
      return wheel;
    });
    return { axle, wheels };
  });
  const move = (p) => -2.26 + 4.52 * p;

  return {
    title: "轮子颠一下，车厢为什么只轻轻晃",
    seconds: 7,
    stops: [0.274, 0.5, 0.726],
    views: [
      {
        name: "弹簧近景",
        from: [0.69, 0.14, 3.18],
        follow: (p) => [move(p), 0.798, 0.59],
      },
      { name: "侧视", target: [0, 0.87, 0], from: [0, 1.46, 10.0] },
    ],
    conditions:
      "只展示一段车体和一副转向架。轻微抬高轨面以看清相对位移，车厢和车轮用教学轨迹表示。",
    labels(p, c, v) {
      const side = p < 0.5 ? 1 : -1;
      return [
        ["弹簧", underframe, 0.73 * side, 0.93, 0.724, "top", side * 50],
        ["减振器", underframe, 0.46 * side, 0.89, 0.824, "top", -side * 69],
        ["车轮", axles[p < 0.5 ? 1 : 0].axle, 0, 0, 0.844, "bottom", side * 34],
      ];
    },
    draw(p) {
      const x = move(p);
      const rear = hump(x - 1.02);
      const front = hump(x + 1.02);
      const average = (front + rear) / 2;
      const bodyMotion = 0.17 * (hump(x + 0.81) + hump(x - 1.23));
      underframe.position.x = x;
      for (const [index, { axle, wheels }] of axles.entries()) {
        axle.position.y = 0.425 + (index ? front : rear);
        for (const wheel of wheels) wheel.rotation.z = -x / 0.425;
      }
      frame.position.y = 0.75 + average;
      frame.rotation.z = Math.atan2(front - rear, 2.04);
      suspendedBody.position.y = bodyMotion;
      const frameLift = (x) => average + ((front - rear) * x) / 2.04;
      for (const damper of dampers)
        damper.position.y = 0.864 + frameLift(damper.position.x);
      for (const spring of springs) {
        const near = frameLift(spring.position.x);
        spring.position.y = 0.805 + near;
        spring.scale.y = 0.243 + bodyMotion - near;
      }
    },
    caption(p) {
      if (p < 0.1) return "前轮快碰到小坡了。盯住它上面的金色弹簧。";
      return "车轮先抬高，弹簧短了一点，车厢只挪动了一小段。";
    },
  };
}

function cant(scene) {
  ground(scene, -0.72);
  const surfaceLevel = group(scene);
  straightTrack(surfaceLevel, 8.6, railGauge);
  const car = carShell(surfaceLevel, { length: 7.6 });
  // A representative cross-section segment, with the front bogie inside the cropped car.
  car.position.x = -0.82;
  for (const x of [-2.94, 1.42]) steelBogie(surfaceLevel, x);
  const level = marker(0xaae0f6);
  const raised = marker();
  for (let i = -10; i <= 10; i++)
    box(scene, level, 0.02, 0.014, 0.135, 4.415, 0, i * 0.208);
  box(surfaceLevel, raised, 0.021, 0.017, 2.73, 4.412, 0, 0);
  const sideZ = railGauge / 2;
  return {
    title: "弯道外轨为什么高一点",
    seconds: 4,
    stops: [0.5],
    views: [
      { name: "轨面正视", target: [0.9, 1.37, 0], from: [10.4, 0.93, 0.032] },
      { name: "车侧", target: [0.1, 1.21, 0], from: [4.1, 3.6, 9.46] },
    ],
    choices: ["有超高", "两轨等高"],
    choicesLabel: "轨面",
    conditions:
      "只展示普通车在弯道处的一个横截面区段。外轨最高抬高约 110 毫米，车身和轨面一同小角度倾斜。",
    labels(p, c, v) {
      return [
        ["外轨", surfaceLevel, 4.32, 0, sideZ, "bottom", -70],
        ["内轨", surfaceLevel, 4.32, 0, -sideZ, "bottom", 74],
      ];
    },
    draw(p, choice) {
      surfaceLevel.rotation.x = choice
        ? 0
        : -smooth(p) * Math.asin(0.11 / railGauge);
      surfaceLevel.position.y = -sideZ * Math.sin(surfaceLevel.rotation.x);
    },
    caption(p, choice) {
      if (choice || p < 0.2) return "先看看，地面和两根钢轨各在什么高度。";
      return "外侧钢轨更高，车身也朝弯心一侧倾了一点。";
    },
  };
}

function coupling(scene) {
  ground(scene);
  straightTrack(scene, 38, railGauge);
  const first = group(scene, 5.46);
  const second = group(scene, -5.46);
  carShell(first, { length: 10.3, color: 0x729194 });
  carShell(second, { length: 10.3, color: 0x625979 });
  const linkA = coupler(first, -5.15, 0.815);
  const linkB = coupler(second, 5.15, 0.815);
  const trucks = [first, second].map((car) =>
    [-3.09, 3.09].map((x) => steelBogie(car, x)),
  );
  const separation = 0.077;
  const tension = group(scene);
  const force = marker();
  for (const side of [-1, 1]) {
    const arrow = group(tension, side * 0.411, 0.838, 0.25);
    if (side < 0) arrow.rotation.y = Math.PI;
    box(arrow, force, 0.32, 0.021, 0.019);
    for (const sign of [-1, 1])
      box(arrow, force, 0.108, 0.021, 0.019, 0.124, sign * 0.029).rotation.z =
        -sign * 0.62;
  }
  const leadDistance = (p) =>
    p <= 0.27
      ? separation * smooth(p / 0.27)
      : separation + (2.1 - separation) * smooth((p - 0.27) / 0.73);
  return {
    title: "车钩怎样把拉力传给后车",
    seconds: 5,
    stops: [0.14, 0.27, 0.52],
    scale: 0.58,
    views: [
      {
        name: "车钩近景",
        from: [0.12, -0.026, 2.12],
        follow: (p) => [leadDistance(p) - 0.035, 0.792, 0.11],
      },
      { name: "两辆车", target: [1.63, 1.22, 0.0], from: [6.15, 7.5, 23.76] },
    ],
    conditions:
      "两辆通用教学车辆。用厘米量级的纵向活动量表现拉紧的先后，不模拟车钩材料或列车纵向振动。",
    labels(p, c, v) {
      if (v)
        return [
          ["前车", first, 0, 3.73, 0, "top", 28],
          ["后车", second, 0, 3.73, 0, "top", -36],
        ];
      return [
        [p < 0.27 ? "车钩" : "车钩拉紧", linkB, 0.21, 0, 0.187, "bottom", -66],
        ["前车", first, -5.13, 0.988, 1.08, "top", 26],
      ];
    },
    draw(p) {
      const travel = leadDistance(p);
      const back = Math.max(0, travel - separation);
      first.position.x = 5.46 + travel;
      second.position.x = -5.46 + back;
      const extension = (travel - back) / 2;
      tension.visible = p >= 0.27;
      tension.position.x = travel - extension;
      linkA.position.x = -5.15 - extension;
      linkB.position.x = 5.15 + extension;
      for (const truck of trucks[0]) truck.roll(travel);
      for (const truck of trucks[1]) truck.roll(back);
    },
    caption(p) {
      return p < 0.27
        ? "前车先走，车钩的活动间隙逐渐用尽。"
        : "车钩拉紧之后，后车也被拉着向前走。";
    },
  };
}
