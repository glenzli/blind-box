import {
  ExtrudeGeometry,
  InstancedMesh,
  Matrix4,
  Mesh,
  Shape,
} from "@glenzli/markdown-book/three";
import {
  amber,
  studs,
  rim,
  marker,
  bevelBox,
  box,
  concreteSurface,
  cylinder,
  disc,
  enamel,
  glazing,
  ground,
  group,
  ivory,
  rubber,
  steel,
  straightTrack,
  surface,
  tau,
} from "./geometry.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createRackRail);
}

// ED90-based proportions in metres. The rack tooth profile is schematic.
const gauge = 1.067 + 0.075;
const grade = Math.atan(0.09);
const trackLength = 26;
const bogieCenter = 4.09;
const steelRadius = 0.455;
const toothCount = 20;
const pitch = 0.12;
const step = tau / toothCount;
const pitchRadius = pitch / step;
const rootRadius = pitchRadius - 0.046;
const tipRadius = pitchRadius + 0.036;
const lanes = [-0.104, 0, 0.104];
const rackPitchY = 0.065;
const trainX = (progress) => -5.14 + 10.28 * progress;

function gearShape() {
  const shape = new Shape();
  const tooth = [
    [-0.5, rootRadius],
    [-0.3, rootRadius],
    [-0.168, tipRadius],
    [0.168, tipRadius],
    [0.3, rootRadius],
  ];
  for (let i = 0; i < toothCount; i++) {
    for (const [phase, radius] of tooth) {
      const angle = (i + phase) * step;
      const x = radius * Math.cos(angle);
      const y = radius * Math.sin(angle);
      if (i === 0 && phase === -0.5) shape.moveTo(x, y);
      else shape.lineTo(x, y);
    }
  }
  shape.closePath();
  return shape;
}

function rack(slope, material, metal) {
  box(slope, metal, trackLength - 0.18, 0.081, 0.346, 0, -0.035);
  const tooth = new Shape();
  tooth.moveTo(-0.3 * pitch, 0.005);
  tooth.lineTo(-0.15 * pitch, rackPitchY + 0.036);
  tooth.lineTo(0.15 * pitch, rackPitchY + 0.036);
  tooth.lineTo(0.3 * pitch, 0.005);
  tooth.closePath();
  const geometry = new ExtrudeGeometry(tooth, {
    depth: 0.061,
    bevelSize: 0.003,
    bevelThickness: 0.003,
    bevelSegments: 1,
  });
  const total = 107;
  const matrix = new Matrix4();
  const teeth = new InstancedMesh(
    geometry,
    material,
    (2 * total + 1) * lanes.length,
  );
  for (const [lane, z] of lanes.entries()) {
    for (let i = -total; i <= total; i++) {
      matrix.makeTranslation((i + (lane - 1) / 3) * pitch, 0, z - 0.0305);
      teeth.setMatrixAt(lane * (2 * total + 1) + i + total, matrix);
    }
  }
  teeth.receiveShadow = true;
  slope.add(teeth);
}

function locomotive(slope, brass, metal) {
  const iron = surface(rubber);
  const paint = enamel(0xa33528);
  const pale = enamel(ivory);
  const window = glazing();
  const grille = surface(0x384446, { metalness: 0.46 });
  const loco = group(slope);
  const wheels = [];
  const gears = [];

  const gearGeometry = new ExtrudeGeometry(gearShape(), {
    depth: 0.066,
    bevelSize: 0.004,
    bevelThickness: 0.004,
    bevelSegments: 2,
  });
  for (const pivot of [-bogieCenter, bogieCenter]) {
    bevelBox(loco, metal, 3.0, 0.128, 1.28, pivot, 0.958, 0);
    for (const x of [pivot - 1.1, pivot + 1.1]) {
      disc(loco, metal, 0.073, gauge, x, steelRadius, 0);
      for (const z of [-gauge / 2, gauge / 2]) {
        const wheel = group(loco, x, steelRadius, z);
        disc(wheel, iron, steelRadius, 0.145, 0, 0, 0);
        disc(wheel, metal, 0.342, 0.161, 0, 0, 0);
        disc(wheel, metal, 0.093, 0.178, 0, 0.129, 0);
        wheels.push(wheel);
        bevelBox(loco, iron, 0.266, 0.342, 0.18, x, 0.614, z * 0.83);
        cylinder(loco, metal, 0.08, 0.224, x, 0.813, z * 0.84);
      }
    }
    disc(loco, metal, 0.083, 0.605, pivot, rackPitchY + pitchRadius, 0);
    for (const [lane, z] of lanes.entries()) {
      const gear = group(loco, pivot, rackPitchY + pitchRadius, z);
      const mesh = new Mesh(gearGeometry, brass);
      mesh.position.z = -0.033;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      gear.add(mesh);
      disc(gear, metal, 0.122, 0.078, 0, 0, 0);
      if (lane === 2) {
        rim(gear, metal, 0.297, 0.013, 0.037);
        studs(gear, metal, 0.212, 0.046, 8, 0.031);
        box(gear, marker(0xffedac), 0.039, 0.197, 0.009, 0, 0.265, 0.04);
        for (let i = 0; i < 5; i++) {
          const a = (i * tau) / 5;
          disc(
            gear,
            iron,
            0.033,
            0.015,
            Math.cos(a) * 0.153,
            Math.sin(a) * 0.153,
            0.045,
          );
        }
      }
      gears.push({ gear, rackOffset: ((lane - 1) * pitch) / 3 });
    }
  }

  bevelBox(loco, iron, 13.42, 0.228, 1.96, 0, 1.128);
  bevelBox(loco, paint, 12.14, 1.97, 2.06, 0, 2.209, 0, 0.093);
  bevelBox(loco, pale, 11.98, 0.213, 2.042, 0, 3.294, 0, 0.055);
  for (const side of [-1, 1]) {
    const z = side * 1.043;
    box(loco, pale, 11.86, 0.127, 0.02, 0, 2.04, z);
    for (const x of [-4.52, 4.52]) {
      box(loco, iron, 1.03, 0.77, 0.029, x, 2.648, z);
      box(loco, window, 0.95, 0.686, 0.041, x, 2.65, z * 1.017);
    }
    for (const center of [-2.97, -1.03, 1.03, 2.97]) {
      box(loco, grille, 1.31, 0.736, 0.035, center, 2.53, z);
      for (let i = -5; i <= 5; i++) {
        box(
          loco,
          metal,
          0.027,
          0.672,
          0.024,
          center + i * 0.105,
          2.53,
          z * 1.025,
        );
      }
    }
    for (const x of [-6.48, 6.48]) {
      cylinder(loco, metal, 0.038, 0.74, x, 1.61, side * 0.91);
      box(loco, metal, 0.48, 0.053, 0.07, x, 1.964, side * 0.91);
      box(loco, metal, 0.22, 0.098, 0.28, x, 0.934, side * 0.67);
    }
    box(loco, grille, 0.033, 0.743, 1.543, side * 6.088, 2.635);
    box(loco, window, 0.045, 0.618, 1.418, side * 6.116, 2.665);
    bevelBox(loco, iron, 0.44, 0.137, 0.222, side * 6.925, 1.048);
  }
  for (const x of [-2.93, 2.93]) {
    bevelBox(loco, grille, 1.62, 0.089, 1.32, x, 3.46);
    box(loco, metal, 1.25, 0.052, 0.065, x, 3.54, -0.31);
    box(loco, metal, 1.25, 0.052, 0.065, x, 3.54, 0.31);
    box(loco, metal, 0.824, 0.042, 0.068, x, 3.58);
  }
  return { loco, wheels, gears };
}

function createRackRail(scene) {
  const brass = surface(amber, { metalness: 0.47, roughness: 0.38 });
  const metal = surface(steel, { metalness: 0.61, roughness: 0.37 });
  const concrete = concreteSurface();
  const foundation = -1.88;
  ground(scene, foundation);
  const slope = group(scene);
  slope.rotation.z = grade;
  straightTrack(slope, trackLength, gauge);
  bevelBox(slope, concrete, trackLength + 0.16, 0.17, 2.18, 0, -0.42);
  for (let x = -11.2; x <= 11.3; x += 2.8) {
    const height = x * Math.sin(grade) - 0.48 - foundation;
    box(
      scene,
      concrete,
      0.49,
      height + 0.08,
      1.42,
      x * Math.cos(grade),
      foundation + height / 2,
    );
  }
  rack(slope, surface(0xb79161, { metalness: 0.58, roughness: 0.39 }), metal);
  const { loco, wheels, gears } = locomotive(slope, brass, metal);

  return {
    title: "齿轮咬住山坡上的齿条",
    seconds: 12,
    stops: [0.22, 0.46, 0.72],
    scale: 0.47,
    views: [
      {
        name: "啮合近景",
        from: [0.57, 0.69, 3.66],
        follow(progress) {
          const x = trainX(progress) + bogieCenter;
          return [x * Math.cos(grade), x * Math.sin(grade) + 0.48, 0.18];
        },
      },
      { name: "整车", target: [0, 1.26, 0], from: [3.8, 7.8, 23] },
      {
        name: "齿尖特写",
        from: [0.066, 0.149, 1.416],
        follow: (p) => {
          const x = trainX(p) + bogieCenter;
          return [x * Math.cos(grade), x * Math.sin(grade) + 0.269, 0.109];
        },
      },
    ],
    conditions:
      "以 ED90 的外廓和轮组比例、井川线 90‰ 坡度，以及三排错齿的阿布特式齿条组织模型。齿形与传动内部从简。",
    labels(p, c, v) {
      if (v === 1)
        return [
          ["齿轮", loco, bogieCenter, 0.46, 0.141, "bottom", 24],
          ["机车", loco, -2, 3.31, 0.62, "top", -26],
        ];
      return [
        ["齿轮", loco, bogieCenter, 0.437, 0.15, "top", -57],
        ["齿条", loco, bogieCenter + 0.287, 0.075, 0.135, "bottom", 61],
      ];
    },
    draw(progress) {
      const x = trainX(progress);
      loco.position.x = x;
      for (const { gear, rackOffset } of gears) {
        gear.rotation.z =
          -Math.PI / 2 +
          step / 2 -
          (x + gear.position.x - rackOffset) / pitchRadius;
      }
      for (const wheel of wheels)
        wheel.rotation.z = -(x - trainX(0)) / steelRadius;
    },
    caption() {
      return "金色齿轮和三排错开的齿条咬合，钢轮仍在两边托住车身。";
    },
  };
}
