import {
  CatmullRomCurve3,
  EdgesGeometry,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  TubeGeometry,
  Vector3,
} from "@glenzli/markdown-book/three";
import {
  amber,
  marker,
  rim,
  studs,
  ballastSurface,
  bevelBox,
  box,
  cylinder,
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
  tau,
  woodSleepers,
} from "./geometry.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createBogieCurve);
}

// Generic short regional carriage: 16 m body, 10 m between pivot centres.
const radius = 47;
const halfGauge = (1.067 + 0.074) / 2;
const pivotOffset = Math.asin(5 / radius);
const wheelRadius = 0.415;
const carAngle = (progress) => -0.33 + 0.66 * progress;
const centerline = (angle, offset = 0) => [
  (radius - offset) * Math.sin(angle),
  radius - (radius - offset) * Math.cos(angle),
];

function createBogie(parent, metal, gold) {
  const bogie = group(parent);
  const wheels = [];
  const tire = surface(rubber);
  const coilPath = Array.from({ length: 45 }, (_, step) => {
    const t = step / 44;
    return new Vector3(
      0.09 * Math.cos(t * 4 * tau),
      0.22 * t,
      0.09 * Math.sin(t * 4 * tau),
    );
  });
  const coil = new TubeGeometry(new CatmullRomCurve3(coilPath), 44, 0.019, 7);
  for (const z of [-0.485, 0.485]) {
    bevelBox(bogie, metal, 2.56, 0.151, 0.142, 0, 0.67, z);
  }
  bevelBox(bogie, metal, 0.733, 0.223, 1.4, 0, 0.759);
  cylinder(bogie, metal, 0.301, 0.079, 0, 0.889);
  cylinder(bogie, gold, 0.207, 0.178, 0, 0.975);
  for (const z of [-0.515, 0.515]) {
    for (const x of [-0.83, 0.83]) {
      const spring = new Mesh(coil, gold);
      spring.position.set(x, 0.45, z);
      spring.castShadow = true;
      bogie.add(spring);
    }
  }
  for (const x of [-0.945, 0.945]) {
    disc(bogie, metal, 0.062, 2 * halfGauge, x, wheelRadius, 0);
    for (const z of [-halfGauge, halfGauge]) {
      const wheel = group(bogie, x, wheelRadius, z);
      disc(wheel, tire, wheelRadius, 0.121, 0, 0, 0);
      disc(wheel, metal, 0.285, 0.143, 0, 0, 0);
      disc(wheel, metal, 0.084, 0.16, 0, 0, 0);
      bevelBox(bogie, metal, 0.25, 0.148, 0.13, x, 0.51, z * 0.778);
      rim(wheel, metal, 0.386, 0.017, Math.sign(z) * 0.059);
      studs(wheel, gold, 0.134, Math.sign(z) * 0.076, 6, 0.022);
      wheels.push(wheel);
    }
  }
  return { bogie, wheels };
}

function buildCurve(scene, rail) {
  const roadbed = ballastSurface();
  const ties = woodSleepers();
  const clips = surface(0x565c5e, { metalness: 0.39 });
  const poses = [];
  for (let i = -48; i <= 48; i++) {
    const angle = i * 0.0124;
    const [x, z] = centerline(angle);
    const base = box(scene, roadbed, 0.61, 0.16, 2.51, x, -0.25, z);
    const tie = bevelBox(scene, ties, 0.207, 0.105, 1.94, x, -0.13, z);
    base.rotation.y = tie.rotation.y = -angle;
    poses.push([x, z, -angle, 2.38]);
    for (const offset of [-halfGauge, halfGauge]) {
      const [cx, cz] = centerline(angle, offset);
      box(scene, clips, 0.16, 0.031, 0.185, cx, -0.073, cz).rotation.y = -angle;
    }
  }
  scatterBallast(scene, poses);
  for (const offset of [-halfGauge, halfGauge]) {
    railStrip(
      scene,
      rail,
      Array.from({ length: 161 }, (_, i) =>
        centerline(0.602 * (i / 80 - 1), offset),
      ),
    );
  }
}

function createCoach(scene) {
  const car = group(scene);
  const solid = group(car);
  const paint = enamel(0x36657b);
  const roof = surface(ivory);
  const window = glazing();
  const trim = surface(0x65747a, { roughness: 0.42, metalness: 0.35 });
  const ghost = box(
    car,
    surface(0x7cbac2, {
      transparent: true,
      opacity: 0.105,
      depthWrite: false,
      roughness: 0.49,
    }),
    16,
    2.45,
    2.61,
    0,
    2.365,
  );
  ghost.castShadow = false;
  ghost.add(
    new LineSegments(
      new EdgesGeometry(ghost.geometry),
      new LineBasicMaterial({
        color: 0xb9cfd7,
        transparent: true,
        opacity: 0.68,
      }),
    ),
  );
  for (const z of [-0.97, 0.97]) box(car, roof, 16, 0.105, 0.095, 0, 1.102, z);
  bevelBox(solid, paint, 16, 2.16, 2.61, 0, 2.208, 0, 0.123);
  bevelBox(solid, roof, 15.97, 0.235, 2.63, 0, 3.344, 0, 0.056);
  for (const x of [-4.83, 0, 4.83]) {
    bevelBox(solid, roof, 1.54, 0.139, 1.58, x, 3.507);
    for (const z of [-0.45, -0.16, 0.16, 0.45]) {
      box(solid, trim, 1.29, 0.02, 0.03, x, 3.575, z);
    }
  }
  for (const side of [-1, 1]) {
    box(solid, window, 0.03, 0.84, 1.87, side * 8.021, 2.447);
    const z = side * 1.313;
    box(solid, roof, 15.75, 0.097, 0.02, 0, 1.82, z);
    for (const x of [-6.77, -5.08, -3.39, -1.7, 0, 1.7, 3.39, 5.08, 6.77]) {
      box(solid, trim, 1.36, 0.843, 0.027, x, 2.435, z);
      box(solid, window, 1.26, 0.737, 0.029, x, 2.44, z * 1.013);
    }
  }
  return { car, solid, ghost };
}

function createBogieCurve(scene) {
  ground(scene);
  const rail = surface(steel, { metalness: 0.57, roughness: 0.35 });
  buildCurve(scene, rail);
  const metal = surface(steel, { metalness: 0.55, roughness: 0.39 });
  const gold = surface(amber, { metalness: 0.35, roughness: 0.38 });
  const front = createBogie(scene, metal, gold);
  const rear = createBogie(scene, metal, gold);
  const { car, solid, ghost } = createCoach(scene);

  // Compare the chord of the body with each local tangent at its pivot.
  const axes = group(car);
  const railAxis = marker(0xffc355);
  const chord = marker(0xbae7ff);
  for (let x = -6.65; x < 6.8; x += 0.53)
    box(axes, chord, 0.33, 0.023, 0.047, x, 1.078, 0);
  const pointers = [front, rear].map(({ bogie }) => {
    const pointer = group(bogie, 0, 1.126);
    box(pointer, railAxis, 3.31, 0.039, 0.063);
    for (const side of [-1, 1])
      box(
        pointer,
        railAxis,
        0.399,
        0.031,
        0.071,
        1.52,
        0,
        side * 0.107,
      ).rotation.y = side * 0.55;
    cylinder(pointer, railAxis, 0.177, 0.046);
    cylinder(pointer, metal, 0.094, 0.051);
    return pointer;
  });
  function positionBogie({ bogie, wheels }, angle, initialAngle) {
    const [x, z] = centerline(angle);
    bogie.position.set(x, 0, z);
    bogie.rotation.y = -angle;
    for (const wheel of wheels)
      wheel.rotation.z = (-radius * (angle - initialAngle)) / wheelRadius;
    return [x, z];
  }

  return {
    title: "两副转向架各自顺着弯道转",
    seconds: 8,
    stops: [0.24, 0.5, 0.76],
    scale: 0.31,
    previousViews: [2, 0],
    views: [
      {
        name: "跟车俯视",
        from: [0, 17.5, 0.014],
        follow(progress) {
          const [x, z] = centerline(carAngle(progress));
          return [x, 0.85, z + 0.36];
        },
      },
      {
        name: "枢轴近景",
        from: [1.7, 6.43, 2.13],
        dolly: (p, c) => (c ? 1.85 : 1),
        follow: (p) => {
          const [x, z] = centerline(carAngle(p) + pivotOffset);
          return [x, 0.72, z];
        },
      },
      { name: "全景", target: [0, 1.18, 4.3], from: [3.6, 30, 34] },
    ],
    choices: ["透视车厢", "看车壳"],
    choicesLabel: "车身",
    conditions:
      "16米教学客车，前后转向架中心距10米，绕半径47米的弯道。省略轮缘接触和弹簧形变。",
    labels(p, c, v) {
      if (c) return [["车身", car, v === 1 ? 5 : 0, 3.53, 0, "top", -28]];
      if (v === 1)
        return [
          ["枢轴", front.bogie, 0, 1.17, 0, "top", -63],
          ["转向架", front.bogie, 1.1, 0.7, 0.54, "bottom", 42],
        ];
      return [
        ["前转向架", front.bogie, 0, 1.175, 0, "top", 34],
        ["后转向架", rear.bogie, 0, 1.175, 0, "bottom", -24],
      ];
    },
    draw(progress, choice) {
      axes.visible = choice === 0;
      for (const pointer of pointers) pointer.visible = axes.visible;
      const angle = carAngle(progress);
      const [ax, az] = positionBogie(
        rear,
        angle - pivotOffset,
        carAngle(0) - pivotOffset,
      );
      const [bx, bz] = positionBogie(
        front,
        angle + pivotOffset,
        carAngle(0) + pivotOffset,
      );
      car.position.set((ax + bx) / 2, 0, (az + bz) / 2);
      car.rotation.y = -Math.atan2(bz - az, bx - ax);
      solid.visible = choice === 1;
      ghost.visible = choice === 0;
    },
    caption(p, c, v) {
      if (c && v === 1)
        return "枢轴藏在车厢下面。选“透视车厢”，看看车厢和转向架在哪里相连。";
      if (!c && v === 1)
        return "盯住中间的枢轴。转向架可以绕着它，顺着钢轨转一点。";
      if (!c)
        return "浅蓝虚线顺着车身。两支金箭头分别顺着脚下的轨道，指向一样吗？";
      return "前后两副转向架各自沿着脚下的钢轨转，车身连着上方的两处枢轴。";
    },
  };
}
