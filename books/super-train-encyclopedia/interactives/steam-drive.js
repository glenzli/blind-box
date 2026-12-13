import {
  CanvasTexture,
  CylinderGeometry,
  DoubleSide,
  Mesh,
  MeshBasicMaterial,
  Sprite,
  SpriteMaterial,
  TorusGeometry,
  Vector3,
} from "@glenzli/markdown-book/three";
import {
  bevelBox,
  studs,
  pipeThrough,
  marker,
  box,
  connect,
  cylinder,
  disc,
  enamel,
  ground,
  group,
  straightTrack,
  surface,
  tau,
  woodSleepers,
} from "./geometry.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createRocket);
}

// 1829 Rainhill arrangement. Dimensions are in metres.
const gauge = 1.435;
const axleX = 0.43;
const driverRadius = (56.5 * 0.0254) / 2;
const rearRadius = (30 * 0.0254) / 2;
const rearAxle = axleX - 2.185;
const boreRadius = (8 * 0.0254) / 2;
const crankRadius = (17 * 0.0254) / 2;
const cylinderInclination = (35 * Math.PI) / 180;
const cylinderYaw = Math.PI - cylinderInclination;

function horizontalCylinder(parent, material, radius, length, x, y, z = 0) {
  const mesh = cylinder(parent, material, radius, length, x, y, z);
  mesh.rotation.z = -Math.PI / 2;
  return mesh;
}

function fixedRod(parent, material, radius, first, second) {
  const rod = cylinder(parent, material, radius, 1);
  connect(rod, new Vector3(...first), new Vector3(...second));
  return rod;
}

function ring(parent, material, radius, thickness, x, y, z, vertical = false) {
  const mesh = new Mesh(new TorusGeometry(radius, thickness, 8, 56), material);
  mesh.position.set(x, y, z);
  parent.add(mesh);
  if (vertical) mesh.rotation.y = Math.PI / 2;
  return mesh;
}

function wheel(parent, x, z, radius, hub, tread, count) {
  const rim = group(parent, x, radius, z);

  ring(rim, tread, radius - 0.035, 0.035, 0, 0, 0);
  ring(rim, hub, radius - 0.061, 0.018, 0, 0, 0.031);
  ring(rim, hub, radius - 0.052, 0.018, 0, 0, -0.032);
  for (let i = 0; i < count; i++) {
    const phase = (i * tau) / count;
    const spoke = bevelBox(
      rim,
      hub,
      radius * 0.84,
      radius * 0.061,
      0.038,
      radius * 0.5 * Math.cos(phase),
      radius * 0.5 * Math.sin(phase),
    );
    spoke.rotation.z = phase;
  }
  disc(rim, hub, radius * 0.19, 0.14, 0, 0, 0);
  disc(rim, tread, radius * 0.103, 0.151, 0, 0, 0);
  studs(rim, tread, radius * 0.146, Math.sign(z) * 0.077, 6, 0.015);
  const tyre = new Mesh(
    new CylinderGeometry(radius, radius, 0.09, 68, 1, true),
    tread,
  );
  tyre.rotation.x = Math.PI / 2;
  rim.add(tyre);
  return rim;
}

function chimneyExhaust(parent) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const context = canvas.getContext("2d");
  const mist = context.createRadialGradient(32, 32, 4, 32, 32, 32);
  mist.addColorStop(0, "rgba(244,247,246,0.86)");
  mist.addColorStop(0.52, "rgba(225,240,245,0.38)");
  mist.addColorStop(1, "rgba(225,240,245,0)");
  context.fillStyle = mist;
  context.fillRect(0, 0, 64, 64);
  const texture = new CanvasTexture(canvas);
  const wisps = Array.from({ length: 9 }, () => {
    const particle = new Sprite(
      new SpriteMaterial({
        map: texture,
        opacity: 0,
        transparent: true,
        depthWrite: false,
      }),
    );
    parent.add(particle);
    return particle;
  });
  return (progress) => {
    for (const [index, wisp] of wisps.entries()) {
      const age = (progress * 2.15 + index / wisps.length) % 1;
      const curl = index * 2.4 + age * 7.3;
      wisp.position.set(
        0.81 - 0.63 * age + 0.18 * age * Math.sin(curl),
        4.55 + 0.8 * age,
        0.14 * age * Math.cos(curl),
      );
      wisp.scale.setScalar(0.18 + 0.71 * age);
      wisp.material.opacity = 0.2 * Math.sin(Math.PI * age);
    }
  };
}

function tender(scene, iron, steel) {
  const wood = woodSleepers();
  const wagon = group(scene, -3.85);
  bevelBox(wagon, wood, 2.14, 0.155, 1.67, 0, 0.685);
  bevelBox(wagon, wood, 2.16, 0.43, 0.095, 0, 0.966, 0.78);
  bevelBox(wagon, wood, 2.16, 0.43, 0.095, 0, 0.966, -0.78);
  for (const x of [-0.99, 0.99]) {
    bevelBox(wagon, wood, 0.13, 0.47, 1.62, x, 0.941);
  }
  for (const x of [-0.76, 0.76]) {
    disc(wagon, iron, 0.052, 1.57, x, 0.367, 0);
    for (const z of [-gauge / 2, gauge / 2]) {
      wheel(wagon, x, z, 0.367, iron, steel, 9);
      bevelBox(wagon, iron, 0.17, 0.18, 0.084, x, 0.52, z * 1.11);
    }
  }
  const barrel = horizontalCylinder(wagon, wood, 0.515, 1.08, -0.34, 1.28);
  barrel.rotation.set(Math.PI / 2, 0, 0);
  for (const z of [-0.47, -0.28, 0.28, 0.47]) {
    disc(wagon, iron, 0.519, 0.044, -0.34, 1.28, z);
  }
  for (const side of [-1, 1]) {
    for (const x of [-0.88, -0.4, 0.13, 0.63, 0.92]) {
      bevelBox(wagon, iron, 0.045, 0.49, 0.045, x, 0.95, side * 0.838);
    }
  }
  fixedRod(scene, steel, 0.035, [-2.3, 0.68, 0], [-2.77, 0.68, 0]);
}

function nearSideDrive(engine, z, open, materials) {
  const { iron, steel, brass, machined } = materials;
  const aligned = group(engine, axleX, driverRadius, z);
  aligned.rotation.z = cylinderYaw;
  const rodLength = 1.24;
  const pistonRodLength = 0.58;
  const barrelBack = 1.53;
  const barrelEnd = 2.12;
  const barrelCenter = (barrelBack + barrelEnd) / 2;
  const barrel = new Mesh(
    new CylinderGeometry(
      0.126,
      0.126,
      barrelEnd - barrelBack,
      40,
      1,
      true,
      open ? Math.PI / 2 : 0,
      open ? Math.PI : tau,
    ),
    iron,
  );
  barrel.rotation.z = -Math.PI / 2;
  barrel.position.x = barrelCenter;
  barrel.castShadow = true;
  aligned.add(barrel);

  // The cut face shows the bore wall and both end flanges.
  if (open) {
    const bore = new Mesh(
      new CylinderGeometry(
        boreRadius,
        boreRadius,
        barrelEnd - barrelBack,
        40,
        1,
        true,
        Math.PI / 2,
        Math.PI,
      ),
      surface(0x6c777e, { side: DoubleSide, roughness: 0.39, metalness: 0.47 }),
    );
    bore.rotation.z = -Math.PI / 2;
    bore.position.x = barrelCenter;
    aligned.add(bore);
    for (const y of [-0.116, 0.116]) {
      box(
        aligned,
        machined,
        barrelEnd - barrelBack,
        0.014,
        0.022,
        barrelCenter,
        y,
        0.013,
      );
    }
  }
  for (const x of [barrelBack, barrelEnd]) {
    horizontalCylinder(aligned, iron, 0.145, 0.043, x, 0);
    for (let i = 0; i < 8; i++) {
      const a = (i * tau) / 8;
      horizontalCylinder(
        aligned,
        machined,
        0.014,
        0.016,
        x + 0.026,
        Math.cos(a) * 0.126,
        Math.sin(a) * 0.126,
      );
    }
  }
  for (const y of [-0.058, 0.058]) {
    bevelBox(aligned, steel, 0.58, 0.035, 0.084, 1.23, y, -0.022);
  }
  const pistonGold = surface(0xffb338, {
    metalness: 0.41,
    roughness: 0.23,
    emissive: 0xdb710a,
    emissiveIntensity: 0.33,
  });
  const piston = horizontalCylinder(
    aligned,
    pistonGold,
    boreRadius * 0.97,
    0.057,
    0,
    0,
  );
  const seal = horizontalCylinder(
    aligned,
    steel,
    boreRadius * 0.99,
    0.012,
    0,
    0,
  );
  const pistonRod = horizontalCylinder(
    aligned,
    machined,
    0.028,
    pistonRodLength,
    0,
    0,
  );
  const block = bevelBox(aligned, machined, 0.131, 0.106, 0.14, 0, 0);
  const crankPin = disc(aligned, machined, 0.078, 0.091, 0, 0, 0.051);
  const crank = group(aligned);
  const mainRod = group(aligned);
  // Build the crank boss out to the wheel and the pin through the rod eye.
  disc(crank, steel, 0.077, 0.175, 0, 0, -0.034);
  disc(crank, brass, 0.063, 0.102, 0, 0, 0.082);
  disc(crank, iron, 0.039, 0.038, 0, 0, 0.13);
  disc(block, brass, 0.048, 0.09, 0, 0, 0.081);
  disc(block, steel, 0.026, 0.035, 0, 0, 0.124);
  const orbit =
    open && ring(aligned, marker(0xf7c973), crankRadius, 0.0026, 0, 0, 0.019);
  const trace = group(aligned);
  const beam = marker(0xd0fcff);
  for (const offset of [-0.012, 0.012]) {
    const mark = box(trace, beam, 0.041, 0.005, 0.004, 0, offset, 0.096);
    mark.rotation.z = -Math.sign(offset) * 0.6;
  }
  bevelBox(mainRod, machined, 0.057, 1, 0.076, 0, 0, 0.051);
  bevelBox(mainRod, steel, 0.032, 0.82, 0.013, 0, 0, 0.095, 0.004);
  const steam = open
    ? horizontalCylinder(
        aligned,
        new MeshBasicMaterial({
          color: 0x35bcff,
          transparent: true,
          opacity: 0.8,
          depthWrite: false,
        }),
        boreRadius * 0.92,
        1,
        0,
        0,
      )
    : null;
  if (steam) steam.castShadow = false;
  const pin = new Vector3();
  const slider = new Vector3();

  function move(phase, detail) {
    const vertical = crankRadius * Math.sin(phase);
    const horizontal = crankRadius * Math.cos(phase);
    const slide = horizontal + Math.sqrt(rodLength ** 2 - vertical ** 2);
    const face = slide + pistonRodLength;
    pin.set(horizontal, vertical, 0);
    slider.set(slide, 0, 0);
    crankPin.position.set(pin.x, pin.y, 0.051);
    crank.position.copy(pin);
    if (orbit) orbit.visible = detail;
    trace.visible = !!steam && detail;
    trace.position.x = face + (Math.sin(phase) < 0 ? 0.069 : -0.069);
    trace.rotation.z = Math.sin(phase) < 0 ? Math.PI : 0;
    block.position.x = slide;
    piston.position.x = face;
    seal.position.x = face + 0.018;
    pistonRod.position.x = (face + slide) / 2;
    connect(mainRod, pin, slider);
    if (steam) {
      const feedsBehind = Math.sin(phase) < 0;
      const head = feedsBehind ? barrelEnd - 0.026 : barrelBack + 0.026;
      const contact = face + (feedsBehind ? 0.023 : -0.023);
      steam.position.x = (head + contact) / 2;
      steam.scale.y = Math.max(0.002, Math.abs(head - contact));
    }
  }
  return { move, piston, mainRod, crank, aligned };
}

function createRocket(scene) {
  ground(scene);
  straightTrack(group(scene, -1.78), 9.1, gauge);
  const iron = surface(0x303438, { roughness: 0.49, metalness: 0.49 });
  iron.side = DoubleSide;
  const steel = surface(0x53626b, { roughness: 0.4, metalness: 0.62 });
  const machined = surface(0xd6e0e3, { roughness: 0.34, metalness: 0.59 });
  const brass = surface(0xedb653, { roughness: 0.41, metalness: 0.63 });
  const paint = enamel(0xb47820);
  const timber = woodSleepers();
  const material = { iron, steel, machined, brass };
  const engine = group(scene);
  const drives = [];
  for (const side of [-1, 1]) {
    const z = (side * gauge) / 2;
    drives.push(wheel(engine, axleX, z, driverRadius, iron, steel, 16));
    wheel(engine, rearAxle, z, rearRadius, iron, steel, 10);
    bevelBox(engine, timber, 3.25, 0.17, 0.108, -0.61, 0.832, side * 0.75);
    for (const [x, y] of [
      [axleX, driverRadius],
      [rearAxle, rearRadius],
    ]) {
      bevelBox(engine, steel, 0.2, 0.18, 0.105, x, y + 0.03, side * 0.667);
    }
  }
  disc(engine, steel, 0.078, gauge - 0.05, axleX, driverRadius, 0);
  disc(engine, steel, 0.053, gauge - 0.05, rearAxle, rearRadius, 0);
  bevelBox(engine, iron, 0.17, 0.17, 1.82, 1.02, 0.795);
  bevelBox(engine, iron, 0.16, 0.16, 1.68, -2.19, 0.768);
  bevelBox(engine, timber, 0.44, 0.073, 1.65, -1.96, 0.855);
  for (const side of [-1, 1]) {
    fixedRod(
      engine,
      iron,
      0.019,
      [0.9, 2.97, side * 0.1],
      [-1.24, 2.067, side * 0.56],
    );
    fixedRod(
      engine,
      iron,
      0.018,
      [-1.91, 0.86, side * 0.74],
      [-1.91, 1.54, side * 0.74],
    );
    fixedRod(
      engine,
      iron,
      0.018,
      [-2.1, 1.54, side * 0.74],
      [-1.59, 1.54, side * 0.74],
    );
  }

  // The tall chimney and open crew platform distinguish the early Rocket.
  horizontalCylinder(engine, paint, 0.508, 1.83, -0.087, 1.488);
  for (const x of [-0.823, -0.172, 0.459]) {
    horizontalCylinder(engine, iron, 0.512, 0.033, x, 1.488);
  }
  horizontalCylinder(engine, iron, 0.504, 0.18, 0.821, 1.491);
  ring(engine, steel, 0.472, 0.022, 0.918, 1.491, 0, true);
  bevelBox(engine, paint, 0.669, 1.12, 1.16, -1.26, 1.38, 0, 0.071);
  bevelBox(engine, iron, 0.076, 0.87, 0.98, -1.613, 1.38);
  horizontalCylinder(engine, steel, 0.162, 0.058, -1.665, 1.32);
  cylinder(engine, iron, 0.182, 2.56, 0.796, 3.18);
  cylinder(engine, iron, 0.22, 0.31, 0.796, 2.031);
  cylinder(engine, steel, 0.208, 0.076, 0.796, 4.514);
  cylinder(engine, steel, 0.165, 0.037, 0.796, 2.72);
  cylinder(engine, brass, 0.086, 0.175, -0.58, 2.07);
  cylinder(engine, iron, 0.078, 0.126, 0.052, 2.02);
  // Boiler seams, riveted front plate and the steam feeds to each barrel.
  for (const x of [-0.814, -0.176, 0.461, 0.847]) {
    ring(engine, brass, 0.514, 0.006, x, 1.488, 0, true);
  }
  const face = group(engine, 0.926, 1.49);
  face.rotation.y = Math.PI / 2;
  studs(face, machined, 0.414, 0.001, 22, 0.015);
  horizontalCylinder(engine, iron, 0.31, 0.061, 0.932, 1.49);
  horizontalCylinder(engine, brass, 0.055, 0.048, 0.978, 1.49);
  for (const side of [-1, 1]) {
    pipeThrough(engine, brass, 0.018, [
      [-0.58, 2.1, 0],
      [-0.7, 2.185, 0.32 * side],
      [-0.96, 2.084, 0.787 * side],
      [-1.02, 1.84, 0.88 * side],
    ]);
    fixedRod(
      engine,
      steel,
      0.041,
      [-1.38, 1.694, 0.54 * side],
      [-1.077, 1.75, 0.872 * side],
    );
    for (let j = 0; j < 15; j++)
      disc(engine, steel, 0.015, 0.027, -2.02 + 0.205 * j, 0.847, side * 0.811);
  }
  tender(scene, iron, steel);
  const exhaust = chimneyExhaust(engine);

  const close = nearSideDrive(engine, 0.878, true, material);
  const far = nearSideDrive(engine, -0.878, false, material);
  const phaseAt = (progress) => 0.9 - tau * progress;

  return {
    title: "火箭号的斜汽缸和连杆",
    seconds: 9,
    stops: [0.143, 0.393, 0.643, 0.893],
    views: [
      {
        name: "传动近景",
        target: [-0.18, 1.065, 0.82],
        from: [0.16, 0.09, 3.46],
      },
      { name: "整车", target: [-1.78, 2.05, 0], from: [3.5, 2.05, 8.3] },
      {
        name: "汽缸特写",
        target: [-0.976, 1.698, 0.912],
        from: [0.075, 0.047, 1.11],
      },
    ],
    conditions:
      "以1829年火箭号复原资料定主要比例。近侧汽缸切开，省略配汽机构与管路。动轮定点慢放。",
    labels(p, c, v) {
      if (v === 1)
        return [
          ["锅炉", engine, -0.12, 1.8, 0.42, "top", -120],
          ["动轮", engine, 0.66, 0.92, 0.77, "bottom", 65],
        ];
      const piston = ["活塞", close.piston, 0, 0, 0.092, "top", -32];
      if (v === 2)
        return [
          piston,
          ["活塞杆", close.aligned, 1.46, 0, 0.033, "bottom", 43],
          ["汽缸", close.aligned, 2.08, 0.112, 0, "bottom", -76],
        ];
      return [
        piston,
        ["连杆", close.mainRod, 0, 0, 0.096, "top", 77],
        ["偏心销", close.crank, 0, 0, 0.154, "bottom", 59],
      ];
    },
    draw(progress, c, v) {
      const phase = phaseAt(progress);
      drives[0].rotation.z = cylinderYaw + phase + Math.PI / 2;
      drives[1].rotation.z = cylinderYaw + phase;
      close.move(phase, v !== 1);
      far.move(phase + Math.PI / 2, false);
      exhaust(progress);
    },
    caption(progress, c, v) {
      if (v === 2)
        return Math.sin(phaseAt(progress)) >= 0
          ? "蓝色这一边进汽，活塞往左上方滑。"
          : "换到另一边进汽，活塞又往右下方滑。";
      return Math.sin(phaseAt(progress)) >= 0
        ? "蓝色蒸汽推活塞朝车尾滑，连杆通过偏心销带动大轮。"
        : "蓝色蒸汽推活塞朝车头滑，连杆通过偏心销带动大轮。";
    },
  };
}
