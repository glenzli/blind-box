import {
  CatmullRomCurve3,
  ConeGeometry,
  DirectionalLight,
  ExtrudeGeometry,
  Mesh,
  MeshBasicMaterial,
  Shape,
  TubeGeometry,
  Vector3,
} from "@glenzli/markdown-book/three";
import { coupler, steelBogie, wheelRadius } from "./electric-car.js";
import {
  bevelBox,
  box,
  disc,
  enamel,
  glazing,
  ground,
  group,
  straightTrack,
  surface,
} from "./geometry.js";
import { mountMechanism } from "./viewport.js";

// The track helper takes the distance between railhead centers.
const railCenters = 1.067 + 0.075;
const wheelbase = 2.1;
const frontPivot = 6.14;
const driveAxle = frontPivot + wheelbase / 2;
const motorX = driveAxle - 0.59;
const halfWidth = 1.4;
const roof = 3.63;
const chargingBlue = 0x70e3fd;
const restingBlue = 0x507c87;

export function mount(context) {
  return mountMechanism(context, createDemo);
}

function createDemo(scene) {
  ground(scene);
  straightTrack(group(scene, 3.5), 51, railCenters);
  const noseLight = new DirectionalLight(0xffefe0, 0.86);
  noseLight.position.set(12, 5, 4);
  scene.add(noseLight);
  const car = group(scene);
  const trucks = [-frontPivot, frontPivot].map((pivot) =>
    steelBogie(car, pivot, { gauge: railCenters, wheelbase }),
  );
  makeBody(car);
  const section = group(car);
  const battery = makeBattery(car, section);
  const rollDrive = makeDrive(car, section);
  const showCharge = makeChargePath(section);

  return {
    title: "YC1 再生制动",
    seconds: 8,
    stops: [0.28, 0.64],
    scale: 0.71,
    views: [
      {
        name: "剖视",
        from: [4.62, 2.024, 8.46],
        follow: (progress) => [5.91 + travel(progress), 2.02, 0.78],
      },
      {
        name: "整车",
        from: [13.3, 7.3, 21.1],
        follow: (progress) => [travel(progress), 1.91, 0],
      },
    ],
    choicesLabel: "充电条件",
    choices: ["可以充电", "暂停充电"],
    conditions:
      "参考 YC1 车身比例、窄轨与车顶电池布置。设备剖面和电缆走向经过简化。亮箭头表示能量传递方向，电池亮条表示这次回收的电量。",
    labels(p, choice, view) {
      const roof = [
        choice ? "暂停充电" : "车顶电池",
        car,
        6.69,
        3.854,
        0.87,
        "top",
        72,
      ];
      if (view)
        return [roof, ["车轮", car, driveAxle, 0.44, 0.74, "bottom", 10]];
      return [
        roof,
        ["牵引电机", car, motorX, 0.451, 0.578, "bottom", 60],
        ["变流器", car, 3.83, 0.69, 1.08, "bottom", -61],
      ];
    },
    draw(progress, choice, view) {
      const distance = travel(progress);
      car.position.x = distance;
      for (const truck of trucks) truck.roll(distance);
      rollDrive(distance);
      section.visible = view === 0;
      battery.cover.visible = view !== 0;
      const speed = 1 - progress ** 2 * (3 - 2 * progress);
      const charged = choice === 0 ? 1 - speed ** 2 : 0;
      const filling = choice === 0 && progress > 0.025 && progress < 0.99;
      battery.indicate(charged);
      showCharge(charged, filling);
    },
    caption(progress, choice) {
      if (progress === 0) return "按下播放，看 YC1 从滑行到停稳。";
      if (progress === 1) {
        return choice === 0
          ? "车停稳了。刚才回收的一点电，存进了车顶电池。"
          : "车停稳了。这次电池没有收到电。";
      }
      return choice === 0
        ? "车轮带着牵引电机发电，电经过变流器，充进车顶电池。"
        : "电池暂停充电。列车仍会靠其他制动力慢下来。";
    },
  };
}

// Integrate the decreasing speed used for the stop so the wheels roll with the car.
function travel(progress) {
  return 14 * (progress - progress ** 3 + 0.5 * progress ** 4);
}

function carProfile(car, finish, x, length) {
  const side = halfWidth;
  const profile = new Shape();
  profile.moveTo(-1.28, 1.05);
  profile.quadraticCurveTo(-side, 1.16, -side, 1.28);
  profile.lineTo(-side, 3.28);
  profile.quadraticCurveTo(-side, 3.47, -1.23, 3.53);
  profile.quadraticCurveTo(-0.76, roof, 0, roof);
  profile.quadraticCurveTo(0.76, roof, 1.23, 3.53);
  profile.quadraticCurveTo(side, 3.47, side, 3.28);
  profile.lineTo(side, 1.28);
  profile.quadraticCurveTo(side, 1.16, 1.28, 1.05);
  profile.closePath();
  const geometry = new ExtrudeGeometry(profile, {
    depth: length,
    curveSegments: 12,
    bevelEnabled: false,
  });
  const shell = new Mesh(geometry, finish);
  shell.rotation.y = Math.PI / 2;
  shell.position.x = x;
  shell.castShadow = true;
  shell.receiveShadow = true;
  car.add(shell);
}

function makeBody(car) {
  const skin = surface(0xb5bec3, { metalness: 0.57, roughness: 0.34 });
  const bright = surface(0xc2c8cd, { metalness: 0.46, roughness: 0.36 });
  const underframe = surface(0x323b42, { metalness: 0.37 });
  const gasket = surface(0x20282c);
  const door = enamel(0xe67525);
  const cab = enamel(0x22282d);
  const glass = glazing();
  glass.color.setHex(0x223a46);
  glass.roughness = 0.15;
  glass.envMapIntensity = 1.32;
  const headlight = surface(0xf3efe3, {
    emissive: 0xf6e3b6,
    emissiveIntensity: 0.49,
  });
  carProfile(car, skin, -9.66, 19.19);
  carProfile(car, cab, 9.53, 0.13);
  bevelBox(car, underframe, 19.23, 0.16, 2.58, -0.07, 1.03, 0, 0.034);
  for (const z of [-0.85, 0.85]) {
    bevelBox(car, underframe, 0.47, 0.54, 0.99, 9.46, 0.75, z, 0.09);
  }
  bevelBox(car, gasket, 0.063, 0.38, 1.43, 9.683, 3.35, 0, 0.023);
  bevelBox(car, gasket, 0.074, 1.92, 0.63, 9.688, 2.14, 0, 0.024);
  bevelBox(car, glass, 0.058, 0.82, 0.45, 9.698, 2.54, 0, 0.018);
  for (const z of [-0.88, 0.88]) {
    bevelBox(car, gasket, 0.062, 1.009, 0.8, 9.674, 2.57, z, 0.019);
    bevelBox(car, glass, 0.062, 0.924, 0.704, 9.693, 2.57, z, 0.02);
    box(car, gasket, 0.027, 0.36, 0.024, 9.738, 2.34, z + 0.15);
    for (const [finish, radius, depth, x] of [
      [gasket, 0.156, 0.052, 9.688],
      [bright, 0.127, 0.029, 9.716],
      [headlight, 0.078, 0.019, 9.736],
    ]) {
      const lamp = disc(car, finish, radius, depth, x, 1.56, z);
      lamp.rotation.set(0, 0, Math.PI / 2);
    }
  }
  for (const side of [-1, 1]) {
    for (let y = 1.35; y <= 3.3; y += 0.192) {
      const edgeLight = disc(car, bright, 0.023, 0.016, 9.674, y, side * 1.342);
      edgeLight.rotation.set(0, 0, Math.PI / 2);
    }
  }
  for (const side of [-1, 1]) {
    const z = side * (halfWidth + 0.013);
    for (const x of [-6.8, -0.65, 6.23]) {
      bevelBox(car, gasket, 1.42, 2.06, 0.033, x, 2.19, z, 0.009);
      for (const dx of [-0.33, 0.33]) {
        bevelBox(car, door, 0.639, 1.99, 0.039, x + dx, 2.19, z, 0.012);
        bevelBox(car, glass, 0.28, 0.93, 0.034, x + dx, 2.55, z + side * 0.016);
      }
      box(car, bright, 1.27, 0.065, 0.057, x, 1.16, z);
    }
    for (const x of [-8.45, -5.25, -3.85, -2.45, 1.04, 2.5, 3.92, 8.33]) {
      bevelBox(car, bright, 0.985, 0.941, 0.052, x, 2.55, z, 0.012);
      bevelBox(
        car,
        gasket,
        0.937,
        0.899,
        0.054,
        x,
        2.55,
        z + side * 0.008,
        0.015,
      );
      bevelBox(car, glass, 0.894, 0.831, 0.033, x, 2.56, z + side * 0.012);
    }
    box(
      car,
      bright,
      18.95,
      0.03,
      0.016,
      -0.09,
      1.75,
      side * (halfWidth + 0.008),
    );
  }
  for (const [x, width] of [
    [-3.44, 2.6],
    [-0.14, 2.1],
    [1.79, 0.98],
  ]) {
    bevelBox(car, underframe, width, 0.46, 1.7, x, 0.71, 0, 0.044);
    bevelBox(car, skin, width - 0.11, 0.315, 0.06, x, 0.71, 0.865, 0.016);
  }
  bevelBox(car, skin, 3.76, 0.306, 1.52, -0.18, roof + 0.11, 0, 0.071);
  for (const z of [-0.75, 0.75]) {
    for (const y of [roof + 0.062, roof + 0.109, roof + 0.156, roof + 0.203]) {
      box(car, underframe, 1.48, 0.019, 0.028, 0.62, y, z);
    }
  }
  for (const x of [-9.58, 9.6]) coupler(car, x, 0.64);
}

function makeDrive(car, section) {
  const castMetal = surface(0x455762, { metalness: 0.49, roughness: 0.36 });
  const flange = surface(0x8f9da2, { metalness: 0.59 });
  const motorEnd = surface(0xa87a42, { metalness: 0.42, roughness: 0.43 });
  const rotor = group(car, motorX, 0.44, 0.46);
  disc(car, castMetal, 0.24, 0.63, motorX, 0.46, 0.12);
  for (const z of [-0.13, -0.025, 0.08, 0.185, 0.29, 0.385]) {
    disc(car, castMetal, 0.263, 0.034, motorX, 0.46, z);
  }
  bevelBox(car, castMetal, 0.56, 0.34, 0.39, driveAxle - 0.27, 0.48, 0.31, 0.1);
  disc(rotor, flange, 0.198, 0.082, 0, 0, 0.019);
  disc(rotor, motorEnd, 0.137, 0.089, 0, 0, 0.034);
  for (const angle of [0, 2.0944, 4.1888]) {
    disc(
      rotor,
      castMetal,
      0.028,
      0.023,
      0.095 * Math.sin(angle),
      0.095 * Math.cos(angle),
      0.083,
    );
  }

  const wheelMark = group(
    section,
    driveAxle,
    wheelRadius,
    railCenters / 2 + 0.092,
  );
  const chalk = surface(0xd9c59d);
  box(wheelMark, chalk, 0.03, 0.106, 0.009, 0, 0.279);
  const converter = group(car, 3.88, 0.69, 0.39);
  bevelBox(converter, castMetal, 1.39, 0.43, 1.33, 0, 0, 0, 0.036);
  for (let x = -0.59; x <= 0.6; x += 0.109) {
    bevelBox(converter, flange, 0.022, 0.261, 0.048, x, 0.026, 0.682, 0.006);
  }
  return (distance) => {
    wheelMark.rotation.z = -distance / wheelRadius;
    rotor.rotation.z = (6.5 * distance) / wheelRadius;
  };
}

function makeBattery(car, section) {
  const frame = surface(0x6d7a7d, { metalness: 0.52 });
  const skins = surface(0xb4bfc2, { metalness: 0.43, roughness: 0.38 });
  const caseX = 6.64;
  const caseY = roof + 0.16;
  bevelBox(car, frame, 2.52, 0.155, 1.64, caseX, caseY - 0.06, 0, 0.032);
  for (const z of [-0.44, 0.28]) {
    for (const dx of [-0.84, -0.28, 0.28, 0.84]) {
      bevelBox(
        section,
        skins,
        0.512,
        0.212,
        0.621,
        caseX + dx,
        caseY + 0.074,
        z,
        0.028,
      );
      box(section, frame, 0.392, 0.017, 0.037, caseX + dx, caseY + 0.183, z);
    }
  }
  const cover = group(car);
  bevelBox(cover, skins, 2.52, 0.259, 1.66, caseX, caseY + 0.09, 0, 0.037);
  for (const z of [-0.83, 0.83]) {
    for (const dx of [-0.84, -0.28, 0.28, 0.84]) {
      box(cover, frame, 0.036, 0.17, 0.015, caseX + dx, caseY + 0.087, z);
    }
  }
  const tray = new MeshBasicMaterial({ color: 0x263e46, toneMapped: false });
  const charge = new MeshBasicMaterial({
    color: chargingBlue,
    toneMapped: false,
  });
  const meterLength = 2.12;
  box(
    section,
    tray,
    meterLength + 0.09,
    0.19,
    0.025,
    caseX,
    caseY + 0.057,
    0.844,
  );
  const fill = box(
    section,
    charge,
    meterLength,
    0.124,
    0.009,
    caseX,
    caseY + 0.057,
    0.863,
  );
  return {
    cover,
    indicate(amount) {
      fill.visible = amount > 0;
      fill.scale.x = amount;
      fill.position.x = caseX - ((1 - amount) * meterLength) / 2;
    },
  };
}

function makeChargePath(section) {
  const channel = surface(0x254049, { metalness: 0.25, roughness: 0.51 });
  bevelBox(section, channel, 0.185, 2.42, 0.035, 4.78, 2.27, 1.417, 0.008);
  const paths = [
    [
      [motorX, 0.62, 0.49],
      [6.37, 0.68, 0.96],
      [5.69, 0.72, 1.16],
      [4.63, 0.72, 1.16],
      [4.44, 0.71, 1.03],
    ],
    [
      [4.15, 0.88, 1.05],
      [4.53, 0.92, 1.24],
      [4.78, 1.14, 1.45],
      [4.78, 1.33, 1.45],
      [4.78, 3.39, 1.45],
      [4.81, 3.62, 1.34],
      [4.96, 3.69, 1.12],
      [5.39, 3.77, 0.78],
      [5.68, 3.82, 0.76],
    ],
  ].map(
    (points) => new CatmullRomCurve3(points.map((xyz) => new Vector3(...xyz))),
  );
  const pathTint = new MeshBasicMaterial({
    color: restingBlue,
    toneMapped: false,
  });
  for (const curve of paths) {
    const casing = new Mesh(
      new TubeGeometry(curve, 64, 0.04, 8, false),
      channel,
    );
    const trace = new Mesh(
      new TubeGeometry(curve, 64, 0.024, 8, false),
      pathTint,
    );
    // Bias the color trace toward the reader just enough to clear the cable casing.
    trace.position.z += 0.027;
    section.add(casing, trace);
  }
  const head = new MeshBasicMaterial({ color: 0xcefbff, toneMapped: false });
  const arrowShape = new ConeGeometry(0.093, 0.232, 14);
  const pathLengths = paths.map((curve) => curve.getLength());
  const totalLength = pathLengths[0] + pathLengths[1];
  const arrows = Array.from({ length: 6 }, () => {
    const arrow = new Mesh(arrowShape, head);
    section.add(arrow);
    return arrow;
  });
  const up = new Vector3(0, 1, 0);
  const direction = new Vector3();
  return (charged, flowing) => {
    pathTint.color.setHex(flowing ? chargingBlue : restingBlue);
    for (const [index, arrow] of arrows.entries()) {
      arrow.visible = flowing;
      if (!flowing) continue;
      const position =
        ((charged * 2.35 + index / arrows.length) % 1) * totalLength;
      const segment = position < pathLengths[0] ? 0 : 1;
      const offset = segment === 0 ? 0 : pathLengths[0];
      const phase = (position - offset) / pathLengths[segment];
      const curve = paths[segment];
      curve.getPointAt(phase, arrow.position);
      arrow.position.z += 0.033;
      curve.getTangentAt(phase, direction);
      arrow.quaternion.setFromUnitVectors(up, direction);
    }
  };
}
