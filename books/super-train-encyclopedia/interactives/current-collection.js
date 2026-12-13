import {
  amber,
  ease,
  marker,
  pipeThrough,
  bevelBox,
  box,
  concreteSurface,
  cylinder,
  ground,
  group,
  straightTrack,
  surface,
} from "./geometry.js";
import {
  carShell,
  mainPivots,
  pantograph,
  railGauge,
  roofHeight,
  steelBogie,
} from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, (scene, { type }) =>
    type === "overhead" ? roofCollection(scene) : thirdRail(scene),
  );
}

function roofCollection(scene) {
  ground(scene);
  straightTrack(scene, 27.6, railGauge);
  const car = group(scene);
  carShell(car);
  const trucks = mainPivots.map((x) => steelBogie(car, x));
  const gear = group(car, 0, roofHeight);
  const arm = pantograph(gear, 3.17);
  const liftAngle = 1.05;
  const contact = roofHeight + arm.pose(liftAngle);
  const copper = surface(0xbe8a52, { metalness: 0.54, roughness: 0.38 });
  const support = concreteSurface();
  const metal = surface(0x657681, { metalness: 0.41 });
  box(scene, copper, 23.3, 0.024, 0.021, 0, contact + 0.012);
  for (const x of [-8.9, 9.8]) {
    bevelBox(
      scene,
      support,
      0.31,
      contact + 1.39,
      0.36,
      x,
      (contact + 1.39) / 2 - 0.18,
      -2.57,
    );
    box(scene, metal, 0.108, 0.124, 2.75, x, contact + 0.53, -1.27);
    cylinder(scene, metal, 0.026, 0.53, x, contact + 0.27, 0);
  }
  pipeThrough(scene, copper, 0.013, [
    [-8.9, contact + 0.54, 0],
    [-4.0, contact + 0.32, 0],
    [0.4, contact + 0.255, 0],
    [5, contact + 0.32, 0],
    [9.8, contact + 0.54, 0],
  ]);
  for (const x of [-6.1, -3.1, 0.4, 3.7, 6.7]) {
    const h = 0.255 + 0.285 * ((x - 0.4) / 9.4) ** 2;
    cylinder(scene, metal, 0.009, h, x, contact + h / 2, 0);
  }
  const strip = box(arm.head, marker(), 0.184, 0.024, 1.6, 0, 0.012);
  const travel = (p) => -3.2 + 7.4 * Math.max(0, (p - 0.38) / 0.62);
  return {
    title: "受电弓抬起来接住架空线",
    seconds: 7,
    stops: [0.2, 0.37, 0.72],
    scale: 0.55,
    views: [
      {
        name: "接触近景",
        from: [1.98, 1.14, 4.6],
        follow: (p) => [travel(p) + 3.0, roofHeight + 0.95, 0],
      },
      {
        name: "整车",
        follow: (p) => [travel(p), 2.5, 0],
        from: [7.5, 7.5, 22],
      },
    ],
    conditions:
      "通用单臂受电弓。上升阶段列车静止，贴线后沿固定高度的架空线滑行，省略接触线张力与弹性。",
    labels(p, c, v) {
      return [
        [p < 0.36 ? "滑板" : "贴住电线", arm.head, 0, 0.024, 0, "top", 69],
        v
          ? ["受电弓", arm.mechanism, 0.45, 0.49, 0.38, "bottom", 52]
          : [
              "支臂",
              arm.mechanism,
              0.32,
              0.15 + 0.32 * Math.tan(0.16 + ease(p, 0, 0.36) * 0.89),
              0.36,
              "bottom",
              47,
            ],
      ];
    },
    draw(progress) {
      const raise = ease(progress, 0, 0.36);
      strip.visible = progress >= 0.36;
      arm.pose(0.16 + (liftAngle - 0.16) * raise);
      car.position.x = travel(progress);
      for (const truck of trucks) truck.roll(car.position.x + 3.2);
    },
    caption(progress) {
      return progress < 0.36
        ? "先看两段支臂怎样抬起顶端的滑板。"
        : "滑板顶住架空线，列车前进时沿着电线一边滑一边取电。";
    },
  };
}

function thirdRail(scene) {
  ground(scene);
  straightTrack(scene, 27.5, railGauge);
  const feedZ = 1.31;
  const copper = surface(0xb18151, { metalness: 0.51, roughness: 0.39 });
  const enamelGrey = surface(0x839096, { roughness: 0.66 });
  const carbon = surface(0x393e44, { roughness: 0.4 });
  const ceramic = surface(0x755043, { roughness: 0.57 });
  box(scene, copper, 24, 0.108, 0.19, 0, 0.377, feedZ);
  const shields = group(scene);
  box(shields, enamelGrey, 24, 0.082, 0.31, 0, 0.511, feedZ);
  box(shields, enamelGrey, 24, 0.153, 0.049, 0, 0.434, feedZ + 0.133);
  for (let x = -11.51; x < 12; x += 1.73) {
    box(shields, enamelGrey, 0.102, 0.147, 0.118, x, 0.411, feedZ + 0.235);
    cylinder(shields, ceramic, 0.083, 0.365, x, 0.183, feedZ + 0.235);
    box(shields, enamelGrey, 0.164, 0.048, 0.373, x, 0.494, feedZ + 0.11);
  }

  const car = group(scene);
  carShell(car, { color: 0x637e8a });
  const trucks = mainPivots.map((x) => steelBogie(car, x));
  const x = mainPivots[1];
  const highlighted = surface(amber, { metalness: 0.42, roughness: 0.43 });
  bevelBox(car, carbon, 0.31, 0.193, 0.57, x, 0.467, 1.016);
  bevelBox(car, highlighted, 0.22, 0.116, 0.409, x + 0.014, 0.299, 1.054);
  bevelBox(car, carbon, 0.596, 0.071, 0.14, x, 0.287, feedZ);
  box(car, marker(), 0.519, 0.014, 0.156, x, 0.318, feedZ);
  pipeThrough(car, carbon, 0.028, [
    [x, 0.31, 1.149],
    [x + 0.18, 0.26, 1.01],
    [x + 0.36, 0.47, 0.844],
    [x + 0.3, 0.74, 0.891],
  ]);
  const advance = (p) => (p - 0.5) * 7.75;

  return {
    title: "第三轨从集电靴送电",
    seconds: 6,
    stops: [0.33, 0.67],
    scale: 0.55,
    views: [
      {
        name: "集电靴近景",
        from: [0.59, -0.115, 1.614],
        follow: (p) => [x + advance(p), 0.361, 1.22],
      },
      {
        name: "整车",
        follow: (p) => [advance(p), 1.35, 0],
        from: [7.5, 7.5, 22],
      },
    ],
    conditions:
      "下接触式第三轨示意。近景移开护罩，可以看清供电轨底面和集电靴的接触。",
    labels(p, c, v) {
      if (v) return [["护罩", scene, 4, 0.548, 1.39, "bottom", 56]];
      return [
        ["第三轨", car, x - 0.38, 0.38, feedZ + 0.091, "top", -51],
        ["集电靴", car, x + 0.14, 0.283, feedZ + 0.07, "bottom", 53],
      ];
    },
    draw(progress, _choice, viewIndex) {
      shields.visible = viewIndex === 1;
      const dx = advance(progress);
      car.position.x = dx;
      for (const truck of trucks) truck.roll(dx);
    },
    caption() {
      return "金色支架带着黑色集电靴，贴着第三轨的底面滑过。";
    },
  };
}
