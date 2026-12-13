import {
  bevelBox,
  box,
  ease,
  ground,
  group,
  straightTrack,
  surface,
} from "./geometry.js";
import {
  carLength,
  carShell,
  coupler,
  mainPivots,
  pantograph,
  railGauge,
  roofHeight,
  steelBogie,
} from "./electric-car.js";
import { mountMechanism } from "./viewport.js";

export function mount(context) {
  return mountMechanism(context, createParts);
}

function createParts(scene) {
  ground(scene);
  straightTrack(scene, 25.0, railGauge);
  const car = carShell(scene);
  const trucks = mainPivots.map((x) => steelBogie(scene, x).truck);
  const gear = group(scene);
  const pole = pantograph(gear, 3.95);
  pole.pose(0.48);
  const lid = surface(0xa3aeb5, { metalness: 0.37, roughness: 0.52 });
  const vents = surface(0x38495b);
  for (const x of [-4.9, -0.37]) {
    bevelBox(gear, lid, 1.913, 0.237, 1.68, x, 0.121);
    for (let i = -5; i <= 5; i++)
      box(gear, vents, 0.07, 0.02, 1.18, x + i * 0.136, 0.24);
  }
  const couplers = [-1, 1].map((side) =>
    coupler(scene, (side * carLength) / 2, 0.86),
  );

  return {
    title: "把电力动车组拆开看",
    scale: 0.46,
    seconds: 7,
    stops: [0.34, 0.68],
    views: [
      {
        name: "整车",
        from: [9.2, 6.9, 22.72],
        follow: (p) => [0.57, 2.24 + 1.26 * ease(p), 0],
      },
      {
        name: "屋顶近景",
        from: [2.1, 2.45, 4.46],
        follow: (progress) => [
          3.65,
          roofHeight +
            0.56 +
            1.76 * ease(progress, 0.27, 0.72) +
            1.55 * ease(progress, 0, 0.36),
          0,
        ],
      },
      {
        name: "车底近景",
        from: [2.43, 1.21, 4.38],
        follow: (progress) => [
          mainPivots[1] + 0.25,
          0.65 + 0.65 * ease(progress, 0.65, 1),
          0.17,
        ],
      },
    ],
    conditions:
      "一辆约20米长的通用电力动车组。车身、运行部件和屋顶设备只沿观察方向错开，省略内部设备。",
    draw(progress) {
      const lift = ease(progress, 0.27, 0.72);
      car.position.y = 1.76 * lift;
      for (const truck of trucks)
        truck.position.y = 0.65 * ease(progress, 0.65, 1);
      gear.position.y =
        roofHeight + car.position.y + 1.55 * ease(progress, 0, 0.36);
      for (const [i, joint] of couplers.entries())
        joint.position.x =
          (i === 0 ? -1 : 1) *
          (carLength / 2 + 1.25 * ease(progress, 0.27, 0.62));
    },
    labels(p, c, v) {
      if (v === 1)
        return [
          ["滑板", pole.head, 0, 0, 0.45, "top", -64],
          ["支臂", pole.mechanism, 0.36, 0.34, 0.36, "bottom", 60],
        ];
      if (v === 2)
        return [
          ["转向架", trucks[1], 0, 0.69, 0.91, "top", -96],
          ["车轮", trucks[1], 1.02, 0.46, 0.88, "bottom", 68],
        ];
      return [
        ["受电弓", pole.head, 0, 0, 0.48, "top", 54],
        ["转向架", trucks[0], 0, 0.52, 0.91, "bottom", -28],
        p < 0.33
          ? ["车门", car, 6.93, 2.22, 1.49, "bottom", 20]
          : ["连结器", couplers[1], 0.21, 0, 0.12, "bottom", -6],
      ];
    },
    caption(progress, c, v) {
      if (v === 1) return "顺着两根支臂往上找，最上面的横条叫滑板。";
      if (v === 2)
        return "数一数这副转向架上有几根车轴。每根车轴连着两个轮子。";
      if (progress >= 0.1 && progress < 0.36)
        return "车顶的受电弓先升起来。车身下面还有什么？";
      if (progress < 0.1) return "整车合在一起时，先找车头、车门和车轮。";
      return "受电弓在上，转向架和轮对在下。车端分开的是连结器。";
    },
  };
}
