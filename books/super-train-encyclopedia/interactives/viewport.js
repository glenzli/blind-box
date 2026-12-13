import {
  ACESFilmicToneMapping,
  CanvasTexture,
  DirectionalLight,
  EquirectangularReflectionMapping,
  Group,
  HemisphereLight,
  PCFShadowMap,
  PMREMGenerator,
  SRGBColorSpace,
  Vector3,
  createThreeViewport,
} from "@glenzli/markdown-book/three";

import { partLabels } from "./part-labels.js";
import { translateFor } from "./messages.js";

// The picture reader on dev-site uses neutral surfaces and flat icon controls.
const css = `
  :host { display: block; container-type: inline-size; }
  .model {
    --ink: #18181b; --muted: #5f6368; --sheet: #fff; --soft: #f4f4f5;
    --line: #e4e4e7; --hover-line: #c0c0c6;
    color: var(--ink); background: var(--sheet); line-height: 1.5;
  }
  :host-context(html[data-theme="dark"]) .model {
    --ink: #f4f4f5; --muted: #a1a1aa; --sheet: #171719; --soft: #242427;
    --line: #303033; --hover-line: #606068;
    color-scheme: dark;
  }
  .stage { position: relative; width: 100%; isolation: isolate; overflow: hidden; aspect-ratio: 1.78; min-height: 232px;
    max-height: 448px; background: #1a2b37; }
  .stage > canvas { position: absolute; inset: 0; }
  .labels { pointer-events: none; position:absolute; inset:0; width:100%; height:100%;
    background: linear-gradient(#07112135, transparent 19%,transparent 81%, #07112140); }
  .labels text { font: 550 13px system-ui, sans-serif; fill: #f5faff; }
  .labels rect { fill: #091725ed; stroke: #d1e6ff42; }
  .leader { fill:none; stroke: #f6f9ffce; stroke-width: 1.15; filter: drop-shadow(0 1px 1px #051328bb); }
  .pin { fill: #ffd078; stroke: #172336; stroke-width:1.5; }
  @container (max-width:419px) { .labels text { font-size:11.5px; } }
  .toolbar { display: flex; align-items: center; gap: 5px; padding: 4px 10px;
    border-top: 1px solid var(--line); box-sizing: border-box; min-width: 0; }
  .icon, .select { box-sizing: border-box; border: 1px solid transparent; border-radius: 6px;
    background: transparent; color: var(--ink); cursor: pointer; font: inherit; }
  .icon { display: grid; flex: 0 0 36px; width: 36px; height: 38px; padding: 0;
    place-items: center; }
  .icon svg { width: 17px; height: 17px; fill: none; stroke: currentColor; stroke-width: 1.7;
    stroke-linecap: round; stroke-linejoin: round; }
  .more { position: relative; flex: 0 0 auto; }
  .more summary { list-style: none; }
  .more summary::-webkit-details-marker { display: none; }
  .reader-dock { position: absolute; z-index: 2; inset-inline-end: 0; bottom: calc(100% + 3px);
    padding: 3px; border: 1px solid var(--line); border-radius: 7px;
    background: var(--sheet); box-shadow: 0 8px 22px #0002; }
  .preference { display: block; width: 100%; }
  .reader-dock .component-tools { border-top: 1px solid var(--line); display: grid; gap: 2px; }
  .reader-dock button, .more .preference { border: 0; border-radius: 4px; background: transparent;
    color: var(--ink); margin: 0; padding: 7px 9px; text-align: start; white-space: nowrap;
    cursor: pointer; font: inherit; font-size: .79rem; }
  .more .preference:hover, .reader-dock button:hover { background: var(--soft); }
  .icon:hover, .select:hover { background: var(--soft); border-color: var(--hover-line); }
  :focus-visible { outline: 2px solid currentColor; outline-offset: 1px; }
  .scrub { flex: 1 1 6rem; width: 0; min-width: 26px; margin: 0 5px; height: 34px;
    appearance: none; padding: 0; border: 0; box-shadow: none; background: transparent;
    cursor: pointer; accent-color: var(--ink); }
  .scrub::-webkit-slider-runnable-track { height: 4px; border-radius: 3px;
    background: linear-gradient(to right, var(--ink) var(--p), var(--line) var(--p)); }
  .scrub::-webkit-slider-thumb { appearance: none; background: var(--ink);
    border: 2px solid var(--sheet); box-shadow: 0 0 0 1px #80808038; border-radius: 50%;
    height: 14px; width: 14px; margin-top: -5px; }
  .scrub::-moz-range-track { background: var(--line); height: 4px; }
  .scrub::-moz-range-progress { background: var(--ink); height: 4px; }
  .scrub::-moz-range-thumb { background: var(--ink); border: 2px solid var(--sheet); }
  .scrub:focus-visible { outline: 1px solid var(--hover-line); outline-offset: -2px; border-radius: 7px; }
  .icon:first-child svg { fill: currentColor; }
  .setting { position: relative; flex: 0 0 auto; min-width: 0; }
  .setting::after { content: ""; position: absolute; z-index: 1; top: calc(50% - 4px);
    right: 9px; width: 5px; height: 5px; border: solid var(--muted); border-width: 0 1px 1px 0;
    transform: rotate(45deg); pointer-events: none; }
  .select { appearance: none; height: 36px; padding: 0 19px 0 7px; font-size: .78rem;
    max-width: 112px; white-space: nowrap; }
  .caption { color: var(--ink); line-height: 1.55; font-size: .86rem; margin: 0; padding: 2px 13px 10px; }
  /* Leave room to scrub when the view and a second selector share the row. */
  .menu-reset { display: none; }
  @container (max-width: 378px) {
    .inline-reset { display: none; }
    .menu-reset { display: block; }
  }
  @container (max-width: 350px) {
    .toolbar { gap: 2px; padding-inline: 5px; }
    .icon { flex-basis: 32px; width: 32px; }
    .scrub { margin-inline: 3px; }
    .select { padding-left: 4px; padding-right: 16px; font-size: .75rem; }
    .setting::after { right: 7px; }
    .caption { padding-inline: 10px; }
  }
  @container (max-width: 300px) {
    .toolbar { padding-inline: 3px; }
    .icon { flex-basis: 28px; width: 28px; }
    .select { padding-left: 3px; padding-right: 14px; }
    .setting::after { right: 5px; }
  }
`;

const icons = {
  play: "M8 5.5 19 12 8 18.5Z",
  next: "M6 5.5 16 12 6 18.5Z M18.5 5.5v13",
  pause: "M9 6v12m6-12v12",
  reset: "M4 6v5h5M4.8 10.7a7.6 7.6 0 1 1 .9 6.3",
  more: "M5 12h.02m6.99 0h.02m6.99 0h.02",
};

function labelIcon(button, icon, label) {
  button.querySelector("path").setAttribute("d", icons[icon]);
  button.setAttribute("aria-label", label);
  button.title = label;
}

function glyph() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.append(document.createElementNS(svg.namespaceURI, "path"));
  return svg;
}

function iconButton(toolbar, icon, label, action, signal) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "icon";
  button.append(glyph());
  labelIcon(button, icon, label);
  button.addEventListener("click", action, { signal });
  toolbar.append(button);
  return button;
}

function selectSetting(toolbar, label, values, selected, onChange, signal) {
  const wrapper = document.createElement("span");
  wrapper.className = "setting";
  const select = document.createElement("select");
  select.className = "select";
  select.setAttribute("aria-label", label);
  values.forEach((text, index) => {
    select.add(new Option(text, String(index), false, index === selected));
  });
  select.addEventListener("change", () => onChange(Number(select.value)), {
    signal,
  });
  wrapper.append(select);
  toolbar.append(wrapper);
}

function readerMenu(toolbar, dockTools, signal, t, actions) {
  const menu = document.createElement("details");
  menu.className = "more";
  const summary = document.createElement("summary");
  summary.className = "icon";
  summary.append(glyph());
  labelIcon(summary, "more", t("阅读操作"));
  const dock = document.createElement("div");
  dock.className = "reader-dock";
  menu.append(summary, dock);
  toolbar.append(menu);
  for (const [label, change, extraClass] of actions) {
    const item = document.createElement("button");
    item.className = "preference";
    if (extraClass) item.classList.add(extraClass);
    item.type = "button";
    item.textContent = t(label());
    item.addEventListener(
      "click",
      () => {
        change();
        item.textContent = t(label());
        menu.open = false;
        summary.focus();
      },
      { signal },
    );
    dock.append(item);
  }
  const slot = document.createElement("div");
  dock.append(slot);
  dockTools?.(slot);
  document.addEventListener(
    "pointerdown",
    (event) => {
      if (
        menu.open &&
        menu.getClientRects().length &&
        !event.composedPath().includes(menu)
      )
        menu.open = false;
    },
    { signal },
  );
  menu.addEventListener(
    "focusout",
    (event) => {
      if (event.relatedTarget && !menu.contains(event.relatedTarget))
        menu.open = false;
    },
    { signal },
  );
  menu.addEventListener(
    "keydown",
    (event) => {
      if (event.key === "Escape" && menu.open) {
        menu.open = false;
        summary.focus();
      }
    },
    { signal },
  );
}

function studioBackdrop() {
  const canvas = document.createElement("canvas");
  canvas.width = 384;
  canvas.height = 256;
  const context = canvas.getContext("2d");
  const gradient = context.createRadialGradient(157, 111, 13, 177, 130, 244);
  gradient.addColorStop(0, "#425970");
  gradient.addColorStop(0.55, "#223449");
  gradient.addColorStop(1, "#0c1727");
  context.fillStyle = gradient;
  context.fillRect(0, 0, 384, 256);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  return texture;
}

function reflectionStudio(renderer) {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 128;
  const context = canvas.getContext("2d");
  const room = context.createLinearGradient(0, 0, 0, 128);
  room.addColorStop(0, "#b3c5db");
  room.addColorStop(0.48, "#435269");
  room.addColorStop(1, "#142234");
  context.fillStyle = room;
  context.fillRect(0, 0, 256, 128);

  // Broad sources produce continuous reflections along curved metal and glass.
  for (const [x, y, width, height, color] of [
    [42, 23, 68, 41, "#fff0d9"],
    [146, 38, 29, 33, "#bfdbf7"],
    [225, 17, 22, 53, "#fff8eb"],
  ]) {
    const light = context.createRadialGradient(x, y, 2, x, y, width * 0.77);
    light.addColorStop(0, color);
    light.addColorStop(1, color + "00");
    context.fillStyle = light;
    context.fillRect(x - width / 2, y - height / 2, width, height);
  }
  // Long strip lights give the wheel rims and glass edges a clean highlight.
  for (const [x, y, w, h] of [
    [0, 48, 90, 6],
    [118, 8, 10, 59],
    [161, 32, 92, 8],
    [18, 88, 55, 2],
  ]) {
    context.fillStyle = "#fffaf2";
    context.fillRect(x, y, w, h);
  }
  const source = new CanvasTexture(canvas);
  source.mapping = EquirectangularReflectionMapping;
  source.colorSpace = SRGBColorSpace;
  const generator = new PMREMGenerator(renderer);
  try {
    return generator.fromEquirectangular(source);
  } finally {
    source.dispose();
    generator.dispose();
  }
}

function lightScene(scene, renderer) {
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.96;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  scene.add(new HemisphereLight(0xe6f2ff, 0x938576, 0.83));

  const key = new DirectionalLight(0xffefd6, 3.45);
  key.position.set(-5, 8.5, 4.2);
  key.castShadow = true;
  Object.assign(key.shadow.camera, {
    left: -7.6,
    right: 7.6,
    top: 6.8,
    bottom: -6.8,
    near: 0.6,
    far: 27,
  });
  const shadowSize = innerWidth > 700 ? 2048 : 1024;
  key.shadow.mapSize.set(shadowSize, shadowSize);
  key.shadow.normalBias = 0.017;
  key.shadow.radius = 3.4;
  const rim = new DirectionalLight(0xb2d9ff, 3.85);
  rim.position.set(4.5, 6, -7);
  const fill = new DirectionalLight(0xcde3ff, 0.68);
  fill.position.set(2.8, 2, 7);
  scene.add(key, key.target, rim, fill);

  let environment;
  const backdrop = studioBackdrop();
  scene.background = backdrop;
  try {
    environment = reflectionStudio(renderer);
    scene.environment = environment.texture;
    scene.environmentIntensity = 0.85;
  } catch (error) {
    backdrop.dispose();
    key.shadow.dispose();
    throw error;
  }
  const keyOffset = key.position.clone();
  return {
    focus(target, span) {
      key.target.position.copy(target);
      key.position.copy(target).add(keyOffset);
      const radius = Math.max(2.5, Math.min(13, span * 0.75 + 0.9));
      Object.assign(key.shadow.camera, {
        left: -radius,
        right: radius,
        top: radius,
        bottom: -radius,
      });
      key.shadow.camera.updateProjectionMatrix();
      key.shadow.normalBias = radius * 0.0018;
    },
    dispose() {
      scene.background = null;
      scene.environment = null;
      backdrop.dispose();
      environment.dispose();
      key.shadow.dispose();
    },
  };
}

export function mountMechanism(
  { element, props, signal, session, dockTools, language },
  createDemo,
) {
  const t = translateFor(language);
  const box = document.createElement("div");
  const shadow = box.attachShadow({ mode: "open" });
  const style = document.createElement("style");
  style.textContent = css;
  shadow.append(style);
  const region = document.createElement("div");
  region.className = "model";
  const stage = document.createElement("div");
  stage.className = "stage";
  stage.setAttribute("role", "img");
  const toolbar = document.createElement("div");
  toolbar.className = "toolbar";
  toolbar.setAttribute("role", "group");
  toolbar.setAttribute("aria-label", t("动画控制"));
  const caption = document.createElement("p");
  caption.className = "caption";
  region.append(stage, toolbar, caption);
  shadow.append(region);
  element.append(box);

  const state = session?.load();
  const saved = state?.version === 1 || state?.version === 2 ? state : null;
  let progress = 0;
  let choice = 0;
  let viewIndex = 0;
  let storedProgress = 0;
  let demo;
  let lighting;
  let labels;
  let showLabels = saved?.labels !== false;
  let slow = saved?.slow === true;
  let stepped = saved?.stepped === true;
  let pauseAt = 1;
  let viewport;
  let cameraObserver;

  function persist() {
    session?.save({
      version: 2,
      progress,
      choice,
      view: viewIndex,
      slow,
      stepped,
      labels: showLabels,
    });
    storedProgress = progress;
  }

  try {
    viewport = createThreeViewport({
      element: stage,
      signal,
      background: 0x1a2b37,
      onRender: ({ camera }) => {
        if (labels)
          labels(
            camera,
            showLabels ? demo.labels(progress, choice, viewIndex) : [],
          );
      },
      onFrame: ({ delta }) => {
        progress = Math.min(
          pauseAt,
          progress + (delta * (slow ? 0.5 : 1)) / demo.seconds,
        );
        show();
        if (progress === pauseAt) viewport.setPlaying(false);
        else if (progress - storedProgress > 0.04) persist();
      },
      onPlaybackChange: (playing) => {
        updatePlay(playing);
        if (!playing) persist();
      },
    });
    lighting = lightScene(viewport.scene, viewport.renderer);
    const world = new Group();
    viewport.scene.add(world);
    demo = createDemo(world, props, t);
    if (demo.labels) labels = partLabels(stage, t);
    const scale = demo.scale ?? 1;
    world.scale.setScalar(scale);
    stage.setAttribute("aria-label", t(demo.title) + t("三维动画"));
    if (saved) {
      if (
        Number.isFinite(saved.progress) &&
        saved.progress >= 0 &&
        saved.progress <= 1
      ) {
        storedProgress = progress = saved.progress;
      }
      if (
        Number.isInteger(saved.choice) &&
        saved.choice >= 0 &&
        saved.choice < (demo.choices?.length ?? 0)
      ) {
        choice = saved.choice;
      }
      if (
        Number.isInteger(saved.view) &&
        saved.view >= 0 &&
        saved.view < demo.views.length
      ) {
        viewIndex =
          saved.version === 1
            ? (demo.previousViews?.[saved.view] ?? saved.view)
            : saved.view;
      }
    }
    const { camera, controls } = viewport;
    camera.near = 0.025;
    camera.far = 100;
    controls.minDistance = 0.22;
    controls.maxDistance = 48;
    controls.maxPolarAngle = Math.PI * 0.54;
    // Preserve a useful horizontal field of view on narrow readers.
    function fitCamera() {
      if (!stage.clientWidth || !stage.clientHeight) return;
      const aspect = stage.clientWidth / Math.max(stage.clientHeight, 1);
      const fovScale = Math.max(
        1,
        (demo.fitAspect ?? 1.55) / Math.max(aspect, 0.6),
      );
      camera.fov =
        (Math.atan(Math.tan((19 * Math.PI) / 180) * fovScale) * 360) / Math.PI;
      camera.updateProjectionMatrix();
      viewport.render();
    }

    const shotTarget = new Vector3();

    let lastZoom = 1;
    function setShot(reset) {
      const view = demo.views[viewIndex];
      if (!reset && !view.follow && !view.dolly) return;
      shotTarget.set(
        ...(view.follow?.(progress) ??
          view.target ??
          demo.target ?? [0, 0.5, 0]),
      );
      shotTarget.multiplyScalar(scale);
      const zoom = view.dolly?.(progress, choice) ?? 1;
      const distance = Math.hypot(...view.from) * scale * zoom;
      lighting.focus(shotTarget, distance * 1.15);
      if (reset) {
        controls.target.copy(shotTarget);
        camera.position
          .set(...view.from)
          .multiplyScalar(scale * zoom)
          .add(shotTarget);
        controls.update();
      } else {
        camera.position
          .sub(controls.target)
          .multiplyScalar(zoom / lastZoom)
          .add(shotTarget);
        controls.target.copy(shotTarget);
      }
      lastZoom = zoom;
    }

    // Stops share the model's normalized timeline. Pick the next boundary
    // once per press so a long frame can never skip an observation.
    const stops = demo.stops ?? [];
    function nextStop() {
      return stops.find((p) => p > progress) ?? 1;
    }
    function updatePlay(playing) {
      labelIcon(
        play,
        playing ? "pause" : stepped ? "next" : "play",
        t(playing ? "暂停" : stepped ? "播放下一步" : "播放"),
      );
    }
    const play = iconButton(
      toolbar,
      "play",
      t("播放"),
      () => {
        if (viewport.playing) {
          viewport.setPlaying(false);
          return;
        }
        if (progress === 1) {
          progress = 0;
          show();
        }
        pauseAt = stepped ? nextStop() : 1;
        viewport.setPlaying(true);
      },
      signal,
    );

    function rewind() {
      viewport.setPlaying(false);
      progress = 0;
      show();
      setShot(true);
      persist();
      viewport.render();
    }
    const reset = iconButton(toolbar, "reset", t("回到起点"), rewind, signal);

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "scrub";
    slider.setAttribute("aria-label", t("进度"));
    slider.min = "0";
    slider.max = "1000";
    toolbar.append(slider);
    caption.id = "observation";
    stage.setAttribute("aria-describedby", caption.id);
    const ticks = stops
      .map(
        (p) =>
          `radial-gradient(circle at calc(7px + (100% - 14px) * ${p}) 80%, var(--muted) 1.5px, transparent 2px)`,
      )
      .join(",");
    function updateMode() {
      updatePlay(false);
      slider.style.backgroundImage = stepped ? ticks : "";
      caption.setAttribute("aria-live", stepped ? "polite" : "off");
    }
    updateMode();

    selectSetting(
      toolbar,
      t("视角"),
      demo.views.map((view) => t(view.name)),
      viewIndex,
      (index) => {
        viewIndex = index;
        setShot(true);
        show();
        persist();
        viewport.render();
      },
      signal,
    );
    if (demo.choices) {
      selectSetting(
        toolbar,
        t(demo.choicesLabel ?? "显示"),
        demo.choices.map(t),
        choice,
        (index) => {
          if (index === choice) return;
          if (demo.restartOnChoice) {
            viewport.setPlaying(false);
            progress = 0;
          }
          choice = index;
          show();
          persist();
          viewport.render();
        },
        signal,
      );
    }

    const actions = [
      [
        () => (slow ? "恢复原速" : "半速播放"),
        () => {
          slow = !slow;
          persist();
        },
      ],
      [
        () => (stepped ? "连续播放" : "分步播放"),
        () => {
          viewport.setPlaying(false);
          stepped = !stepped;
          updateMode();
          persist();
        },
      ],
    ];
    if (labels)
      actions.push([
        () => (showLabels ? "隐藏标注" : "显示标注"),
        () => {
          showLabels = !showLabels;
          persist();
          viewport.render();
        },
      ]);
    if (demo.choices) {
      reset.classList.add("inline-reset");
      actions.push([() => "回到起点", rewind, "menu-reset"]);
    }
    readerMenu(toolbar, dockTools, signal, t, actions);

    function seek(p) {
      viewport.setPlaying(false);
      progress = p;
      show();
      persist();
      viewport.render();
    }
    slider.addEventListener("input", () => seek(Number(slider.value) / 1000), {
      signal,
    });
    slider.addEventListener(
      "keydown",
      (event) => {
        if (!stepped || event.altKey || event.metaKey || event.ctrlKey) return;
        if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
        event.preventDefault();
        const previous = stops.filter((p) => p < progress).pop() ?? 0;
        seek(event.key === "ArrowRight" ? nextStop() : previous);
      },
      { signal },
    );

    function show() {
      demo.draw(progress, choice, viewIndex);
      setShot(false);
      slider.value = String(Math.round(progress * 1000));
      const percent = Math.round(progress * 100) + "%";
      slider.style.setProperty("--p", percent);
      slider.setAttribute("aria-valuetext", percent);
      const note = t(demo.caption(progress, choice, viewIndex));
      if (caption.textContent !== note) caption.textContent = note;
    }

    show();
    setShot(true);
    fitCamera();
    cameraObserver = new ResizeObserver(fitCamera);
    cameraObserver.observe(stage);
    session?.describe(() => ({
      title: t(demo.title),
      parameters: {
        [t("视角")]: t(demo.views[viewIndex].name),
        [t("进度")]: { value: Math.round(progress * 100), unit: "%" },
        [t("选项")]: t(demo.choices?.[choice] ?? "默认"),
      },
      readings: [t(demo.caption(progress, choice, viewIndex))],
      model: t(demo.conditions),
    }));
  } catch (error) {
    cameraObserver?.disconnect();
    lighting?.dispose();
    viewport?.dispose();
    box.remove();
    throw error;
  }

  return () => {
    cameraObserver?.disconnect();
    lighting.dispose();
    viewport.dispose();
    box.remove();
  };
}
