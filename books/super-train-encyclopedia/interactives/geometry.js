import {
  BoxGeometry,
  CatmullRomCurve3,
  TubeGeometry,
  TorusGeometry,
  MeshBasicMaterial,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  ExtrudeGeometry,
  Group,
  IcosahedronGeometry,
  InstancedMesh,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  Object3D,
  Quaternion,
  ShadowMaterial,
  RepeatWrapping,
  Shape,
  SRGBColorSpace,
  Vector3,
} from "@glenzli/markdown-book/three";

export const steel = 0x8998a5;
export const timber = 0x80644e;
export const railbed = 0x535761;
export const rubber = 0x202728;
export const amber = 0xf2aa35;
export const oxide = 0xc74730;
export const teal = 0x218a80;
export const ivory = 0xf2e6ca;
export const glass = 0x142c41;
export const tau = Math.PI * 2;

export const surface = (color, settings = {}) =>
  new MeshStandardMaterial({ color, roughness: 0.59, ...settings });

export const enamel = (color) =>
  new MeshPhysicalMaterial({
    color,
    roughness: 0.28,
    metalness: 0.25,
    clearcoat: 0.42,
    clearcoatRoughness: 0.28,
  });

export const glazing = () =>
  new MeshPhysicalMaterial({
    color: glass,
    roughness: 0.155,
    metalness: 0.48,
    clearcoat: 0.63,
  });

function randomFrom(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function textured(color, kind) {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 64;
  const context = canvas.getContext("2d");
  const image = context.createImageData(canvas.width, canvas.height);
  const random = randomFrom(9727);
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const index = (y * canvas.width + x) * 4;
      const speckle = (random() - 0.5) * 55;
      const rings = Math.sin(x * 0.52 + Math.sin(y * 0.089 + x * 0.086));
      const variation =
        kind === "wood" ? rings * 17 + speckle * 0.44 : speckle * 0.68;
      const tone = 218 + variation;
      image.data.set([tone, tone, tone, 255], index);
    }
  }
  context.putImageData(image, 0, 0);
  const map = new CanvasTexture(canvas);
  map.colorSpace = SRGBColorSpace;
  map.wrapS = map.wrapT = RepeatWrapping;
  map.anisotropy = 4;
  return surface(color, { map, roughness: 0.88 });
}

export const woodSleepers = () => textured(timber, "wood");
export const concreteSurface = () => textured(0xbac1bc, "stone");
export const ballastSurface = () => textured(railbed, "stone");

/** Poses are [x, z, yaw, width] at sleeper spacing. */
export function scatterBallast(parent, poses) {
  const count = 55;
  const mesh = new InstancedMesh(
    new IcosahedronGeometry(1, 0),
    surface(0xffffff, { roughness: 0.96 }),
    poses.length * count,
  );
  const pebble = new Object3D();
  const random = randomFrom(24057);
  const palette = [0x646669, 0x8b8a86, 0x50515a, 0x3c3f43, 0x74767b].map(
    (color) => new Color(color),
  );
  for (const [index, [x, z, yaw, width]] of poses.entries()) {
    for (let j = 0; j < count; j++) {
      const along = (random() - 0.5) * 0.37;
      const across = (random() - 0.5) * width;
      pebble.position.set(
        x + along * Math.cos(yaw) + across * Math.sin(yaw),
        -0.168,
        z - along * Math.sin(yaw) + across * Math.cos(yaw),
      );
      pebble.rotation.set(
        random() * Math.PI,
        random() * tau,
        random() * Math.PI,
      );
      const size = 0.027 + random() * 0.049;
      pebble.scale.set(size, size * 0.52, size * (0.76 + random() * 0.46));
      pebble.updateMatrix();
      mesh.setMatrixAt(index * count + j, pebble.matrix);
      mesh.setColorAt(
        index * count + j,
        palette[Math.floor(random() * palette.length)],
      );
    }
  }
  mesh.receiveShadow = true;
  mesh.castShadow = true;
  parent.add(mesh);
}

export function group(parent, x = 0, y = 0, z = 0) {
  const object = new Group();
  object.position.set(x, y, z);
  parent.add(object);
  return object;
}

function solid(parent, shape, material, x, y, z) {
  const mesh = new Mesh(shape, material);
  mesh.position.set(x, y, z);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

export const box = (
  parent,
  material,
  width,
  height,
  depth,
  x = 0,
  y = 0,
  z = 0,
) => solid(parent, new BoxGeometry(width, height, depth), material, x, y, z);

export function bevelBox(
  parent,
  material,
  width,
  height,
  depth,
  x = 0,
  y = 0,
  z = 0,
  bevel = 0.037,
) {
  const edge = Math.min(bevel, width * 0.24, height * 0.24, depth * 0.24);
  const w = width / 2 - edge;
  const h = height / 2 - edge;
  const shape = new Shape();
  shape.moveTo(-w, -h);
  shape.lineTo(w, -h);
  shape.lineTo(w, h);
  shape.lineTo(-w, h);
  shape.closePath();
  const geometry = new ExtrudeGeometry(shape, {
    depth: depth - 2 * edge,
    bevelSize: edge,
    bevelThickness: edge,
    bevelSegments: 3,
  });
  geometry.translate(0, 0, edge - depth / 2);
  return solid(parent, geometry, material, x, y, z);
}

export const cylinder = (
  parent,
  material,
  radius,
  depth,
  x = 0,
  y = 0,
  z = 0,
) =>
  solid(
    parent,
    new CylinderGeometry(radius, radius, depth, 28),
    material,
    x,
    y,
    z,
  );

export function disc(parent, material, radius, depth, x, y, z) {
  const mesh = cylinder(parent, material, radius, depth, x, y, z);
  mesh.rotation.x = Math.PI / 2;
  return mesh;
}

export function ground(scene, y = -0.39) {
  const floor = box(
    scene,
    new ShadowMaterial({ color: 0x061322, opacity: 0.37 }),
    160,
    0.14,
    160,
    0,
    y - 0.07,
  );
  floor.castShadow = false;
}

const up = new Vector3(0, 1, 0);
const direction = new Vector3();
const orientation = new Quaternion();

export function connect(rod, first, second) {
  direction.subVectors(second, first);
  rod.position.copy(first).addScaledVector(direction, 0.5);
  rod.scale.y = direction.length();
  rod.quaternion.copy(
    orientation.setFromUnitVectors(up, direction.normalize()),
  );
}

/** Make both the head and sides of a continuous rail. Each sample is [x, z, halfWidth, runningHeight]. */
export function railStrip(parent, material, samples) {
  const geometry = new BufferGeometry();
  const positions = new Float32Array(samples.length * 12);
  const indices = [];
  for (let i = 1; i < samples.length; i++) {
    const a = (i - 1) * 4;
    const b = i * 4;
    indices.push(
      a,
      b,
      a + 1,
      a + 1,
      b,
      b + 1,
      a + 2,
      b + 2,
      a,
      a,
      b + 2,
      b,
      a + 1,
      b + 1,
      a + 3,
      a + 3,
      b + 1,
      b + 3,
    );
  }
  indices.push(0, 1, 2, 1, 3, 2);
  const end = positions.length / 3 - 4;
  indices.push(end, end + 2, end + 1, end + 1, end + 2, end + 3);
  geometry.setAttribute("position", new BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  const mesh = solid(parent, geometry, material, 0, 0, 0);
  const update = (points) => {
    for (const [i, [x, z, width = 0.037, height = 0]] of points.entries()) {
      const [beforeX, beforeZ] = points[Math.max(0, i - 1)];
      const [afterX, afterZ] = points[Math.min(i + 1, points.length - 1)];
      const length = Math.hypot(afterX - beforeX, afterZ - beforeZ);
      const dx = (width * (beforeZ - afterZ)) / length;
      const dz = (width * (afterX - beforeX)) / length;
      positions.set(
        [
          x + dx,
          height,
          z + dz,
          x - dx,
          height,
          z - dz,
          x + dx,
          height - 0.1,
          z + dz,
          x - dx,
          height - 0.1,
          z - dz,
        ],
        i * 12,
      );
    }
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  };
  update(samples);
  return update;
}

export function straightTrack(parent, length, gauge) {
  const sleepers = woodSleepers();
  const railHead = surface(0xbac5cc, { metalness: 0.75, roughness: 0.25 });
  const railWeb = surface(0x574942, { metalness: 0.43, roughness: 0.58 });
  const clip = surface(0x555651, { metalness: 0.44, roughness: 0.55 });
  const poses = [];
  const plates = [];
  const clips = [];
  bevelBox(
    parent,
    ballastSurface(),
    length + 0.14,
    0.166,
    gauge + 0.98,
    0,
    -0.255,
    0,
  );
  for (let x = -length / 2 + 0.16; x < length / 2; x += 0.56) {
    bevelBox(parent, sleepers, 0.211, 0.105, gauge + 0.76, x, -0.132, 0, 0.019);
    poses.push([x, 0, 0, gauge + 0.88]);
    for (const z of [-gauge / 2, gauge / 2]) {
      plates.push([x, -0.072, z]);
      for (const side of [-1, 1]) {
        clips.push([x + 0.025 * side, -0.063, z + 0.091 * side]);
      }
    }
  }
  const hardware = new Object3D();
  for (const [positions, dimensions] of [
    [plates, [0.15, 0.025, 0.23]],
    [clips, [0.07, 0.037, 0.041]],
  ]) {
    const fasteners = new InstancedMesh(
      new BoxGeometry(...dimensions),
      clip,
      positions.length,
    );
    for (const [i, position] of positions.entries()) {
      hardware.position.set(...position);
      hardware.updateMatrix();
      fasteners.setMatrixAt(i, hardware.matrix);
    }
    fasteners.receiveShadow = true;
    parent.add(fasteners);
  }
  scatterBallast(parent, poses);
  for (const z of [-gauge / 2, gauge / 2]) {
    bevelBox(parent, railHead, length, 0.04, 0.075, 0, -0.02, z, 0.009);
    box(parent, railWeb, length, 0.063, 0.036, 0, -0.059, z);
    box(parent, railWeb, length, 0.018, 0.164, 0, -0.087, z);
  }
}

// Repeated fine details share a single draw call, including the shadow pass.
// Positions are local to the owning (possibly animated) component.
export function repeat(parent, geometry, finish, positions) {
  const mesh = new InstancedMesh(geometry, finish, positions.length);
  const transform = new Object3D();
  positions.forEach(([x, y, z], i) => {
    transform.position.set(x, y, z);
    transform.updateMatrix();
    mesh.setMatrixAt(i, transform.matrix);
  });
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

export function studs(parent, finish, orbit, z, count, size) {
  const bolt = new CylinderGeometry(size, size, size * 0.92, 6);
  bolt.rotateX(Math.PI / 2);
  return repeat(
    parent,
    bolt,
    finish,
    Array.from({ length: count }, (_, i) => [
      orbit * Math.cos((tau * i) / count),
      orbit * Math.sin((tau * i) / count),
      z,
    ]),
  );
}

export function rim(parent, finish, radius, thickness, z) {
  return solid(
    parent,
    new TorusGeometry(radius, thickness, 8, 56),
    finish,
    0,
    0,
    z,
  );
}

export function pipeThrough(parent, finish, radius, points) {
  const curve = new CatmullRomCurve3(points.map((p) => new Vector3(...p)));
  return solid(
    parent,
    new TubeGeometry(curve, Math.max(points.length, 36), radius, 8),
    finish,
    0,
    0,
    0,
  );
}

// Explanatory overlays stay luminous in the shade under a car.
export function marker(color = 0xffc358) {
  return new MeshBasicMaterial({ color, toneMapped: false });
}

export function ease(p, start = 0, end = 1) {
  const u = Math.max(0, Math.min(1, (p - start) / (end - start)));
  return u * u * (3 - 2 * u);
}
