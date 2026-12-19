// three.js view of the two original meshes. Nothing is re-meshed: each pixel
// of a surface looks up the other solid's voxels and is colored by what it
// finds on either side of the surface.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const VERT = /* glsl */ `
in vec3 position;
uniform mat4 modelMatrix;
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
out vec3 vWorld;
out vec3 vView;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vec4 view = viewMatrix * world;
  vWorld = world.xyz;
  vView = view.xyz;
  gl_Position = projectionMatrix * view;
}`;

const FRAG = /* glsl */ `
precision highp float;
precision highp int;
precision highp usampler3D;

// Voxel grids: one bit per voxel, 32 voxels per texel along x.
uniform usampler3D uSelf;  // the solid this surface belongs to
uniform usampler3D uOther; // the solid it is compared against
uniform vec3 uOrigin;
uniform float uVoxel;
uniform ivec3 uGrid;
// Per class: 0 = on the other solid's surface, 1 = outside it, 2 = inside it.
uniform vec3 uColor[3];
uniform float uAlpha[3];

in vec3 vWorld;
in vec3 vView;
out vec4 outColor;

float voxel(highp usampler3D grid, ivec3 v) {
  if (any(lessThan(v, ivec3(0))) || any(greaterThanEqual(v, uGrid))) return 0.0;
  uint word = texelFetch(grid, ivec3(v.x >> 5, v.y, v.z), 0).r;
  return float((word >> uint(v.x & 31)) & 1u);
}

// How much of the solid surrounds p, from 0 (outside) to 1 (inside), blended
// between the 8 nearest voxel centres so the boundary is not stair-stepped.
float occupancy(highp usampler3D grid, vec3 p) {
  vec3 g = (p - uOrigin) / uVoxel - 0.5;
  ivec3 i = ivec3(floor(g));
  vec3 f = g - floor(g);
  float x00 = mix(voxel(grid, i), voxel(grid, i + ivec3(1, 0, 0)), f.x);
  float x10 = mix(voxel(grid, i + ivec3(0, 1, 0)), voxel(grid, i + ivec3(1, 1, 0)), f.x);
  float x01 = mix(voxel(grid, i + ivec3(0, 0, 1)), voxel(grid, i + ivec3(1, 0, 1)), f.x);
  float x11 = mix(voxel(grid, i + ivec3(0, 1, 1)), voxel(grid, i + ivec3(1, 1, 1)), f.x);
  return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

bool inside(highp usampler3D grid, vec3 p) {
  return occupancy(grid, p) > 0.5;
}

void main() {
  vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  vec3 front = vWorld + n * uVoxel * 0.8;
  vec3 back = vWorld - n * uVoxel * 0.8;
  // A face with its own solid on both sides is internal (overlapping shells): not a real surface.
  if (inside(uSelf, front) && inside(uSelf, back)) discard;
  bool f = inside(uOther, front);
  bool b = inside(uOther, back);
  // On the other solid's surface if it is on one side only, or if this very
  // point sits in its boundary layer (keeps shared edges and corners clean).
  float here = occupancy(uOther, vWorld);
  int cls = (f != b || (here > 0.1 && here < 0.9)) ? 0 : (f ? 2 : 1);
  float alpha = uAlpha[cls];
  if (alpha <= 0.0) discard;

  vec3 nv = normalize(cross(dFdx(vView), dFdy(vView)));
  float light = 0.5 + 0.5 * abs(dot(nv, normalize(vec3(0.35, 0.45, 0.82))));
  outColor = vec4(pow(uColor[cls] * light, vec3(1.0 / 2.2)), alpha);
}`;

const COLORS = {
  same: new THREE.Color("#b9b6ae"),
  added: new THREE.Color("#2fa24f"),
  addedInner: new THREE.Color("#237a3c"),
  removed: new THREE.Color("#d9482f"),
  cut: new THREE.Color("#ef8f7c"),
};

export class Viewer {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor("#ece9e2");
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.1, 5000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(200, -260, 180);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener("change", () => this.draw());
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.show = { same: true, added: true, removed: true, opacity: 1 };
    this.maxTexture = this.renderer.getContext().getParameter(this.renderer.getContext().MAX_3D_TEXTURE_SIZE);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.renderer.domElement;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  draw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = 0;
      this.renderer.render(this.scene, this.camera);
    });
  }

  clear() {
    for (const child of [...this.group.children]) {
      this.group.remove(child);
      child.geometry?.dispose();
      child.material?.dispose();
    }
    this.textures?.forEach((t) => t.dispose());
    this.textures = null;
    this.materials = null;
  }

  /** positions: [A, B] Float32Array triangle soups; bits: [A, B] Uint32Array voxel grids. */
  setResult({ info, positions, bits }) {
    this.clear();
    const [nx, ny, nz] = info.grid;
    this.textures = bits.map((data) => {
      const t = new THREE.Data3DTexture(data, info.wpr, ny, nz);
      t.format = THREE.RedIntegerFormat;
      t.type = THREE.UnsignedIntType;
      t.internalFormat = "R32UI";
      t.minFilter = t.magFilter = THREE.NearestFilter;
      t.unpackAlignment = 4;
      t.needsUpdate = true;
      return t;
    });
    const geometry = positions.map((p) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(p, 3));
      return g;
    });
    const material = (self, transparent) =>
      new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: VERT,
        fragmentShader: FRAG,
        side: THREE.DoubleSide,
        transparent,
        depthWrite: !transparent,
        uniforms: {
          uSelf: { value: this.textures[self] },
          uOther: { value: this.textures[1 - self] },
          uOrigin: { value: new THREE.Vector3(...info.origin) },
          uVoxel: { value: info.voxel },
          uGrid: { value: new THREE.Vector3(nx, ny, nz) },
          uColor: { value: [new THREE.Color(), new THREE.Color(), new THREE.Color()] },
          uAlpha: { value: [0, 0, 0] },
        },
      });
    // B against A's voxels: unchanged surface, added material, freshly cut faces.
    // A against B's voxels: faces now buried under added material, and removed material.
    this.materials = {
      b: material(1, false),
      bGhost: material(1, true),
      a: material(0, false),
      aGhost: material(0, true),
    };
    const add = (geo, mat, order) => {
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = order;
      mesh.frustumCulled = false;
      this.group.add(mesh);
    };
    add(geometry[1], this.materials.b, 0);
    add(geometry[0], this.materials.a, 0);
    add(geometry[1], this.materials.bGhost, 1);
    add(geometry[0], this.materials.aGhost, 2);
    this.apply();
    this.frame(geometry);
  }

  setShow(show) {
    Object.assign(this.show, show);
    this.apply();
  }

  apply() {
    if (!this.materials) return;
    const { same, added, removed, opacity } = this.show;
    const set = (m, colors, alphas) => {
      m.uniforms.uColor.value.forEach((c, i) => c.copy(colors[i]));
      m.uniforms.uAlpha.value = alphas;
      m.visible = alphas.some((x) => x > 0);
    };
    const solid = opacity >= 1;
    set(this.materials.b, [COLORS.same, COLORS.added, COLORS.cut], [same && solid ? 1 : 0, added ? 1 : 0, removed ? 1 : 0]);
    set(this.materials.bGhost, [COLORS.same, COLORS.same, COLORS.same], [same && !solid ? opacity : 0, 0, 0]);
    set(this.materials.a, [COLORS.same, COLORS.same, COLORS.addedInner], [0, 0, added ? 1 : 0]);
    set(this.materials.aGhost, [COLORS.same, COLORS.removed, COLORS.same], [0, removed ? 0.55 : 0, 0]);
    this.draw();
  }

  frame(geometry) {
    const box = new THREE.Box3();
    for (const g of geometry) {
      g.computeBoundingBox();
      box.union(g.boundingBox);
    }
    const center = box.getCenter(new THREE.Vector3());
    const radius = box.getSize(new THREE.Vector3()).length() / 2 || 1;
    // Fit the bounding sphere in the narrower of the two view angles (portrait phones).
    const half = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const narrow = Math.min(half, Math.atan(Math.tan(half) * this.camera.aspect));
    const distance = (radius / Math.sin(narrow)) * 1.05;
    this.controls.target.copy(center);
    this.camera.position.copy(center).add(new THREE.Vector3(0.55, -0.7, 0.45).normalize().multiplyScalar(distance));
    this.camera.near = distance / 200;
    this.camera.far = distance * 20;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.draw();
  }
}
