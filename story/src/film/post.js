import { createTarget } from './gl.js';

const BLOOM_LEVELS = 6;

const FOCUS = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor, uDepth;
uniform vec2 uTexel;
uniform float uFocus, uAperture, uMax;
float blur(float d) { return clamp(abs(d - uFocus) / max(d, 0.02) * uAperture, 0.0, uMax); }
void main() {
  vec4 center = texture(uColor, vUv);
  float dc = texture(uDepth, vUv).r;
  float rc = blur(dc);
  vec3 sum = center.rgb;
  float total = 1.0;
  float spin = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831;
  for (int i = 1; i < 36; i++) {
    float r = sqrt(float(i) / 36.0) * uMax;
    float a = float(i) * 2.39996 + spin;
    vec2 at = vUv + vec2(cos(a), sin(a)) * r * uTexel;
    float d = texture(uDepth, at).r;
    float rs = blur(d);
    if (d > dc) rs = min(rs, rc * 1.4);
    float w = smoothstep(r - 1.5, r + 1.5, rs);
    sum += texture(uColor, at).rgb * w;
    total += w;
  }
  o = vec4(sum / total, rc);
}
`;

/** Puts the half-size blur back into the sharp picture, only where the picture is out of focus. */
const SETTLE = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor, uSoft, uDepth;
uniform float uFocus, uAperture, uMax;
void main() {
  float d = texture(uDepth, vUv).r;
  float own = clamp(abs(d - uFocus) / max(d, 0.02) * uAperture, 0.0, uMax);
  vec4 soft = texture(uSoft, vUv);
  o = vec4(mix(texture(uColor, vUv).rgb, soft.rgb, smoothstep(0.35, 1.6, own)), 1.0);
}
`;

const DOWN = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor;
uniform vec2 uTexel;
uniform float uFirst;
vec3 at(float x, float y) { return texture(uColor, vUv + vec2(x, y) * uTexel).rgb; }
vec3 calm(vec3 c) { return uFirst > 0.5 ? c / (1.0 + 0.12 * max(c.r, max(c.g, c.b))) : c; }
void main() {
  vec3 mid = calm(at(-1.,-1.)) + calm(at(1.,-1.)) + calm(at(-1.,1.)) + calm(at(1.,1.));
  vec3 far = at(-2.,-2.) + at(2.,-2.) + at(-2.,2.) + at(2.,2.);
  vec3 side = at(0.,-2.) + at(-2.,0.) + at(2.,0.) + at(0.,2.);
  o = vec4(mid * 0.125 + far * 0.03125 + side * 0.0625 + at(0.,0.) * 0.125, 1.0);
}
`;

const UP = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor, uBase;
uniform vec2 uTexel;
uniform float uSpread;
void main() {
  vec3 s = vec3(0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    float w = (2.0 - abs(float(x))) * (2.0 - abs(float(y))) / 16.0;
    s += texture(uColor, vUv + vec2(x, y) * uTexel).rgb * w;
  }
  o = vec4(mix(texture(uBase, vUv).rgb, s, uSpread), 1.0);
}
`;

/** The outgoing and the incoming picture during a change of scene, before any glow is added. */
const MIX = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor, uOther;
uniform float uMix, uKind, uTime;
vec3 look(sampler2D source, vec2 uv) { return texture(source, uv).rgb; }
float noise(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + uTime) * 43758.5453); }

void main() {
  vec3 c;
  if (uKind < 0.5) {
    c = mix(look(uOther, vUv), look(uColor, vUv), smoothstep(0.0, 1.0, uMix));
  } else if (uKind > 1.5) {
    // Through darkness (2) or through light (3): the cut itself is never seen.
    float gone = 1.0 - abs(uMix * 2.0 - 1.0);
    float cut = uKind < 2.5 ? step(0.5, uMix) : smoothstep(0.38, 0.62, uMix); // nothing to hide in the dark
    c = mix(look(uOther, vUv), look(uColor, vUv), cut);
    if (uKind < 2.5) c *= pow(1.0 - gone, 1.6);
    else c = c * (1.0 + 5.0 * gone * gone) + vec3(1.0, 0.76, 0.46) * pow(gone, 3.0) * 4.5;
  } else {
    // Push through: the old picture rushes past while the new one settles into place.
    float p = smoothstep(0.0, 1.0, uMix);
    vec2 q = vUv - 0.5;
    vec3 a = vec3(0.0), b = vec3(0.0);
    for (int i = 0; i < 12; i++) {
      float s = (float(i) + noise(gl_FragCoord.xy)) / 12.0;
      a += look(uOther, 0.5 + q * (1.0 - p * (0.55 + 0.22 * s)));
      b += look(uColor, 0.5 + q * (1.0 + (1.0 - p) * (0.25 + 0.2 * s)));
    }
    c = mix(a, b, smoothstep(0.35, 0.75, uMix)) / 12.0;
  }
  o = vec4(c, 1.0);
}
`;

const FINISH = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor, uBloom;
uniform float uBloomMix, uExposure, uContrast, uSaturation, uVignette, uGrain, uTime, uAspect, uBlack;
uniform vec3 uTint;

// AgX-style film curve (Troy Sobotka's transform, polynomial fit by Benjamin Wrensch).
vec3 film(vec3 c) {
  const mat3 into = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  c = clamp((log2(max(into * c, 1e-10)) + 12.47393) / (4.026069 + 12.47393), 0.0, 1.0);
  vec3 x2 = c * c, x4 = x2 * x2;
  c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
  c = pow(max(c, 0.0), vec3(uContrast));
  c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, uSaturation);
  const mat3 back = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  return clamp(back * c, 0.0, 1.0);
}
float noise(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + uTime) * 43758.5453); }

void main() {
  vec3 c = texture(uColor, vUv).rgb;
  c = mix(c, texture(uBloom, vUv).rgb, uBloomMix);
  vec2 v = (vUv - 0.5) * vec2(uAspect, 1.0);
  c *= uExposure * uTint * (1.0 - uVignette * smoothstep(0.25, 1.05, length(v)));
  c = film(c) * (1.0 - uBlack);
  float g = noise(gl_FragCoord.xy) + noise(gl_FragCoord.yx + 17.0) - 1.0;
  c += g * uGrain * (0.35 + 0.65 * (1.0 - dot(c, vec3(0.333))));
  o = vec4(c, 1.0);
}
`;

/**
 * Turns a linear HDR picture with depth into the final frame: lens blur, glow, film curve,
 * grain and the mix between two sets.
 */
export function createPost({ pass }) {
  const focus = pass(FOCUS, { uColor: null, uDepth: null, uTexel: [0, 0], uFocus: 3, uAperture: 0, uMax: 20 });
  const down = pass(DOWN, { uColor: null, uTexel: [0, 0], uFirst: 0 });
  const up = pass(UP, { uColor: null, uBase: null, uTexel: [0, 0], uSpread: 0.6 });
  const finish = pass(FINISH, {
    uColor: null, uBloom: null, uBloomMix: 0.06, uExposure: 1, uContrast: 1, uSaturation: 1,
    uVignette: 0.4, uGrain: 0.03, uTime: 0, uAspect: 1.6, uBlack: 0, uTint: [1, 1, 1],
  });
  const mixer = pass(MIX, { uColor: null, uOther: null, uMix: 0, uKind: 0, uTime: 0 });
  const mixed = createTarget();
  const settle = pass(SETTLE, { uColor: null, uSoft: null, uDepth: null, uFocus: 3, uAperture: 0, uMax: 10 });
  const lens = [createTarget(), createTarget()];
  const soft = createTarget(); // half size
  const chain = Array.from({ length: BLOOM_LEVELS }, () => createTarget());
  const rises = Array.from({ length: BLOOM_LEVELS - 1 }, () => createTarget());
  let size = { width: 4, height: 4 };

  function resize(width, height) {
    size = { width, height };
    lens.forEach((target) => target.setSize(width, height));
    soft.setSize(width >> 1, height >> 1);
    mixed.setSize(width, height);
    const half = (level) => [Math.max(2, width >> (level + 1)), Math.max(2, height >> (level + 1))];
    chain.forEach((target, i) => target.setSize(...half(i)));
    rises.forEach((target, i) => target.setSize(...half(i)));
  }

  /** Lens blur into one of two buffers, so both sets of a transition can have their own focus. */
  function applyLens(slot, picture, { focus: distance, aperture }) {
    if (aperture <= 0.001) {
      return picture.color;
    }
    const shared = { uDepth: picture.depth, uFocus: distance, uAperture: (aperture * size.height) / 2, uMax: size.height * 0.008 };
    [focus, settle].forEach(({ u }) => Object.entries(shared).forEach(([key, value]) => { u[key].value = value; }));
    focus.u.uColor.value = picture.color;
    focus.u.uTexel.value = [2 / size.width, 2 / size.height];
    focus.render(soft);
    settle.u.uColor.value = picture.color;
    settle.u.uSoft.value = soft.texture;
    settle.render(lens[slot]);
    return lens[slot].texture;
  }

  function applyBloom(texture) {
    let source = { texture, width: size.width, height: size.height };
    chain.forEach((target, i) => {
      down.u.uColor.value = source.texture;
      down.u.uTexel.value = [1 / source.width, 1 / source.height];
      down.u.uFirst.value = i === 0 ? 1 : 0;
      down.render(target);
      source = target;
    });
    for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
      up.u.uColor.value = source.texture;
      up.u.uBase.value = chain[i].texture;
      up.u.uTexel.value = [1 / source.width, 1 / source.height];
      up.render(rises[i]);
      source = rises[i];
    }
    return source.texture;
  }

  /** Both pictures as one, so that the glow follows the change instead of switching halfway. */
  function applyMix(values) {
    Object.entries(values).forEach(([key, value]) => { mixer.u[key].value = value; });
    mixer.render(mixed);
    return mixed.texture;
  }

  /** `grade` holds the finishing values; `other` is the outgoing set during a transition. */
  function present({ color, other = null, mix = 0, kind = 0, grade, time }) {
    const u = finish.u;
    const uTime = (time * 7.13) % 61;
    const picture = other ? applyMix({ uColor: color, uOther: other, uMix: mix, uKind: kind, uTime }) : color;
    u.uBloom.value = applyBloom(picture);
    u.uColor.value = picture;
    u.uAspect.value = size.width / size.height;
    u.uTime.value = uTime;
    u.uBloomMix.value = grade.bloom;
    u.uExposure.value = grade.exposure;
    u.uContrast.value = grade.contrast;
    u.uSaturation.value = grade.saturation;
    u.uVignette.value = grade.vignette;
    u.uGrain.value = grade.grain;
    u.uBlack.value = grade.black;
    u.uTint.value = [1 + grade.warmth * 0.1, 1, 1 - grade.warmth * 0.1];
    finish.render(null);
  }

  return { resize, applyLens, present };
}
