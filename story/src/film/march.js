import { NOISE, SKY } from './glsl.js';

export const LAMPS = 9;

/**
 * The real CT scan, ray-marched and lit like a photograph: shadows and contact light come from
 * volumes baked offline, vessels are solid surfaces, the lung is thin haze that catches light.
 *
 * World units are 100 mm. x runs with the columns, y with the slices (head up), z towards the
 * front of the body (against the rows).
 */
export const MARCH = `
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oDepth;
uniform sampler2D uSceneColor, uSceneDepth;
uniform sampler3D uVol, uLight, uDet, uDetLight, uSkip;
uniform float uBlock; // edge of one skip block, world units
uniform vec3 uHalf, uDetC, uDetH, uEye;
uniform mat3 uBasis;
uniform vec2 uLens, uShift, uClip;
uniform float uVessels, uBones, uHaze, uClose, uStep, uGrow, uSeed, uDay, uNightGlow;
uniform vec3 uKey, uKeyDir, uAbove, uBelow, uRim, uDeep, uPale, uHazeColor;
uniform vec3 uSheetAt, uSheetOn, uSheetColor;
uniform vec4 uLamp[${LAMPS}];
uniform vec3 uLampColor, uHoleC, uHoleH, uCubeC, uLineColor;
uniform float uScene; // 1 when ordinary geometry was drawn behind the scan
uniform float uHole, uCube, uCubeFill, uNodule, uNoduleR, uRest;
uniform int uLampCount;
uniform vec3 uBallC;
uniform float uBall;
uniform mat3 uCubeTurn;
${NOISE}
${SKY}

struct Ray { vec3 color; float alpha; float hit; };

vec3 toTex(vec3 p) { vec3 q = p / uHalf * 0.5 + 0.5; return vec3(q.x, 1.0 - q.z, q.y); }
vec3 toDet(vec3 p) { vec3 q = (p - uDetC) / uDetH * 0.5 + 0.5; return vec3(q.x, 1.0 - q.z, q.y); }
float closeUp(vec3 p) {
  vec3 q = abs((p - uDetC) / uDetH);
  return (1.0 - smoothstep(0.78, 0.97, max(q.x, max(q.y, q.z)))) * uClose;
}
vec2 tissue(vec3 p) {
  float w = closeUp(p);
  vec2 v = w < 1.0 ? texture(uVol, toTex(p)).rg : vec2(0.0);
  if (w > 0.0) v = mix(v, texture(uDet, toDet(p)).rg, w);
  return vec2(v.r, smoothstep(0.35, 0.85, v.g)); // image compression leaves faint values outside the lung
}
vec3 baked(vec3 p) {
  vec3 l = texture(uLight, toTex(p)).rgb;
  float w = closeUp(p);
  return w > 0.0 ? mix(l, texture(uDetLight, toDet(p)).rgb * (0.35 + 0.65 * l.r), w) : l;
}
vec3 slope(vec3 p, float e) {
  return vec3(
    tissue(p + vec3(e, 0, 0)).r - tissue(p - vec3(e, 0, 0)).r,
    tissue(p + vec3(0, e, 0)).r - tissue(p - vec3(0, e, 0)).r,
    tissue(p + vec3(0, 0, e)).r - tissue(p - vec3(0, 0, e)).r);
}
/** Tissue inside the annotated ball is shown at its own, fainter density. */
float nodule(vec3 p, vec2 v) {
  if (uNodule <= 0.0) return 0.0;
  float r = distance(p, uHoleC) / uNoduleR;
  return uNodule * (1.0 - smoothstep(1.05, 1.45, r)) * smoothstep(0.11, 0.24, v.r);
}
/** Vessel and bone are always solid. Below 1 they do not turn to glass, they wear away from the faintest tissue inwards. */
vec2 solids(vec2 v) {
  float thin = (1.0 - uVessels) * 0.75, worn = (1.0 - uBones) * 0.25;
  return vec2(
    uVessels > 0.0 ? v.g * smoothstep(0.20 + thin, 0.42 + thin, v.r) : 0.0,
    uBones > 0.0 ? (1.0 - v.g) * smoothstep(0.76 + worn, 0.95 + worn, v.r) : 0.0);
}
vec3 lamps(vec3 p, vec3 n) {
  vec3 sum = vec3(0.0);
  for (int i = 0; i < uLampCount; i++) {
    vec3 d = uLamp[i].xyz - p;
    float r2 = dot(d, d);
    float face = max(dot(n, d) / sqrt(r2 + 1e-6) * 0.7 + 0.3, 0.0);
    sum += uLampColor * uLamp[i].w * face / (1.0 + r2 * 60.0);
  }
  return sum;
}
vec3 surface(vec3 p, vec3 rd, vec2 v, vec3 s, vec3 l) {
  vec3 g = slope(p, uStep * 1.6);
  float m = length(g);
  vec3 n = m > 1e-4 ? -g / m : -rd;
  float open = mix(l.r, l.g, uBones);
  float bone = s.y / (s.x + s.y + s.z + 1e-5);
  vec3 base = mix(mix(uDeep, uPale, smoothstep(0.28, 0.62, v.r)), vec3(0.78, 0.68, 0.54), bone);
  base = mix(base, vec3(1.0, 0.40, 0.06), s.z / (s.x + s.y + s.z + 1e-5));
  vec3 light = uKey * max((dot(n, uKeyDir) + 0.28) / 1.28, 0.0) * open;
  light += mix(uBelow, uAbove, n.y * 0.5 + 0.5) * l.b;
  light += lamps(p, n);
  float shine = pow(max(dot(n, normalize(uKeyDir - rd)), 0.0), 50.0) * open * (1.0 - 0.7 * bone);
  float rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
  return base * light + uKey * shine * 0.22 + uRim * rim * (0.25 + 0.75 * l.b);
}
/** Laser sheets: the ray meets each one at a single point, where the real slice lights up. */
void sheets(vec3 ro, vec3 rd, vec2 span, inout Ray ray) {
  vec3 at = (uSheetAt - ro) / rd;
  for (int i = 0; i < 3; i++) {
    if (uSheetOn[i] <= 0.0 || at[i] < span.x || at[i] > span.y) continue;
    vec2 v = tissue(ro + rd * at[i]);
    float flesh = smoothstep(0.10, 0.62, v.r);
    float glow = 0.035 * v.g + flesh * (0.10 + 0.95 * smoothstep(0.66, 1.0, v.r)) + 1.1 * v.g * smoothstep(0.16, 0.5, v.r);
    float seen = at[i] < ray.hit ? 1.0 : 1.0 - ray.alpha;
    float cover = uSheetOn[i] * flesh * 0.22 * seen;
    ray.color = ray.color * (1.0 - cover) + uSheetColor * uSheetOn[i] * glow * seen;
    ray.alpha = max(ray.alpha, cover);
  }
}
vec2 slab(vec3 ro, vec3 rd, vec3 c, vec3 h) {
  vec3 inv = 1.0 / rd, a = (c - h - ro) * inv, b = (c + h - ro) * inv, lo = min(a, b), hi = max(a, b);
  return vec2(max(max(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
}
bool inHole(vec3 p) { vec3 q = abs(p - uHoleC) - uHoleH; return max(q.x, max(q.y, q.z)) < 0.0; }

/** How far it is safe to jump: distance to the nearest block that holds visible tissue. */
float leap(vec3 p) {
  vec2 d = texture(uSkip, toTex(p)).rg * 255.0;
  float blocks = min(uVessels > 0.0 ? d.x : 99.0, uBones > 0.0 ? d.y : 99.0);
  if (uNodule > 0.0 && distance(p, uHoleC) < uNoduleR * 1.6 + uBlock * 2.0) blocks = 0.0;
  return (blocks - 1.0) * uBlock;
}

/** Vessels, bone and nodule: solid surfaces, found by jumping over everything empty. */
void solidPass(vec3 ro, vec3 rd, vec2 span, bool cube, inout Ray ray) {
  float t = span.x + uStep * hash1(gl_FragCoord.xy + uSeed);
  for (int i = 0; i < 190; i++) {
    if (t > span.y || ray.alpha > 0.96) break;
    vec3 p = ro + rd * t;
    float jump = leap(p);
    float fine = max(uStep, t * uGrow);
    if (jump > fine) {
      t += jump;
      continue;
    }
    vec2 v = tissue(p);
    float keep = cube || uHole <= 0.0 || !inHole(p) ? 1.0 : 1.0 - uHole;
    vec3 s = vec3(solids(v), nodule(p, v)) * keep;
    float solid = (s.x + s.y + s.z) * 300.0;
    if (solid > 0.5) {
      float a = (1.0 - exp(-solid * fine)) * (1.0 - ray.alpha);
      ray.color += surface(p, rd, v, s, baked(p)) * a * (cube ? 1.0 : uRest);
      if (ray.alpha < 0.5 && ray.alpha + a >= 0.5) ray.hit = t;
      ray.alpha += a;
    }
    t += fine;
  }
}

/** The air of the lung: a few samples in front of whatever solid was hit. */
void hazePass(vec3 ro, vec3 rd, vec2 span, bool cube, inout Ray ray) {
  float end = min(span.y, ray.hit), dt = (end - span.x) / 15.0;
  if (dt <= 0.0) return;
  float t = span.x + dt * hash1(gl_FragCoord.yx + uSeed), clear = 1.0;
  vec3 air = vec3(0.0);
  for (int i = 0; i < 15; i++) {
    vec3 p = ro + rd * t;
    float lung = tissue(p).g;
    if (lung > 0.01) {
      vec3 l = baked(p);
      float a = 1.0 - exp(-lung * uHaze * 0.16 * dt);
      air += uHazeColor * (0.22 * l.b + 0.9 * mix(l.r, l.g, uBones)) * a * clear * (cube ? 1.0 : uRest);
      clear *= 1.0 - a;
    }
    t += dt;
  }
  ray.color = air + ray.color * clear;
  ray.alpha = 1.0 - clear * (1.0 - ray.alpha);
}

void march(vec3 ro, vec3 rd, vec2 span, bool cube, inout Ray ray) {
  Ray own = Ray(vec3(0.0), 0.0, 1e3);
  if (uVessels + uBones + uNodule > 0.0) solidPass(ro, rd, span, cube, own);
  if (uHaze > 0.0) hazePass(ro, rd, span, cube, own);
  if (!cube) sheets(ro, rd, span, own);
  ray.color += own.color * (1.0 - ray.alpha);
  if (ray.alpha < 0.5 && own.hit < ray.hit) ray.hit = own.hit;
  ray.alpha += own.alpha * (1.0 - ray.alpha);
}
float frame(vec3 q, float w) {
  vec3 a = abs(q);
  float hi = max(a.x, max(a.y, a.z)), lo = min(a.x, min(a.y, a.z));
  return smoothstep(1.0 - w, 1.0 - w * 0.35, a.x + a.y + a.z - hi - lo);
}
/** The cut-out: a glass block with the same tissue inside, wherever it has been moved to. */
void cutOut(vec3 rd, float far, inout Ray ray) {
  mat3 back = transpose(uCubeTurn);
  vec3 ro = back * (uEye - uCubeC) + uHoleC, d = back * rd;
  vec2 span = slab(ro, d, uHoleC, uHoleH * 1.002);
  if (span.y <= max(span.x, 0.0) || span.x > far) return;
  span.x = max(span.x, 0.0);
  float w = 0.0022 * span.x / uHoleH.x + 0.006;
  float near = frame((ro + d * span.x - uHoleC) / uHoleH, w);
  ray.color += uLineColor * near * uCube * 1.5;
  ray.alpha = max(ray.alpha, near * uCube * 0.8);
  if (near * uCube > 0.4) ray.hit = span.x;
  if (uCubeFill > 0.0) {
    march(ro, d, span, true, ray);
    vec3 glass = vec3(0.012, 0.020, 0.026) * uCubeFill;
    ray.color += glass * (1.0 - ray.alpha);
    ray.alpha += 0.55 * uCubeFill * (1.0 - ray.alpha);
    if (ray.hit > far) ray.hit = span.x;
  }
  ray.color += uLineColor * frame((ro + d * span.y - uHoleC) / uHoleH, w) * uCube * 0.5 * (1.0 - ray.alpha);
}

/** A thin glass ball with the annotated centre and diameter: the scout's training target. */
void ball(vec3 rd, inout Ray ray) {
  vec3 o = uEye - uBallC;
  float b = dot(o, rd), r = uNoduleR * uBall, h = b * b - dot(o, o) + r * r;
  if (h <= 0.0 || -b - sqrt(h) > ray.hit) return;
  float near = -b - sqrt(h);
  vec3 n = normalize(o + rd * near);
  float rim = pow(1.0 - max(dot(n, -rd), 0.0), 2.2);
  float shine = pow(max(dot(n, normalize(uKeyDir - rd)), 0.0), 90.0);
  vec3 c = uLampColor * (0.10 + 1.9 * rim) + vec3(1.0, 0.92, 0.8) * shine * 1.6;
  float edge = smoothstep(0.0, 2.6e-5, h); // soften the outline to about a pixel
  ray.color = ray.color * (1.0 - 0.25 * rim * edge) + c * 0.8 * edge;
  ray.alpha = max(ray.alpha, (0.25 + 0.6 * rim) * edge);
  ray.hit = min(ray.hit, near);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0 - uShift;
  vec3 local = normalize(vec3(ndc * uLens, 1.0));
  vec3 rd = uBasis * local;
  float z = uScene > 0.5 ? texture(uSceneDepth, vUv).r : 1.0;
  float far = z >= 1.0 ? 60.0 : uClip.x * uClip.y / (uClip.y - z * (uClip.y - uClip.x)) / local.z;
  vec3 back = uScene > 0.5 ? texture(uSceneColor, vUv).rgb : vec3(0.0);
  if (z >= 1.0) {
    vec3 night = uHazeColor * uNightGlow * (0.55 + 0.45 * rd.y) * exp(-2.2 * dot(ndc * vec2(0.8, 1.0), ndc * vec2(0.8, 1.0)) * 0.35);
    back += uDay > 0.002 ? mix(night, sky(rd), uDay) : night;
  }

  Ray ray = Ray(vec3(0.0), 0.0, 1e3);
  if (uCube + uCubeFill > 0.0) cutOut(rd, far, ray);
  if (uVessels + uBones + uHaze + uSheetOn.x + uSheetOn.y + uSheetOn.z > 0.0) {
    vec2 span = slab(uEye, rd, vec3(0.0), uHalf);
    span = vec2(max(span.x, 0.02), min(span.y, far));
    if (span.y > span.x) march(uEye, rd, span, false, ray);
  }
  if (uBall > 0.001) ball(rd, ray);
  float stop = min(ray.hit, far);
  for (int i = 0; i < uLampCount; i++) {
    vec3 d = uLamp[i].xyz - uEye;
    float along = dot(d, rd), h = sqrt(max(dot(d, d) - along * along, 2e-5));
    float glow = (atan((stop - along) / h) + atan(along / h)) / h;
    ray.color += uLampColor * uLamp[i].w * glow * 0.0011;
  }
  oColor = vec4(ray.color + back * (1.0 - ray.alpha), 1.0);
  oDepth = vec4(stop, ray.hit < far ? ray.alpha : 0.0, 0.0, 1.0);
}
`;
