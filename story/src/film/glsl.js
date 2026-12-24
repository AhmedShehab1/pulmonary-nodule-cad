/** Shader functions shared by several sets. */
export const NOISE = `
float hash1(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float value2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash1(i), hash1(i + vec2(1, 0)), f.x), mix(hash1(i + vec2(0, 1)), hash1(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 5; i++) { s += a * value2(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p; a *= 0.5; }
  return s;
}
`;

/** A low sun, a warm horizon and thin moving cloud. `uSun` points towards the sun. */
export const SKY = `
uniform vec3 uSun, uSkyHigh, uSkyLow, uSunColor;
uniform float uCloud, uSkyTime;
vec3 skyBase(vec3 rd) {
  float h = max(rd.y, 0.0);
  float s = max(dot(rd, uSun), 0.0);
  vec3 c = mix(uSkyLow, uSkyHigh, 1.0 - exp(-h * 6.5));
  c += uSunColor * (0.10 * pow(s, 6.0) + 0.22 * pow(s, 40.0)) * exp(-h * 1.5);
  return c;
}
vec3 sky(vec3 rd) {
  vec3 c = skyBase(rd);
  float s = max(dot(rd, uSun), 0.0);
  c += uSunColor * (smoothstep(0.99965, 0.99985, s) * 14.0 + 0.5 * pow(s, 700.0));
  if (rd.y > 0.01) {
    vec2 q = rd.xz / (rd.y + 0.12) * 0.75 + vec2(uSkyTime * 0.006, 0.0);
    float d = fbm(q * 1.7 + fbm(q * 3.1));
    float cover = smoothstep(0.62 - 0.28 * uCloud, 0.95 - 0.2 * uCloud, d) * smoothstep(0.01, 0.16, rd.y);
    vec3 lit = mix(uSkyHigh * 0.9 + uSkyLow * 0.25, uSunColor * 0.42 + uSkyLow * 0.5, clamp(1.35 - d * 1.25 + 0.5 * pow(s, 4.0), 0.0, 1.0));
    c = mix(c, lit, cover * 0.9);
  }
  return c;
}
`;

export const skyUniforms = () => ({
  uSun: { value: [0.35, 0.16, -0.92] },
  uSkyHigh: { value: [0.08, 0.21, 0.47] },
  uSkyLow: { value: [0.78, 0.55, 0.40] },
  uSunColor: { value: [3.9, 2.5, 1.4] },
  uCloud: { value: 0.75 },
  uSkyTime: { value: 0 },
});
