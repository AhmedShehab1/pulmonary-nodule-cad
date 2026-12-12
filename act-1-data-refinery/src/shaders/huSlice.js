export const HU_SLICE_VERTEX_SHADER = `varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

export const HU_SLICE_FRAGMENT_SHADER = `uniform sampler2D rawMap, clampedMap;
uniform float sweep, opacity;
varying vec2 vUv;
void main() {
  vec4 color = mix(texture2D(clampedMap, vUv), texture2D(rawMap, vUv), smoothstep(sweep - 0.03, sweep + 0.03, vUv.x));
  float scanline = smoothstep(0.014, 0.0, abs(vUv.x - sweep)) * step(0.001, sweep) * step(sweep, 0.999);
  color.rgb += vec3(0.2, 0.85, 1.0) * scanline * 1.6;
  color.a = max(color.a, scanline * 0.8);
  float edge = smoothstep(0.0, 0.08, vUv.x) * smoothstep(0.0, 0.08, 1.0 - vUv.x) * smoothstep(0.0, 0.08, vUv.y) * smoothstep(0.0, 0.08, 1.0 - vUv.y);
  gl_FragColor = vec4(color.rgb, color.a * opacity * edge);
}`;
