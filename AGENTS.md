# Agent Instructions

## CodeScene
After changing code, run `code_health_review` on the changed files. If Code Health drops, fix the issues, run the review again, and use `code_health_score` to confirm the result. Before finishing, run `pre_commit_code_health_safeguard` and only stop when it passes.

## Presentations
Follow `presentation/STORY.md` for all presentation acts (Acts I–III):
- Never invent or hand-type metrics; every displayed number must trace to a repo file, notebook output, or cited source.
- Use `presentation/shared/` for act-independent engine, UI, reduced-motion, fallback, and CSS code; keep act-specific scenes, beats, textures, shaders, and `defaultState` keys in the act directory.
- Do not add new runtime presentation libraries; dev-only build tooling belongs in `scripts/` and `package.json`.
- Use real LUNA16 images as evidence (tracked via `presentation/assets/README.md`) and explicitly label procedural medical imagery as `illustration`.
- Follow the color + redundant cue rules (`#ffb02e` amber = nodule/ground truth, `#4fd8ff` cyan = pipeline/model), one idea per beat, patient-level splits, and the credits + `"Research prototype, not a diagnostic tool."` requirement.
