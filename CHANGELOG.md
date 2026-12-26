# Changelog

## 0.4.1 — 2026-12-20

### Changed
- `<light>` is gentler, after the first real test (NoobAI): strength 0.3 looked right, 0.6 washed out, 0.9 burnt the lit side to white and lost its lines. Now 0.5 (the default) is about the old 0.3 and 1 about the old 0.6, so the whole range is usable
- `<light>` stops pushing at 75% of the steps instead of 85%, leaving the model more steps to redraw lines and colour

## 0.4.0 — 2026-12-20

### Added
- `<tone:-0.4>`: tilts the starting noise darker (−) or lighter (+), so the whole scene is built darker or lighter. Changes the layout too. txt2img only
- `<splotch:0.4>`, `<splotch:0.4:small>`: soft random light and dark patches in the starting noise, decided by the seed, for more variety in composition and light. Sizes big (default), medium, small. txt2img only
- Both use the VAE's own dark and light, and build on noise another extension may already have changed
- Hover popups for both, with an example of the patches for `<splotch>`; `<tone:dark>` offers `<tone:-0.4>` as a fix

## 0.3.0 — 2026-12-20

### Changed
- `<light>` works differently. It no longer changes the starting noise, which changed the whole layout (pose, clothes, room) while barely changing the light. Now the seed decides the layout as usual, and from 20% to 85% of the steps the model's picture is pushed lighter or darker in big, soft areas after CFG. Same seed, same image, different light
- `<light>` now also works in img2img

### Added
- README: how to compare lights with the X/Y/Z plot

## 0.2.0 — 2026-12-20

### Added
- `<bigres:auto>` or `<bigres:1.5>`: big images in one pass without duplicated characters, using Kohya's Deep Shrink (the layout is planned at normal size for the first 35% of the steps). `auto` works out the factor from the size. txt2img only
- `<light:preset>` and `<light:preset:strength>`: top, bottom, left, right, spotlight, silhouette, dark, bright. Nudges the starting noise towards bright and dark areas, measured through the loaded model's own VAE. txt2img only
- A big `<size>` now offers `<size:…> <bigres:auto>` as a one-click fix, and the warning goes away when `<bigres>` is in the prompt
- `<bigres>` at normal size says that it does nothing; `<bigres>` and `<light>` in img2img say that they are skipped
- The API accepts the Width and Height sliders, for the `<bigres>` explanation, and sends a small light map for the highlighter's popup
- Tests for both tags

### Not added
- A separate LoRA fade tag: Forge Neo's own `<lora:name:[0@0,1@0.5]>` already does it (see the README)

## 0.1.0 — 2026-12-20

First version.

### Added
- Recipe tags in the positive prompt: `<steps:28>`, `<sampler:Euler a>`, `<scheduler:Karras>`, `<seed:1234>`, `<size:832x1216>`
- `<cfg:…>` with three forms: a fixed value `<cfg:5>`, a switch `<cfg:7:4:0.4>` and a glide `<cfg:7::4>`. Switch points are a share of the steps, rounded like Forge's `[from:to:when]`. Forge's Skip Early CFG and NGMS still apply. A schedule starting at CFG 1 keeps the negative prompt
- `<detail:±amount>` (−1 to +1): more or less fine detail by adjusting the noise level the model is told during the middle steps
- Checks for every tag, with plain messages and a suggested fix: typos in tag, sampler and schedule names, numbers out of range, step numbers instead of shares, a missing switch point, sizes that don't divide by 8, tags in the negative prompt, repeated tags
- Warnings tuned for Illustrious and NoobAI (eps): CFG above 9, very low CFG, very big or very small sizes, few or many steps
- Problems printed in the console and shown under the generated image
- All tags, descriptions and limits in one file, `tags.json`
- API for the prompt highlighter: `/prompt-controls/api/tags` and `/prompt-controls/api/check`
- Settings → Prompt Controls
- Tests for the tag reading and for a run against a fake Forge

### Known limits
- The strength of `<detail>` is a first guess and may be adjusted after testing
- CFG and detail are not applied to the Hires Fix pass
