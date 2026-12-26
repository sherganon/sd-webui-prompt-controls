# Prompt Controls for Forge Neo

**Set generation settings right in the prompt, and change CFG, detail and light while the image is being made.**

An extension for [Stable Diffusion WebUI Forge – Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo). Short tags like `<cfg:7::4>` or `<light:left>` go into your positive prompt, next to the words.

```
anthro fox, rain-soaked city at night, neon reflections, wet fur,
<steps:28> <sampler:Euler a> <size:832x1216> <cfg:7::4> <detail:+0.3>
```

The tags stay in the prompt, so they are saved in the image's PNG info. Copying a prompt (or Send to txt2img, or a character card) copies its whole recipe, not just the words.

## Installation

1. In Forge Neo, open **Extensions → Install from URL**
2. Paste `https://github.com/sherganon/sd-webui-prompt-controls` and click **Install**
3. **Fully restart Forge** (close the console window and run `webui-user.bat` again). "Reload UI" is not enough the first time

There is nothing to click afterwards: just write the tags in the positive prompt. No extra packages are needed.

**Manual install:** download the repo as a zip and unpack it into `sd-webui-forge-neo/extensions/sd-webui-prompt-controls/`.

### Updating
**Extensions → Check for updates → Apply and restart UI.** After an update, fully restart Forge once.

## The tags

| Tag | What it does |
|---|---|
| `<steps:28>` | number of steps (replaces the Steps slider) |
| `<sampler:Euler a>` | sampler, written as in Forge's list; upper or lower case doesn't matter |
| `<scheduler:Karras>` | schedule type, written as in Forge's list |
| `<seed:1234>` | seed; `<seed:-1>` for random |
| `<size:832x1216>` | width x height |
| `<cfg:5>` | CFG |
| `<detail:+0.3>` | more (+) or less (−) fine detail, from −1 to +1 |
| `<bigres:auto>` | big images without duplicated characters (txt2img) |
| `<light:left>` | make areas lighter or darker without changing the layout |
| `<tone:-0.4>` | tilt the whole image darker (−) or lighter (+) from the start; the layout changes too (txt2img) |
| `<splotch:0.4>` | random light and dark patches at the start, for more variety between seeds (txt2img) |

The sliders in the UI don't move, but the image info shows the values that were really used.

## CFG that changes during the image

Early steps decide the layout, late steps the fine detail. A CFG tag can give them different values:

| Write | Means |
|---|---|
| `<cfg:5>` | CFG 5 the whole time |
| `<cfg:7:4:0.4>` | 7, then **switch** to 4 at 40% of the steps (`40%` works too) |
| `<cfg:7::4>` | **glide** smoothly from 7 at the start to 4 at the end |

One colon is a hard switch, like Forge's `[wolf:fox:0.4]`. Two colons is a smooth glide. Points are always a share of the steps (`0.4` or `40%`), never a step number, so they stay in place when you change Steps.

Ideas:

- `<cfg:7::4>`: follows the prompt firmly while the layout forms, then softer colours and less burnt fur and skin.
- `<cfg:3:6:0.3>`: loose start for more varied poses and layouts, then normal CFG.
- Illustrious and NoobAI (eps) models usually work best between 4 and 7. Above about 9 they tend to look burnt.

## Detail

`<detail:+0.3>` adds fine detail such as fur strands, rain and texture. `<detail:-0.3>` makes the image smoother and cleaner. It works by telling the model there is a little less (or more) noise left than there really is, mostly during the middle steps. It costs no extra time or VRAM.

+0.2 to +0.5 is a good range. Very high values add grain.

## Big images

Illustrious and NoobAI are trained on images of about 1 megapixel (1024x1024, 832x1216…). Much bigger, they draw two heads, duplicated characters or stretched bodies, because the layout is planned for a bigger canvas than they know.

Set the big size you want and add `<bigres:auto>`:

```
<size:1248x1824> <bigres:auto>
```

For the first 35% of the steps, while the layout is decided, the model works inside as if the image were normal size (here about 848x1240). After that it draws the detail at the full 1248x1824. One pass, no Hires Fix. This is Kohya's "Deep Shrink". Instead of `auto` you can give the factor yourself: `<bigres:1.5>` means 1.5 times the normal width and height.

A bigger image still takes longer and needs more VRAM than a normal one, just not a second pass. With `<bigres>` in the prompt, the size warning goes away; without it, a big `<size>` gets a yellow warning with a button that adds `<bigres:auto>`.

## Light

`<light:…>` makes big, soft areas of the image lighter or darker:

| Write | Means |
|---|---|
| `<light:top>` (`bottom`, `left`, `right`) | light from that side, dark on the other |
| `<light:spotlight>` | bright middle, dark edges |
| `<light:silhouette>` | dark middle, bright edges |
| `<light:dark>` / `<light:bright>` | darker / brighter overall |
| `<light:left:0.7>` | a strength from 0 to 1 (0.5 if left out) |

The seed decides the pose and layout exactly as without the tag: nothing changes during the first 20% of the steps. From there to 75%, the model's picture is pushed lighter or darker in those areas, and the model draws the detail to fit the new light. The last quarter of the steps is left to the model, so it can clean up lines and colours. So the same seed gives the same image, lit differently.

0.3 to 0.7 is a natural range. At 1 the lit side starts to pale and the dark side gets very dark.

What "dark" and "light" are is measured once through your model's own VAE, so it fits whatever model is loaded. It works in txt2img and img2img, and best together with lighting words in the prompt (`dramatic lighting, sidelighting, dark background`).

### Comparing lights with the X/Y/Z plot

1. Generate once and keep the seed (♻️ next to the Seed field).
2. Put `<light:left:0>` in the positive prompt. Strength 0 does nothing, so this is your "before".
3. Script → X/Y/Z plot, X type **Prompt S/R**, X values starting with exactly that tag:
   `<light:left:0>, <light:left:0.5>, <light:left:1>` or `<light:left:0>, <light:left:0.7>, <light:spotlight:0.7>, <light:dark:0.7>`
4. Generate once: you get one labelled image per value.

## Tone and splotches: the starting noise

These two change the noise the image starts from, before anything has formed. The model then builds the whole scene around it, so **the layout changes too**. That's the difference to `<light>`, which keeps the layout and only relights it. Think of them as a knob that tilts the image a certain way, not as precise lighting.

| Tag | What it does |
|---|---|
| `<tone:-0.4>` | the whole scene comes out darker and moodier; −0.2 to −0.5 is a good range |
| `<tone:+0.2>` | lighter; this tends to make things more chaotic rather than simply brighter |
| `<splotch:0.4>` | soft random light and dark patches; strength 0 to 1 |
| `<splotch:0.4:small>` | patch size: `big` (a few big patches, the default), `medium` or `small` |
| `<splotch:small>` | just a size, strength 0.4 |

- The **seed decides the patches**, so the same seed gives the same image again. Each image in a batch gets its own patches.
- `<splotch>` at 0.2 to 0.5 nudges composition and light. Around 0.7 and up the patches take over, and at 1 the image can break up into black and white shapes.
- Both can be used together, and with `<light>`: `<tone:-0.3> <light:spotlight:0.6>` for a dark scene with a lit middle.
- What "dark" and "light" are is measured through your model's own VAE, like `<light>`.
- txt2img only. They work together with other extensions that change the starting noise.

## Fading a LoRA in or out

Forge Neo already has this built in: `<lora:inkStyle:[0@0,1@0.5]>` means strength 0 at the start and 1 from halfway. It needs "Diffusion in Low Bits" at the top of Forge set to one of the "(fp16 LoRA)" options, which Forge says is slower. The prompt highlighter explains these tags when you rest the mouse on them.

## Rules

- **Positive prompt only.** In the negative prompt Forge doesn't remove `<…>` tags, so the model would read them as words.
- **The last one wins.** If a tag is written twice, the later one is used.
- **Broken tags are ignored.** The image is still made with your normal settings. What went wrong is printed in the console and shown under the image, with how to fix it.
- **Tags in comments** (`# …`, `// …`, `/* … */`) are ignored when Forge's "Remove Comments from Prompts" is on.
- CFG, detail, big images, light, tone and splotches apply to the normal pass, not to a Hires Fix pass. Big images, tone and splotches only work in txt2img.
- How strong `<detail>`, `<light>`, `<tone>` and `<splotch>` are is a first guess and may change after more testing.

## Settings

Settings → Prompt Controls: turn the tags on or off, and show or hide problems under the generated image.

## With Prompt Highlighter

With [Prompt Highlighter](https://github.com/sherganon/sd-webui-prompt-highlighter) (1.2.0 or newer) installed, these tags get their own colours, problems are underlined (red: ignored, yellow: works but maybe not as you meant), and resting the mouse on a tag shows what it does with your numbers, what's wrong, a button that fixes it, and a small chart for CFG and detail.

## For other extensions

- `GET /prompt-controls/api/tags`: every tag with its description, syntax and limits (from `tags.json`), plus Forge's samplers and schedule types.
- `POST /prompt-controls/api/check` with `{"text": "...", "positive": true, "steps": 28}`: every tag found, its position in the text, whether it is used, its problems (with a ready replacement where there is one) and a sentence about what it does with the real numbers. Send `{"texts": [...]}` to check several boxes in one call.

## Compatibility

- Made for **Forge Neo** (tested on Forge Neo 2.17)
- Made and tried with SDXL models (Illustrious and NoobAI). The CFG, steps, sampler, seed and size tags work with any model; `<detail>`, `<bigres>`, `<light>`, `<tone>` and `<splotch>` were made for SDXL and are untested on Flux and others
- `<tone>` and `<splotch>` build on the starting noise another extension may already have changed, instead of replacing it

## Changelog

See [CHANGELOG.md](CHANGELOG.md). Current version: **0.4.1**. Versions below 1.0 mean the tags may still get small changes, mostly in how strong they are.

## Feedback & bugs

Found a bug or have an idea? Please open an [issue](../../issues) and include your Forge version, the prompt (or just its tags) and, if possible, the error from the console window. Grids from the X/Y/Z plot showing a tag that's too weak or too strong are very welcome.

## License

[AGPL-3.0](LICENSE), the same license as Forge itself. You can use, change and share it. If you share a changed version, it has to stay open source under the same license.

Made by **sherganon**.
