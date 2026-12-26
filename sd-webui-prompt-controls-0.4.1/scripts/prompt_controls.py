"""
Prompt Controls for Stable Diffusion WebUI Forge - Neo

Set generation settings in the prompt itself:
  <steps:28> <sampler:Euler a> <scheduler:Karras> <seed:1234> <size:832x1216>
  <cfg:5>  <cfg:7:4:0.4>  <cfg:7::4>
  <detail:+0.3>  <bigres:auto>  <light:left:0.6>  <tone:-0.4>  <splotch:0.4:big>

The reading and checking of the tags is in prompt_controls_core.py, the list of tags in tags.json.
This file applies them to Forge and answers the prompt highlighter's questions about them.
"""

from __future__ import annotations

import math

from modules import extra_networks, script_callbacks, scripts, shared

import prompt_controls_core as core

API = "/prompt-controls/api"
STATE = "_prompt_controls"
PREFIX = "[Prompt Controls]"


def enabled() -> bool:
    return bool(getattr(shared.opts, "pc_enabled", True))


# --------------------------------------------------------------------------- Forge needs to know the tags


class _Quiet(extra_networks.ExtraNetwork):
    """Tells Forge these tags exist, so it removes them from the prompt without a warning.
    The script below does the actual work."""

    def activate(self, p, params_list):
        pass

    def deactivate(self, p):
        pass


def register_tags():
    # Forge clears its list of tags after scripts load, so this runs before the UI is built and again before every generation
    for name in core.NAMES:
        net = extra_networks.extra_network_registry.get(name)
        if net is None:
            net = _Quiet(name)
            extra_networks.register_extra_network(net)
        for variant in (name.upper(), name.title()):
            if variant not in extra_networks.extra_network_registry and variant not in extra_networks.extra_network_aliases:
                extra_networks.register_extra_network_alias(net, variant)


def forge_context(positive: bool = True, steps: int | None = None) -> core.Context:
    from modules import sd_samplers, sd_schedulers

    samplers = {}
    for s in sd_samplers.all_samplers:
        samplers[s.name.lower()] = s.name
        for alias in s.aliases or []:
            samplers[alias.lower()] = s.name
    schedulers = {}
    for s in sd_schedulers.schedulers:
        for n in (s.name, s.label, *(s.aliases or [])):
            schedulers[n.lower()] = s.label
    others = {k.lower() for k in extra_networks.extra_network_registry} | {k.lower() for k in extra_networks.extra_network_aliases}
    return core.Context(
        samplers=samplers,
        schedulers=schedulers,
        steps=steps,
        positive=positive,
        comments=bool(getattr(shared.opts, "enable_prompt_comments", True)),
        other_networks=(core.OTHER_NETWORKS | others) - set(core.NAMES),
    )


# --------------------------------------------------------------------------- reporting


def report(p, tags: list):
    notes = bool(getattr(shared.opts, "pc_notes", True))
    for t in tags:
        for pr in t.problems:
            label = "ignored" if pr.severity == "error" else "note"
            line = f"{t.text} ({label}): {pr.message}" + (f" {pr.fix}" if pr.fix else "")
            print(f"{PREFIX} {line}")
            if notes:
                p.comment(f"Prompt Controls · {line}")


def note(p, text: str):
    print(f"{PREFIX} {text}")
    if bool(getattr(shared.opts, "pc_notes", True)):
        p.comment(f"Prompt Controls · {text}")


def summary(s: dict) -> str:
    parts = []
    if "steps" in s:
        parts.append(f"steps {s['steps']}")
    if "sampler" in s:
        parts.append(f"sampler {s['sampler']}")
    if "scheduler" in s:
        parts.append(f"schedule {s['scheduler']}")
    if "seed" in s:
        parts.append(f"seed {s['seed']}")
    if "size" in s:
        parts.append(f"size {s['size'][0]}x{s['size'][1]}")
    if "cfg" in s:
        c = s["cfg"]
        parts.append(
            f"cfg {core.fmt(c.a)}"
            if c.kind == "constant"
            else f"cfg {core.fmt(c.a)} -> {core.fmt(c.b)} at {core.fmt(round(c.at * 100, 2))}%"
            if c.kind == "switch"
            else f"cfg {core.fmt(c.a)} glides to {core.fmt(c.b)}"
        )
    if "detail" in s:
        parts.append(f"detail {'+' if s['detail'] > 0 else ''}{core.fmt(s['detail'])}")
    if "light" in s:
        parts.append(f"light {s['light'][0]} {core.fmt(s['light'][1])}")
    if "tone" in s:
        parts.append(f"tone {'+' if s['tone'] > 0 else ''}{core.fmt(s['tone'])}")
    if "splotch" in s:
        parts.append(f"splotch {core.fmt(s['splotch'][0])} {s['splotch'][1]}")
    return ", ".join(parts)


# --------------------------------------------------------------------------- changing CFG and detail on every step


def make_modifier(p, cfg: core.Schedule | None, detail: float | None):
    base = float(p.cfg_scale)

    def prompt_controls_modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
        denoiser = getattr(getattr(p, "sampler", None), "model_wrap_cfg", None)
        n = int(getattr(denoiser, "total_steps", 0) or 0)
        if n <= 0:
            return model, x, timestep, uncond, cond, cond_scale, model_options, seed
        k = int(getattr(denoiser, "step", 0) or 0)
        if cfg is not None:
            # Forge sets 1.0 itself for "Skip Early CFG" and "Negative Guidance minimum sigma": leave those alone
            forge_skipped = math.isclose(cond_scale, 1.0) and not math.isclose(base, 1.0)
            if not forge_skipped:
                cond_scale = cfg.at_step(k, n)
        if detail:
            f = core.detail_factor(detail, k, n)
            if f != 1.0:
                timestep = timestep * f
        return model, x, timestep, uncond, cond, cond_scale, model_options, seed

    return prompt_controls_modifier


# --------------------------------------------------------------------------- <bigres>: Kohya's "Deep Shrink"


def make_shrink_patches(factor: float, sigma_end: float):
    """While the layout is decided (noise level above sigma_end), shrink the image inside the UNet after
    an early block, so the model plans it at its normal size; the matching output block grows it back."""

    def prompt_controls_shrink(h, transformer_options):
        if transformer_options.get("block") != ("input", core.BIGRES_BLOCK):
            return h
        sigmas = transformer_options.get("sigmas")
        if sigmas is None or float(sigmas[0]) < sigma_end:
            return h
        import torch.nn.functional as F

        size = (max(1, round(h.shape[-2] / factor)), max(1, round(h.shape[-1] / factor)))
        return F.interpolate(h, size=size, mode="bicubic", align_corners=False)

    def prompt_controls_grow(h, hsp, transformer_options):
        if tuple(h.shape[-2:]) != tuple(hsp.shape[-2:]):
            import torch.nn.functional as F

            h = F.interpolate(h, size=tuple(hsp.shape[-2:]), mode="bicubic", align_corners=False)
        return h, hsp

    return prompt_controls_shrink, prompt_controls_grow


# --------------------------------------------------------------------------- <light>: steered during the middle steps

_anchors: dict = {}


def vae_anchors(p, channels: int):
    """What dark, grey and light look like to this model's VAE: the latent of flat grey images,
    minus the latent of middle grey. Measured once per VAE, before sampling starts."""
    import torch

    from modules import sd_samplers_common

    model = p.sd_model
    key = (id(getattr(model.forge_objects, "vae", None)), channels)
    if key in _anchors:
        return _anchors[key]
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    vectors = []
    with torch.random.fork_rng(devices=devices), torch.no_grad():  # the VAE may draw random numbers: keep the image's own
        for g in core.LIGHT_LEVELS:
            latent = sd_samplers_common.images_tensor_to_samples(torch.full((1, 3, 64, 64), float(g)), 0, model)
            vectors.append(latent.float().mean(dim=(0, 2, 3)).cpu().tolist())
    if len(vectors[0]) != channels:
        return None
    grey = vectors[len(vectors) // 2]
    _anchors[key] = [[v[c] - grey[c] for c in range(channels)] for v in vectors]
    return _anchors[key]


def make_light(p, preset: str, strength: float, anchors: list):
    """After CFG, push the model's guess of the finished image towards the light map. Nothing happens
    while the layout forms, so the seed keeps its composition; the push fades out before the last steps."""
    cache = {}

    def prompt_controls_light(args):
        denoised = args["denoised"]
        denoiser = getattr(getattr(p, "sampler", None), "model_wrap_cfg", None)
        n = int(getattr(denoiser, "total_steps", 0) or 0)
        f = core.light_weight(int(getattr(denoiser, "step", 0) or 0), n) if n > 0 else 0.0
        if not f or getattr(denoised, "ndim", 0) != 4:
            return denoised
        h, w = denoised.shape[-2:]
        offsets = cache.get((h, w))
        if offsets is None:
            import torch

            offsets = torch.tensor(core.light_offsets(core.light_map(preset, strength, w, h), anchors), dtype=torch.float32).unsqueeze(0)
            cache[(h, w)] = offsets
        return denoised + f * offsets.to(device=denoised.device, dtype=denoised.dtype)

    return prompt_controls_light


# --------------------------------------------------------------------------- <tone> and <splotch>: the starting noise


def start_offsets(noise, tone, splotch, seeds: list, anchors: list):
    """What to add to Forge's starting noise: one brightness map per image (the patches follow each image's
    seed), turned into latent offsets with the VAE's own dark and light. Forge multiplies the noise by the
    first sigma afterwards, so this is a strong push that the whole generation builds on."""
    import torch

    b, _, h, w = noise.shape
    out = []
    for i in range(b):
        seed = int(seeds[i] if i < len(seeds) else (seeds[-1] if seeds else 0))
        tone_map = core.start_map(tone, splotch, seed, w, h)
        out.append(torch.tensor(core.light_offsets(tone_map, anchors), dtype=torch.float32))
    return torch.stack(out).to(device=noise.device, dtype=noise.dtype)


def is_txt2img(p) -> bool:
    return not hasattr(p, "init_images")


# --------------------------------------------------------------------------- the script


class PromptControls(scripts.Script):
    def title(self):
        return "Prompt Controls"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return []

    def before_process(self, p, *args):
        """Steps, sampler, schedule type, seed and size: set once, before Forge uses them."""
        setattr(p, STATE, None)
        if not enabled():
            return
        register_tags()
        prompt = p.prompt if isinstance(p.prompt, str) else (p.prompt[0] if p.prompt else "")
        tags = core.analyze(prompt, forge_context(steps=p.steps))
        s = core.settings(tags)
        if "steps" in s:
            p.steps = s["steps"]
        if "sampler" in s:
            p.sampler_name = s["sampler"]
        if "scheduler" in s:
            p.scheduler = s["scheduler"]
        if "seed" in s:
            p.seed = s["seed"]
        if "size" in s:
            p.width, p.height = s["size"]
        bigres = None
        if "bigres" in s:
            f = core.bigres_factor(s["bigres"], p.width, p.height)
            if not is_txt2img(p):
                note(p, "<bigres> only works in txt2img, so it's skipped here.")
            elif f < core.BIGRES_MIN_EFFECT:
                note(p, f"<bigres>: at {p.width}x{p.height} the image isn't bigger than the model's normal size, so it does nothing.")
            else:
                bigres = f
        if s:
            print(f"{PREFIX} {summary(s)}" + (f", big image: layout planned at about {round(p.width / bigres)}x{round(p.height / bigres)}" if bigres else ""))
        report(p, tags)
        if ("tone" in s or "splotch" in s) and not is_txt2img(p):
            note(p, "<tone> and <splotch> only work in txt2img, so they're skipped here.")
        setattr(p, STATE, {"cfg_original": p.cfg_scale, "cfg": None, "detail": None, "light": None, "tone": None, "splotch": None, "bigres": bigres})

    def before_process_batch(self, p, *args, **kwargs):
        """CFG and detail: read for every batch, because Dynamic Prompts can change the prompt."""
        state = getattr(p, STATE, None)
        if state is None:
            return
        prompts = kwargs.get("prompts") or p.prompts or [""]
        s = core.settings(core.analyze(prompts[0], forge_context(steps=p.steps)))
        cfg, detail = s.get("cfg"), s.get("detail")
        state["cfg"], state["detail"] = cfg, detail
        state["light"] = s.get("light")
        state["tone"] = s.get("tone") or None
        state["splotch"] = s.get("splotch") if s.get("splotch") and s["splotch"][0] else None
        # Forge decides from this whether to use the negative prompt at all, and writes it into the image info
        p.cfg_scale = cfg.base_cfg() if cfg is not None else state["cfg_original"]

    def process_before_every_sampling(self, p, *args, **kwargs):
        state = getattr(p, STATE, None)
        if not state or getattr(p, "is_hr_pass", False):  # the Hires Fix pass keeps its own settings
            return
        cfg, detail = state["cfg"], state["detail"]
        if cfg is not None and cfg.kind == "constant":
            cfg = None  # already in p.cfg_scale
        bigres = state["bigres"] if is_txt2img(p) else None
        light = state["light"] if state["light"] and state["light"][1] else None
        start = is_txt2img(p) and (state.get("tone") or state.get("splotch"))
        anchors = None
        if light or start:
            x = kwargs.get("x")
            channels = x.shape[1] if getattr(x, "ndim", 0) == 4 else None
            anchors = vae_anchors(p, channels) if channels else None  # uses the VAE, so before sampling starts
            if anchors is None:
                light = start = None
        if start:
            noise = kwargs.get("noise")
            if getattr(noise, "ndim", 0) == 4:
                try:
                    base = p.modified_noise if getattr(p, "modified_noise", None) is not None else noise  # another extension may have changed it already
                    seeds = list(getattr(p, "seeds", None) or getattr(p, "all_seeds", None) or [getattr(p, "seed", 0)])
                    p.modified_noise = base + start_offsets(base, state.get("tone"), state.get("splotch"), seeds, anchors)
                except Exception as e:  # noqa: BLE001 - never stop a generation over this
                    note(p, f"<tone>/<splotch> couldn't be applied: {e}")
        if cfg is not None or detail or bigres or light:
            unet = p.sd_model.forge_objects.unet.clone()
            if cfg is not None or detail:
                unet.add_conditioning_modifier(make_modifier(p, cfg, detail))
            if bigres:
                sigma_end = unet.model.predictor.percent_to_sigma(core.TAGS["bigres"]["until"])
                shrink, grow = make_shrink_patches(bigres, sigma_end)
                unet.set_model_input_block_patch_after_skip(shrink)
                unet.set_model_output_block_patch(grow)
            if light:
                unet.set_model_sampler_post_cfg_function(make_light(p, light[0], light[1], anchors))
            p.sd_model.forge_objects.unet = unet


# --------------------------------------------------------------------------- API for the prompt highlighter


def create_router():
    from fastapi import APIRouter, Body

    r = APIRouter(prefix=API)

    @r.get("/tags")
    def tags():
        from modules import sd_samplers, sd_schedulers

        return {
            "version": core.REGISTRY.get("version", 1),
            "tags": core.TAGS,
            "samplers": [s.name for s in sd_samplers.all_samplers],
            "schedulers": [s.label for s in sd_schedulers.schedulers],
        }

    @r.post("/check")
    def check(body: dict = Body(...)):  # noqa: B008
        def num(v):
            return int(v) if isinstance(v, (int, float)) and v > 0 else None

        def one(item):
            ctx = forge_context(positive=bool(item.get("positive", True)), steps=num(item.get("steps")))
            ctx.width, ctx.height = num(item.get("width")), num(item.get("height"))
            return {"tags": core.to_dicts(core.analyze(str(item.get("text", "")), ctx), ctx)}

        texts = body.get("texts")
        if isinstance(texts, list):  # several boxes in one call
            return {"results": [one(t) for t in texts[:12] if isinstance(t, dict)]}
        return one(body)

    return r


def on_app_started(_demo, app):
    if getattr(app, "_prompt_controls_routes", False):
        return
    app.include_router(create_router())
    app._prompt_controls_routes = True


def on_ui_settings():
    section = ("prompt_controls", "Prompt Controls")
    shared.opts.add_option("pc_enabled", shared.OptionInfo(True, "Use tags like <steps:28>, <cfg:7::4> and <detail:+0.3> from the prompt", section=section))
    shared.opts.add_option("pc_notes", shared.OptionInfo(True, "Show problems with these tags under the generated image", section=section))


script_callbacks.on_before_ui(register_tags)
script_callbacks.on_app_started(on_app_started)
script_callbacks.on_ui_settings(on_ui_settings)
