"""
Prompt Controls: reading and checking the tags.

Everything here works without Forge, so it can be tested on its own. The Forge part
(scripts/prompt_controls.py) uses it to apply the tags, and the API uses it to tell the
prompt highlighter what is wrong with a tag and what it does.

The tags and their limits live in tags.json, so there is one list for everything.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import random
import re
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "tags.json"), encoding="utf-8") as _f:
    REGISTRY: dict = json.load(_f)

TAGS: dict = REGISTRY["tags"]
NAMES: tuple = tuple(TAGS)

# Forge's own pattern for <name:...> tags (modules/extra_networks.py)
RE_TAG = re.compile(r"<(\w+):([^>]+)>")
RE_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
RE_SIZE = re.compile(r"^(\d+)\s*[xX×*]\s*(\d+)$")

# tags of other extensions that are not typos of ours
OTHER_NETWORKS = {"lora", "lyco", "hypernet", "lumex", "hrcfg", "regional", "hiresfix"}

# <detail:1> changes the noise level the model is told by this much at the peak (0.15 = 15 %).
# A first guess: tune it after trying a few values on a fixed seed.
DETAIL_STRENGTH = 0.15
# <detail> works between these points of the generation (0 = first step, 1 = last)
DETAIL_START = 0.1
DETAIL_END = 0.9

# <bigres>: the UNet block whose output is shrunk while the layout is decided (Kohya's "Deep Shrink"),
# and below this factor the image counts as normal size
BIGRES_BLOCK = 3
BIGRES_MIN_EFFECT = 1.15

# <light>: the starting noise is left alone, so the seed decides the layout as usual. Between these points
# (share of the steps) the model's guess of the finished image is pushed towards the light map:
# nothing before LIGHT_RAMP[0], full push from [1] to [2], nothing after [3].
# Ends at 75% so the last quarter of the steps can redraw lines and colour on top of the new light.
LIGHT_RAMP = (0.2, 0.35, 0.6, 0.75)
# How hard it pushes at strength 1. Tested on a NoobAI model (Dec 2026): with 1.0, strength 0.3 looked
# right, 0.6 washed out and 0.9 burnt to white/black. 0.6 makes 0.5 about that 0.3 and 1 about that 0.6.
LIGHT_GAIN = 0.6
LIGHT_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)  # grey levels measured through the VAE


def fmt(v: float) -> str:
    """7.0 -> '7', 4.50 -> '4.5'"""
    return f"{v:g}"


def tag_text(name: str, args: str) -> str:
    return f"<{name}:{args}>"


# --------------------------------------------------------------------------- results


@dataclass
class Problem:
    severity: str  # "error": the tag is ignored. "warning": the tag works, but maybe not as you meant
    message: str
    fix: str = ""  # how to fix it, in words
    replacement: str = ""  # the whole tag as it should be, for a one-click fix
    code: str = ""  # which check, for checks between tags

    def to_dict(self) -> dict:
        return {"severity": self.severity, "message": self.message, "fix": self.fix, "replacement": self.replacement}


@dataclass
class Tag:
    name: str  # our tag name in lower case, "" for an unknown tag that looks like a typo of ours
    written: str  # the name as written
    text: str  # the whole tag as written
    start: int
    end: int
    args: str
    value: object = None
    problems: list = field(default_factory=list)
    replaced: bool = False  # a later tag of the same kind is used instead

    @property
    def known(self) -> bool:
        return self.name in TAGS

    @property
    def has_error(self) -> bool:
        return any(p.severity == "error" for p in self.problems)

    @property
    def used(self) -> bool:
        return self.known and self.value is not None and not self.has_error and not self.replaced

    @property
    def severity(self) -> str:
        if self.has_error:
            return "error"
        if self.problems:
            return "warning"
        return ""

    def error(self, message, fix="", replacement=""):
        self.problems.append(Problem("error", message, fix, replacement))

    def warn(self, message, fix="", replacement="", code=""):
        self.problems.append(Problem("warning", message, fix, replacement, code))


@dataclass
class Context:
    """What the checks may know about Forge. None means: can't check, accept it."""

    samplers: dict | None = None  # lower-case name or alias -> name as Forge shows it
    schedulers: dict | None = None  # lower-case name, label or alias -> label as Forge shows it
    steps: int | None = None  # the Steps slider, for the explanations
    width: int | None = None  # the Width and Height sliders, for the explanations
    height: int | None = None
    positive: bool = True
    comments: bool = True  # Forge's "Remove Comments from Prompts"
    other_networks: set = field(default_factory=lambda: set(OTHER_NETWORKS))


# --------------------------------------------------------------------------- schedules (cfg)


@dataclass(frozen=True)
class Schedule:
    kind: str  # "constant", "switch" or "glide"
    a: float
    b: float | None = None
    at: float | None = None  # switch point, 0..1

    def values(self) -> tuple:
        return (self.a,) if self.kind == "constant" else (self.a, self.b)

    def switch_index(self, n: int) -> int:
        """Index (from 0) of the first step that uses b. Same rounding as Forge's [from:to:when]."""
        return int(self.at * n + 1e-9)

    def at_step(self, k: int, n: int) -> float:
        """Value for step k (from 0) of n."""
        if self.kind == "constant":
            return self.a
        if self.kind == "switch":
            return self.a if k < self.switch_index(n) else self.b
        t = k / (n - 1) if n > 1 else 0.0
        t = min(max(t, 0.0), 1.0)
        return self.a + (self.b - self.a) * t

    def at_fraction(self, t: float) -> float:
        """Value at a point of the generation (0..1), for drawing the curve."""
        if self.kind == "constant":
            return self.a
        if self.kind == "switch":
            return self.a if t < self.at else self.b
        return self.a + (self.b - self.a) * t

    def base_cfg(self) -> float:
        """What to put into Forge's CFG scale. Forge skips the negative prompt when CFG is exactly 1,
        so a schedule that starts at 1 and goes higher reports its highest value instead."""
        if self.a == 1 and any(v != 1 for v in self.values()):
            return max(self.values())
        return self.a

    def describe(self, n: int | None = None) -> str:
        a, b = fmt(self.a), fmt(self.b) if self.b is not None else ""
        if self.kind == "constant":
            return f"CFG {a} the whole time."
        if self.kind == "switch":
            pct = fmt(round(self.at * 100, 2))
            if n:
                k = self.switch_index(n)
                if k <= 0:
                    return f"CFG {b} the whole time (the switch is at the very start)."
                if k >= n:
                    return f"CFG {a} the whole time (the switch is after the last step)."
                return f"CFG {a} for the first {k} steps, then {b} from step {k + 1} of {n} ({pct}%)."
            return f"CFG {a} until {pct}% of the steps, then {b}."
        mid = fmt(round((self.a + self.b) / 2, 2))
        return f"CFG glides smoothly from {a} at the start to {b} at the end ({mid} halfway)."

    def curve(self, points: int = 41) -> list:
        return [[round(i / (points - 1), 4), round(self.at_fraction(i / (points - 1)), 4)] for i in range(points)]


def detail_factor(amount: float, k: int, n: int) -> float:
    """How much to scale the noise level the model is told at step k of n.
    Below 1 the model removes less noise than it should, and the rest turns into fine detail.
    Above 1 it removes more, and the image gets smoother."""
    if not amount or n <= 1:
        return 1.0
    t = k / (n - 1)
    if t <= DETAIL_START or t >= DETAIL_END:
        return 1.0
    x = (t - DETAIL_START) / (DETAIL_END - DETAIL_START)
    bump = math.sin(math.pi * x) ** 2
    return 1.0 - amount * DETAIL_STRENGTH * bump


def detail_curve(points: int = 41) -> list:
    """The shape of <detail> over the generation, 0..1, for drawing."""
    out = []
    for i in range(points):
        t = i / (points - 1)
        if t <= DETAIL_START or t >= DETAIL_END:
            v = 0.0
        else:
            v = math.sin(math.pi * (t - DETAIL_START) / (DETAIL_END - DETAIL_START)) ** 2
        out.append([round(t, 4), round(v, 4)])
    return out


# --------------------------------------------------------------------------- reading one tag


def _number(s: str):
    s = s.strip()
    return float(s) if RE_NUMBER.match(s) else None


def _check_range(tag: Tag, v: float, spec: dict, what: str) -> bool:
    lo, hi = spec.get("min"), spec.get("max")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        tag.error(f"{what} must be between {fmt(lo)} and {fmt(hi)}, not {fmt(v)}.")
        return False
    return True


def _parse_int(tag: Tag, spec: dict):
    raw = tag.args.strip()
    v = _number(raw)
    title = spec["title"]
    if v is None:
        tag.error(f"“{raw}” isn't a number.", f"Write a whole number, like {spec['syntax'][0]}.")
        return None
    if v != int(v):
        n = int(round(v))
        tag.error(f"{title} must be a whole number.", f"Use {n}.", tag_text(tag.written, str(n)))
        return None
    v = int(v)
    if not _check_range(tag, v, spec, title):
        return None
    if spec.get("soft_min") is not None and v < spec["soft_min"]:
        tag.warn(f"Only {v} steps. That's fine for fast models (Lightning, Turbo, DMD), but normal Illustrious and NoobAI models look unfinished below about {spec['soft_min']}.")
    if spec.get("soft_max") is not None and v > spec["soft_max"]:
        tag.warn(f"{v} steps is slow and rarely looks better than 30 to 40.")
    return v


def _parse_seed(tag: Tag, spec: dict):
    raw = tag.args.strip()
    v = _number(raw)
    if v is None or v != int(v):
        tag.error(f"“{raw}” isn't a seed.", "Write a whole number like <seed:1234>, or <seed:-1> for random.")
        return None
    v = int(v)
    if v < -1:
        tag.error("A seed can't be negative.", "Use -1 for a random seed.", tag_text(tag.written, "-1"))
        return None
    if v > spec["max"]:
        tag.error(f"Seeds go up to {spec['max']}.")
        return None
    return v


def _lookup(tag: Tag, table: dict | None, what: str, list_name: str):
    raw = tag.args.strip()
    if not raw:
        tag.error(f"No {what} given.")
        return None
    if table is None:  # outside Forge: can't check
        return raw
    hit = table.get(raw.lower())
    if hit is not None:
        return hit
    names = sorted(set(table.values()))
    close = difflib.get_close_matches(raw.lower(), [n.lower() for n in names], n=1, cutoff=0.5)
    if close:
        real = next(n for n in names if n.lower() == close[0])
        tag.error(f"There's no {what} called “{raw}”.", f"Did you mean {real}?", tag_text(tag.written, real))
    else:
        tag.error(f"There's no {what} called “{raw}”.", f"Use a name from Forge's {list_name} list.")
    return None


def _parse_size(tag: Tag, spec: dict):
    raw = tag.args.strip()
    m = RE_SIZE.match(raw)
    if not m:
        tag.error(f"“{raw}” isn't a size.", "Write width x height, like <size:832x1216>.")
        return None
    w, h = int(m.group(1)), int(m.group(2))
    for v, side in ((w, "Width"), (h, "Height")):
        if not _check_range(tag, v, spec, side):
            return None
    step = spec.get("multiple", 8)
    rw, rh = max(step, round(w / step) * step), max(step, round(h / step) * step)
    if (rw, rh) != (w, h):
        tag.warn(
            f"Forge needs sizes that divide by {step}, so this makes {rw}x{rh}.",
            f"Write {rw}x{rh}.",
            tag_text(tag.written, f"{rw}x{rh}"),
        )
        w, h = rw, rh
    mp = w * h / 1_000_000
    if mp > spec["soft_max_mp"]:
        tag.warn(
            f"{mp:.1f} megapixels is big for Illustrious and NoobAI. They often draw duplicate characters or stretched bodies above about 1.5.",
            "Add <bigres:auto> to keep the layout right at this size.",
            tag_text(tag.written, f"{w}x{h}") + " <bigres:auto>",
            code="size_big",
        )
    elif mp < spec["soft_min_mp"]:
        tag.warn(f"Only {mp:.2f} megapixels. Small images lose detail; about 1 megapixel (like 832x1216) works best.")
    return (w, h)


def _parse_when(tag: Tag, raw: str, a: str, b: str):
    s = raw.strip()
    if not s:
        tag.error("Missing when to switch.", f"Add it at the end, like <{tag.written}:{a}:{b}:0.5>.")
        return None
    pct = s.endswith("%")
    v = _number(s[:-1] if pct else s)
    if v is None:
        tag.error(f"“{s}” isn't a point in time.", "Write a fraction like 0.4 or a percentage like 40%.")
        return None
    if pct:
        v /= 100
    elif v > 1:
        if v <= 100:
            tag.error(
                f"Use 0.4 or 40%, not {fmt(v)}.",
                "Points are always a share of the steps, so the switch stays in place when you change Steps.",
                tag_text(tag.written, f"{a}:{b}:{fmt(v)}%"),
            )
        else:
            tag.error(f"{fmt(v)} is past the end.", "Write a fraction like 0.4 or a percentage like 40%.")
        return None
    if v < 0 or v > 1:
        tag.error("The switch point must be between 0% and 100%.")
        return None
    return v


def _parse_schedule(tag: Tag, spec: dict):
    title = spec["title"]
    parts = [p.strip() for p in tag.args.split(":")]
    forms = "Use <cfg:5>, <cfg:7:4:0.4> (switch at 40%) or <cfg:7::4> (glide)."
    forms = forms.replace("cfg", tag.written)

    def num(s):
        v = _number(s)
        if v is None:
            tag.error(f"“{s}” isn't a number." if s else "A value is missing.", forms)
        return v

    if len(parts) == 1:
        a = num(parts[0])
        if a is None:
            return None
        sch = Schedule("constant", a)
    elif len(parts) == 3 and parts[1] == "":
        a, b = num(parts[0]), num(parts[2])
        if a is None or b is None:
            return None
        sch = Schedule("glide", a, b)
        if a == b:
            tag.warn(f"Both ends are {fmt(a)}, so nothing changes.", f"Write <{tag.written}:{fmt(a)}>.", tag_text(tag.written, fmt(a)))
    elif len(parts) == 3:
        a, b = num(parts[0]), num(parts[1])
        if a is None or b is None:
            return None
        at = _parse_when(tag, parts[2], parts[0], parts[1])
        if at is None:
            return None
        sch = Schedule("switch", a, b, at)
        if at == 0:
            tag.warn(f"Switching at 0% means {fmt(a)} is never used.")
        elif at == 1:
            tag.warn(f"Switching at 100% means {fmt(b)} is never used.")
    elif len(parts) == 2:
        a, b = _number(parts[0]), _number(parts[1])
        if a is not None and b is not None:
            tag.error(
                "Missing when to switch.",
                f"Add it, like <{tag.written}:{parts[0]}:{parts[1]}:0.5>, or glide with two colons: <{tag.written}:{parts[0]}::{parts[1]}>.",
                tag_text(tag.written, f"{parts[0]}::{parts[1]}"),
            )
        else:
            tag.error("This isn't a schedule I know.", forms)
        return None
    else:
        tag.error("This isn't a schedule I know.", forms)
        return None

    for v in sch.values():
        if not _check_range(tag, v, spec, title):
            return None
    high = [v for v in sch.values() if v > spec["soft_max"]]
    if high:
        tag.warn(f"{title} {fmt(max(high))} is high for Illustrious and NoobAI (they work best around 4 to 7) and may look burnt.")
    # low for a part of the run is a choice (low early = more varied layouts), low the whole time usually isn't
    if all(v < spec["soft_min"] for v in sch.values()):
        tag.warn(f"{title} {fmt(max(sch.values()))} is very low. The image may ignore parts of your prompt.")
    return sch


def _parse_amount(tag: Tag, spec: dict):
    raw = tag.args.strip()
    v = _number(raw)
    if v is None:
        tag.error(f"“{raw}” isn't a number.", f"Write an amount from -1 to +1, like {spec['syntax'][0]}.")
        return None
    if not _check_range(tag, v, spec, spec["title"]):
        return None
    if v == 0:
        tag.warn("0 does nothing.")
    elif v > spec["soft_max_abs"]:
        tag.warn("That's strong. It may add grain or noisy texture; +0.2 to +0.5 is usually enough.")
    elif v < -spec["soft_max_abs"]:
        tag.warn("That's strong. It may look blurry or plastic; -0.2 to -0.4 is usually enough.")
    return v


def _parse_bigres(tag: Tag, spec: dict):
    raw = tag.args.strip()
    if raw.lower() in ("auto", "on"):
        return "auto"
    v = _number(raw)
    if v is None:
        tag.error(f"“{raw}” isn't auto or a number.", "Write <bigres:auto>, or how many times the normal width and height the image is, like <bigres:1.5>.")
        return None
    if not _check_range(tag, v, spec, "The factor"):
        return None
    if v > spec["soft_max"]:
        tag.warn(f"{fmt(v)} times the normal width and height is {fmt(round(v * v, 1))} times the pixels: slow, needs a lot of VRAM, and the layout can still break.")
    return v


def bigres_factor(value, width: int, height: int) -> float:
    """How many times the normal width and height the image is."""
    if value == "auto":
        return math.sqrt(width * height / TAGS["bigres"]["base_pixels"])
    return float(value)


def _parse_light(tag: Tag, spec: dict):
    parts = [p.strip() for p in tag.args.split(":")]
    presets = spec["presets"]
    names = ", ".join(presets)
    name = parts[0].lower()
    if name not in presets:
        close = difflib.get_close_matches(name, list(presets), n=1, cutoff=0.5)
        if close:
            tag.error(f"There's no light called “{parts[0]}”.", f"Did you mean {close[0]}? The choices are {names}.", tag_text(tag.written, ":".join([close[0], *parts[1:]])))
        else:
            tag.error(f"There's no light called “{parts[0]}”.", f"The choices are {names}.")
        return None
    if len(parts) > 2:
        tag.error("Too many parts.", "Write the light and, if you like, a strength: <light:left:0.7>.")
        return None
    strength = spec["default"]
    if len(parts) == 2:
        v = _number(parts[1])
        if v is None:
            tag.error(f"“{parts[1]}” isn't a strength.", "Write a number from 0 to 1, like <light:left:0.7>.")
            return None
        if not _check_range(tag, v, spec, "The strength"):
            return None
        strength = v
        if v == 0:
            tag.warn("Strength 0 does nothing.")
        elif v > spec["soft_max"]:
            tag.warn("That's a strong push. It can look burnt or blotchy; 0.3 to 0.7 is usually enough.")
    return (name, strength)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def light_shape(preset: str, u: float, v: float) -> float:
    """-1 (dark) to +1 (bright) at a point of the image; u goes left to right, v top to bottom, both 0..1."""
    if preset == "top":
        return 1 - 2 * v
    if preset == "bottom":
        return 2 * v - 1
    if preset == "left":
        return 1 - 2 * u
    if preset == "right":
        return 2 * u - 1
    if preset in ("spotlight", "silhouette"):
        r = math.hypot(u - 0.5, v - 0.5) / math.hypot(0.5, 0.5)  # 0 in the middle, 1 in the corners
        s = 1 - 2 * _smooth(r / 0.85)
        return s if preset == "spotlight" else -s
    if preset == "dark":
        return -1.0
    if preset == "bright":
        return 1.0
    raise ValueError(preset)


def light_weight(k: int, n: int) -> float:
    """How hard <light> pushes at step k (from 0) of n: 0 while the layout forms and at the very end."""
    if n <= 1:
        return 0.0
    t = k / (n - 1)
    a, b, c, d = LIGHT_RAMP
    if t <= a or t >= d:
        return 0.0
    if t < b:
        return LIGHT_GAIN * _smooth((t - a) / (b - a))
    if t > c:
        return LIGHT_GAIN * _smooth((d - t) / (d - c))
    return LIGHT_GAIN


def light_curve(points: int = 41) -> list:
    """The shape of <light>'s push over the generation, 0..1, for drawing."""
    return [[round(i / (points - 1), 4), round(light_weight(i, points) / LIGHT_GAIN, 4)] for i in range(points)]


def light_map(preset: str, strength: float, width: int, height: int) -> list:
    """Brightness to aim for, 0 (black) .. 0.5 (no change) .. 1 (white), as rows of width values."""
    return [
        [0.5 + 0.5 * strength * light_shape(preset, (x + 0.5) / width, (y + 0.5) / height) for x in range(width)]
        for y in range(height)
    ]


def light_offsets(tone: list, anchors: list) -> list:
    """Latent offsets [channel][row][column] for a brightness map. anchors: the VAE's latent for each of
    LIGHT_LEVELS minus its latent for middle grey, so 0.5 gives no change."""
    channels = len(anchors[0])
    last = len(anchors) - 1
    out = [[[0.0] * len(tone[0]) for _ in tone] for _ in range(channels)]
    for y, row in enumerate(tone):
        for x, t in enumerate(row):
            pos = min(max(t, 0.0), 1.0) * last
            lo = min(int(pos), last - 1)
            f = pos - lo
            a, b = anchors[lo], anchors[lo + 1]
            for c in range(channels):
                out[c][y][x] = a[c] * (1 - f) + b[c] * f
    return out


# --------------------------------------------------------------------------- <tone> and <splotch>: the starting noise

SPLOTCH_SEED_XOR = 0x5EED_0F_5B07C4  # so the pattern isn't the image's own noise
SPLOTCH_CONTRAST = 2.0


def _parse_tone(tag: Tag, spec: dict):
    raw = tag.args.strip()
    v = _number(raw)
    if v is None:
        word = {"dark": "-0.4", "darker": "-0.4", "light": "+0.2", "lighter": "+0.2", "bright": "+0.2", "brighter": "+0.2"}.get(raw.lower())
        if word:
            tag.error(f"<{tag.written}:{raw}> needs a number.", f"{'Darker' if word.startswith('-') else 'Lighter'} is written as a number: {tag_text(tag.written, word)}.", tag_text(tag.written, word))
        else:
            tag.error(f"“{raw}” isn't a number.", f"Write an amount from -1 (darker) to +1 (lighter), like {spec['syntax'][0]}.")
        return None
    if not _check_range(tag, v, spec, "The tone"):
        return None
    if v == 0:
        tag.warn("0 does nothing.")
    elif v < -spec["soft_max_abs"]:
        tag.warn("That's very dark. The image may turn almost black or lose its shapes; -0.2 to -0.5 is usually enough.")
    elif v > spec["soft_max_abs"]:
        tag.warn("That's very light. It tends to wash out or turn chaotic; +0.1 to +0.3 is usually enough.")
    return v


def _parse_splotch(tag: Tag, spec: dict):
    parts = [p.strip() for p in tag.args.split(":")]
    sizes = spec["sizes"]
    names = ", ".join(sizes)
    strength, size = spec["default"], "big"
    if len(parts) > 2:
        tag.error("Too many parts.", "Write a strength and, if you like, a size: <splotch:0.4:small>.")
        return None
    for i, part in enumerate(parts):
        low = part.lower()
        if low in sizes:
            size = low
            continue
        v = _number(part)
        if v is not None and i == 0:
            if not _check_range(tag, v, spec, "The strength"):
                return None
            strength = v
            continue
        if i == 0:
            close = difflib.get_close_matches(low, list(sizes), n=1, cutoff=0.5)
            if close:
                tag.error(f"“{part}” isn't a strength or a size.", f"Did you mean {close[0]}?", tag_text(tag.written, ":".join([close[0], *parts[1:]])))
            else:
                tag.error(f"“{part}” isn't a strength.", "Write a number from 0 to 1, like <splotch:0.4>.")
            return None
        close = difflib.get_close_matches(low, list(sizes), n=1, cutoff=0.5)
        if close:
            tag.error(f"There's no size called “{part}”.", f"Did you mean {close[0]}? The sizes are {names}.", tag_text(tag.written, ":".join([parts[0], close[0]])))
        else:
            tag.error(f"There's no size called “{part}”.", f"The sizes are {names}.")
        return None
    if strength == 0:
        tag.warn("Strength 0 does nothing.")
    elif strength > spec["soft_max"]:
        tag.warn("That's strong: the patches take over and the image can break up into black and white shapes. 0.2 to 0.5 keeps it recognisable.")
    return (strength, size)


def _bilinear(grid: list, gw: int, gh: int, w: int, h: int) -> list:
    """Stretch a small grid to w x h like torch's bilinear interpolate (align_corners=False)."""
    out = []
    for y in range(h):
        sy = min(max((y + 0.5) * gh / h - 0.5, 0.0), gh - 1)
        y0 = int(sy)
        y1 = min(y0 + 1, gh - 1)
        fy = sy - y0
        row = []
        for x in range(w):
            sx = min(max((x + 0.5) * gw / w - 0.5, 0.0), gw - 1)
            x0 = int(sx)
            x1 = min(x0 + 1, gw - 1)
            fx = sx - x0
            top = grid[y0][x0] * (1 - fx) + grid[y0][x1] * fx
            bottom = grid[y1][x0] * (1 - fx) + grid[y1][x1] * fx
            row.append(top * (1 - fy) + bottom * fy)
        out.append(row)
    return out


def splotch_field(seed: int, size: str, width: int, height: int) -> list:
    """Soft random patches, -1 (dark) .. +1 (light), averaging 0, as rows of width values. The same seed
    and shape always give the same pattern."""
    count = TAGS["splotch"]["sizes"][size]
    if height <= width:
        gh, gw = count, max(2, round(count * width / height))
    else:
        gw, gh = count, max(2, round(count * height / width))
    rng = random.Random((int(seed) ^ SPLOTCH_SEED_XOR) & 0xFFFFFFFFFFFF)
    grid = [[rng.gauss(0.0, 1.0) for _ in range(gw)] for _ in range(gh)]
    field = [[math.tanh(v * SPLOTCH_CONTRAST) for v in row] for row in _bilinear(grid, gw, gh, width, height)]
    mean = sum(map(sum, field)) / (width * height)
    peak = max(max(abs(v - mean) for v in row) for row in field) or 1.0
    return [[(v - mean) / peak for v in row] for row in field]


def start_map(tone: float | None, splotch: tuple | None, seed: int, width: int, height: int) -> list:
    """Brightness the starting noise is tilted towards, 0 (black) .. 0.5 (no change) .. 1 (white)."""
    base = 0.5 + 0.5 * (tone or 0.0)
    if not splotch or not splotch[0]:
        return [[min(max(base, 0.0), 1.0)] * width for _ in range(height)]
    amount = TAGS["splotch"]["range"] * splotch[0]
    field = splotch_field(seed, splotch[1], width, height)
    return [[min(max(base + amount * v, 0.0), 1.0) for v in row] for row in field]


def _parse(tag: Tag, ctx: Context):
    spec = TAGS[tag.name]
    kind = spec["type"]
    if kind == "int":
        return _parse_int(tag, spec)
    if kind == "seed":
        return _parse_seed(tag, spec)
    if kind == "sampler":
        return _lookup(tag, ctx.samplers, "sampler", "Sampler")
    if kind == "scheduler":
        return _lookup(tag, ctx.schedulers, "schedule type", "Schedule type")
    if kind == "size":
        return _parse_size(tag, spec)
    if kind == "schedule":
        return _parse_schedule(tag, spec)
    if kind == "amount":
        return _parse_amount(tag, spec)
    if kind == "bigres":
        return _parse_bigres(tag, spec)
    if kind == "light":
        return _parse_light(tag, spec)
    if kind == "tone":
        return _parse_tone(tag, spec)
    if kind == "splotch":
        return _parse_splotch(tag, spec)
    raise ValueError(f"unknown tag type {kind}")


# --------------------------------------------------------------------------- reading a prompt


def comment_spans(text: str) -> list:
    """Where Forge's prompt comments are: /* ... */, then # or // to the end of the line."""
    spans = [m.span() for m in re.finditer(r"/\*.*?\*/", text, re.DOTALL)]
    for m in re.finditer(r"(#|//)[^\n]*", text):
        if not any(a <= m.start() < b for a, b in spans):
            spans.append(m.span())
    return sorted(spans)


def analyze(text: str, ctx: Context | None = None) -> list:
    """All our tags in a prompt, read and checked, in order."""
    ctx = ctx or Context()
    comments = comment_spans(text) if ctx.comments else []
    tags = []
    for m in RE_TAG.finditer(text):
        if any(a <= m.start() < b for a, b in comments):
            continue
        written, args = m.group(1), m.group(2)
        low = written.lower()
        tag = Tag(name=low if low in TAGS else "", written=written, text=m.group(0), start=m.start(), end=m.end(), args=args)
        if low in TAGS:
            if not ctx.positive:
                tag.error(
                    "Tags only work in the positive prompt. Here Forge sends this to the model as plain words.",
                    "Move it to the positive prompt.",
                )
            else:
                tag.value = _parse(tag, ctx)
        else:
            if low in ctx.other_networks:
                continue
            close = difflib.get_close_matches(low, NAMES, n=1, cutoff=0.6)
            if not close:
                continue  # another extension's tag
            tag.error(f"There's no tag called <{written}>, so Forge ignores it.", f"Did you mean <{close[0]}>?", tag_text(close[0], args))
        tags.append(tag)

    # the last tag of each kind wins
    last = {}
    for t in tags:
        if t.known:
            last[t.name] = t
    for t in tags:
        if t.known and last[t.name] is not t:
            t.replaced = True
            t.warn(f"Replaced by the <{t.name}> later in this prompt.", "Remove one of them.")

    # checks between tags
    used = {t.name: t for t in tags if t.used}
    big, size = used.get("bigres"), used.get("size")
    if big and size:
        size.problems = [p for p in size.problems if p.code != "size_big"]  # that's what <bigres> is for
        w, h = size.value
        if bigres_factor(big.value, w, h) < BIGRES_MIN_EFFECT:
            big.warn(f"At {w}x{h} the image isn't bigger than the model's normal size, so this does nothing.", "Use it with a bigger size, like <size:1248x1824>.")
    return tags


def settings(tags: list) -> dict:
    """{tag name: value} of the tags that are used."""
    return {t.name: t.value for t in tags if t.used}


# --------------------------------------------------------------------------- explanations, for the hover popup


def explain(tag: Tag, ctx: Context, steps: int | None = None, size: tuple | None = None) -> str:
    """One sentence about what this tag does here, with the real numbers."""
    if not tag.known or tag.value is None:
        return ""
    v = tag.value
    kind = TAGS[tag.name]["type"]
    if tag.name == "steps":
        s = f"{v} steps."
        if ctx.steps and ctx.steps != v:
            s += f" The Steps slider ({ctx.steps}) is ignored."
        return s
    if kind == "sampler":
        return f"Draws the image with {v}."
    if kind == "scheduler":
        return f"Uses the {v} schedule."
    if kind == "seed":
        return "A new random seed for every image." if v == -1 else f"Seed {v}: the same settings give the same image."
    if kind == "size":
        w, h = v
        shape = "square" if w == h else ("portrait" if h > w else "landscape")
        return f"{w}x{h}, {shape}, {w * h / 1_000_000:.2f} megapixels."
    if kind == "schedule":
        return v.describe(steps or ctx.steps)
    if kind == "bigres":
        w, h = size or (ctx.width, ctx.height)
        if not w or not h:
            return "The image is planned at normal size first, then drawn at full size."
        f = bigres_factor(v, w, h)
        if f < BIGRES_MIN_EFFECT:
            return f"At {w}x{h} this does nothing: the image isn't bigger than normal."
        bw, bh = round(w / f / 8) * 8, round(h / f / 8) * 8
        until = round(TAGS["bigres"]["until"] * 100)
        return f"For the first {until}% of the steps the layout is planned as if the image were about {bw}x{bh}, then it's drawn at {w}x{h}."
    if kind == "light":
        preset, strength = v
        a, d = round(LIGHT_RAMP[0] * 100), round(LIGHT_RAMP[3] * 100)
        return f"{TAGS['light']['presets'][preset].capitalize()}, strength {fmt(strength)}. The seed still decides the layout; the light is steered from {a}% to {d}% of the steps."
    if kind == "tone":
        if not v:
            return "No change."
        return f"{'+' if v > 0 else ''}{fmt(v)}: the starting noise is tilted {'lighter' if v > 0 else 'darker'}, so the whole scene is built {'lighter' if v > 0 else 'darker'}. The layout changes too. txt2img only."
    if kind == "splotch":
        strength, size = v
        if not strength:
            return "No change."
        return f"Strength {fmt(strength)}, {TAGS['splotch']['size_meaning'][size]}. Mixed into the starting noise; the seed decides where they go. txt2img only."
    if kind == "amount":
        more = "more" if v > 0 else "less"
        return f"{'+' if v > 0 else ''}{fmt(v)}: {more} fine detail, strongest in the middle steps." if v else "No change."
    return ""


def to_dicts(tags: list, ctx: Context) -> list:
    """The tags as plain data for the API."""
    steps = size = None
    for t in tags:
        if t.name == "steps" and t.used:
            steps = t.value
        if t.name == "size" and t.used:
            size = t.value
    out = []
    for t in tags:
        spec = TAGS.get(t.name, {})
        d = {
            "name": t.name,
            "written": t.written,
            "start": t.start,
            "end": t.end,
            "text": t.text,
            "used": t.used,
            "severity": t.severity,
            "problems": [p.to_dict() for p in t.problems],
        }
        if t.known:
            d["info"] = {
                "title": spec["title"],
                "summary": spec["summary"],
                "details": spec.get("details", ""),
                "syntax": spec.get("syntax", []),
                "forms": spec.get("forms", []),
                "explain": explain(t, ctx, steps, size),
            }
            if isinstance(t.value, Schedule) and t.value.kind != "constant":
                d["info"]["curve"] = t.value.curve()
            if spec["type"] == "amount" and t.value:
                d["info"]["curve"] = [[x, round(y * t.value, 4)] for x, y in detail_curve()]
            if spec["type"] == "light" and t.value and t.value[1]:
                d["info"]["map"] = [[round(v, 3) for v in row] for row in light_map(t.value[0], t.value[1], 12, 8)]
            if spec["type"] == "splotch" and t.value and t.value[0]:
                d["info"]["map"] = [[round(v, 3) for v in row] for row in start_map(None, t.value, 1234, 24, 16)]
                d["info"]["map_caption"] = "An example: every seed gives its own patches"
        out.append(d)
    return out
