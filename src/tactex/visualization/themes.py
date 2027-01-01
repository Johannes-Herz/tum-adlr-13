"""Colors and styles shared by all plots and animations.

Plots ask the active theme for colors by meaning (`theme.ray`, `theme.state_cmap`)
instead of hardcoding them. Everything without a special meaning (text, background,
fonts, line colors, ...) is applied to matplotlib automatically.

Select a theme with `TACTEX_THEME=<name>` or, e.g. in a notebook, `use_theme("<name>")`.
Look it up inside plot functions, not in default arguments, which are only evaluated once:

    theme = get_theme()
    ax.imshow(state.T, cmap=theme.state_cmap, vmin=0, vmax=2)

To add a theme, add an entry to `THEMES`.
"""

from dataclasses import dataclass, field
from typing import Any

import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap, to_rgb

from tactex.settings import get_settings

_DEFAULT_CMAP = "tactex"
"""Registered name of the active theme's probability colormap."""


def ramp(*colors: str | tuple[float, str]) -> LinearSegmentedColormap:
    """Colormap from evenly spaced colors, or from (position, color) pairs."""
    return LinearSegmentedColormap.from_list("ramp", colors)


def _mix(color: str, other: str, amount: float) -> tuple[float, ...]:
    """Blend `amount` (0 to 1) of `other` into `color`."""
    return tuple(
        (1 - amount) * a + amount * b
        for a, b in zip(to_rgb(color), to_rgb(other), strict=True)
    )


def _is_dark(color: str) -> bool:
    r, g, b = to_rgb(color)
    return 0.299 * r + 0.587 * g + 0.114 * b < 0.5


@dataclass(frozen=True, kw_only=True)
class Theme:
    """Colors by meaning. Fields that default to None are derived from other fields."""

    # --- cells ---
    unknown: str
    free: str
    occupied: str
    """Cell where a ray made contact."""
    shape: str
    """Occupied cells of a ground-truth or predicted shape."""
    background: str = "#FFFFFF"
    """Figure background and empty cells of a shape."""

    # --- prediction errors ---
    true_negative: str
    true_positive: str
    false_positive: str
    false_negative: str

    # --- charts ---
    accent: str
    """Whatever should stand out: outlines, main curve, highlights."""
    muted: str = "#999999"
    """Secondary lines, e.g. baselines and grid lines."""
    text: str | None = None
    """Text and axes. Default: dark or light, depending on the background."""
    cycle: tuple[str, ...] = (
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
    )
    """Colors of consecutive lines, bars, etc."""

    # --- rays ---
    ray: str | None = None
    """Default: accent."""
    ray_old: str | None = None
    """Rays of earlier steps, usually drawn transparent. Default: ray."""
    ray_start: str = "#2CA02C"
    ray_end: str = "#D62728"
    contact: str | None = None
    """Contact point markers. Default: occupied."""

    # --- colormaps ---
    probability: Colormap | str
    """Occupancy probability: 0 = free, 1 = occupied."""
    uncertainty: Colormap | str = field(
        default_factory=lambda: ramp(
            "#FFFFFF", "#FFF1C9", "#FFC24B", "#F26B21", "#C21A3A", "#5C0A2E"
        )
    )
    """Uncertainty 4p(1-p): 0 = sure, 1 = undecided."""
    sdf: Colormap | str = "RdBu"
    """Signed distances, centered on 0."""
    density: Colormap | str = "viridis"
    """Counts and histograms."""
    features: Colormap | str = "magma_r"
    """Activations of a network."""

    # --- output ---
    fonts: tuple[str, ...] = ("Arial", "DejaVu Sans")
    """The first installed font is used."""
    dpi: int = 150
    """Resolution of saved figures."""

    def __post_init__(self) -> None:
        derived: dict[str, str] = {
            "text": "#F2F2F2" if _is_dark(self.background) else "#1A1A1A",
            "ray": self.accent,
            "ray_old": self.ray or self.accent,
            "contact": self.occupied,
        }
        for name, value in derived.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)  # the dataclass is frozen

    @property
    def state_cmap(self) -> ListedColormap:
        """For 0 = unknown, 1 = free, 2 = occupied (use vmin=0, vmax=2)."""
        return ListedColormap([self.unknown, self.free, self.occupied])

    @property
    def error_cmap(self) -> ListedColormap:
        """For 0 = TN, 1 = TP, 2 = FP, 3 = FN (use vmin=0, vmax=3)."""
        return ListedColormap(
            [
                self.true_negative,
                self.true_positive,
                self.false_positive,
                self.false_negative,
            ]
        )

    @property
    def shape_cmap(self) -> ListedColormap:
        """For binary grids: 0 = empty, 1 = shape (use vmin=0, vmax=1)."""
        return ListedColormap([self.background, self.shape])

    def rc_params(self) -> dict[str, Any]:
        """Matplotlib defaults. All themes set the same keys, so switching leaves no traces."""
        pane = _mix(self.background, self.muted, 0.15)
        return {
            "font.family": ["sans-serif"],
            "font.sans-serif": list(self.fonts),
            "figure.facecolor": self.background,
            "axes.facecolor": self.background,
            "savefig.dpi": self.dpi,
            "text.color": self.text,
            "axes.edgecolor": self.text,
            "axes.labelcolor": self.text,
            "xtick.color": self.text,
            "ytick.color": self.text,
            "grid.color": self.muted,
            "legend.edgecolor": self.muted,
            "axes.prop_cycle": cycler(color=self.cycle),
            "image.cmap": _DEFAULT_CMAP,
            "axes3d.xaxis.panecolor": pane,
            "axes3d.yaxis.panecolor": pane,
            "axes3d.zaxis.panecolor": pane,
            "boxplot.boxprops.color": self.text,
            "boxplot.whiskerprops.color": self.text,
            "boxplot.capprops.color": self.text,
            "boxplot.flierprops.markeredgecolor": self.text,
        }


THEMES: dict[str, Theme] = {
    # TUM corporate design (colors from the TUM slide template)
    "tum": Theme(
        unknown="#DAD7CB",
        free="#98C6EA",
        occupied="#003359",
        shape="#003359",
        true_negative="#FFFFFF",
        true_positive="#0065BD",
        false_positive="#E37222",
        false_negative="#A2AD00",
        accent="#E37222",
        cycle=("#0065BD", "#E37222", "#A2AD00", "#64A0C8", "#003359", "#9C4A12"),
        probability=ramp("#FFFFFF", "#98C6EA", "#64A0C8", "#0065BD", "#003359"),
        uncertainty=ramp("#FFFFFF", "#F6D2B5", "#E37222", "#9C4A12"),
    ),
    # Uncertainty first: calm when sure, brightest at p = 0.5
    "spotlight": Theme(
        unknown="#D5DAE1",
        free="#EEF1F5",
        occupied="#1E2433",
        shape="#1E2433",
        true_negative="#FFFFFF",
        true_positive="#1E2433",
        false_positive="#FF2E63",
        false_negative="#FFB000",
        accent="#00B3A4",
        probability=ramp(
            (0, "#EEF1F5"),
            (0.25, "#C9D3E0"),
            (0.42, "#FFB000"),
            (0.5, "#FF2E63"),
            (0.58, "#FFB000"),
            (0.75, "#5B6170"),
            (1, "#1E2433"),
        ),
    ),
    # 5 bins of 0.2, only 0.4-0.6 is bright
    "bands": Theme(
        unknown="#D5DAE1",
        free="#EEF1F5",
        occupied="#1E2433",
        shape="#1E2433",
        true_negative="#FFFFFF",
        true_positive="#1E2433",
        false_positive="#FF2E63",
        false_negative="#FFB000",
        accent="#00B3A4",
        probability=ListedColormap(
            ["#E8EDF3", "#9FB3CF", "#FF2E63", "#4A5A75", "#1E2433"]
        ),
    ),
    "ink": Theme(
        unknown="#C9CCD3",
        free="#EFE8DA",
        occupied="#E4572E",
        shape="#1E2433",
        true_negative="#FFFFFF",
        true_positive="#24457A",
        false_positive="#E4572E",
        false_negative="#F2A93B",
        accent="#E4572E",
        probability=ramp(
            "#FFFFFF", "#DCE4F0", "#8FA8CC", "#4A6EA3", "#24457A", "#14264A"
        ),
    ),
    "diverging": Theme(
        unknown="#BDBDBD",
        free="#7CC4BA",
        occupied="#C2410C",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#2B2B2B",
        false_positive="#C2410C",
        false_negative="#0F766E",
        accent="#2B2B2B",
        probability=ramp("#0F766E", "#7CC4BA", "#EFEFEF", "#F0997B", "#B4380E"),
    ),
    "cividis": Theme(
        unknown="#C9CCD3",
        free="#F2EFE6",
        occupied="#D1495B",
        shape="#1E2433",
        true_negative="#FFFFFF",
        true_positive="#00224E",
        false_positive="#D1495B",
        false_negative="#D3C164",
        accent="#D1495B",
        probability="cividis",
    ),
    "night": Theme(
        unknown="#273343",
        free="#3E5068",
        occupied="#FF69A8",
        shape="#CDF5FF",
        background="#1B2333",
        true_negative="#1B2333",
        true_positive="#61C3D9",
        false_positive="#FF69A8",
        false_negative="#F2A93B",
        accent="#FF69A8",
        cycle=("#61C3D9", "#FF69A8", "#F2A93B", "#CDF5FF", "#A78BFA", "#7CC4BA"),
        probability=ramp("#1B2333", "#1F4A6B", "#2C7DA0", "#61C3D9", "#CDF5FF"),
    ),
    "icefire": Theme(
        unknown="#2A2A2A",
        free="#2C6BA0",
        occupied="#F28C28",
        shape="#F5F5F5",
        background="#101010",
        true_negative="#101010",
        true_positive="#F5F5F5",
        false_positive="#F28C28",
        false_negative="#3A8BC4",
        accent="#F5F5F5",
        cycle=("#3A8BC4", "#F28C28", "#BDE7F5", "#D65A1F", "#FFD38A", "#7CC4BA"),
        probability=ramp(
            "#BDE7F5",
            "#3A8BC4",
            "#1D3A63",
            "#0B0B0B",
            "#6B1E1E",
            "#D65A1F",
            "#FFD38A",
        ),
    ),
    "mako": Theme(
        unknown="#D3D9DC",
        free="#EEF6F3",
        occupied="#F26B4F",
        shape="#0B2A33",
        true_negative="#FFFFFF",
        true_positive="#2B5576",
        false_positive="#F26B4F",
        false_negative="#5FC0AE",
        accent="#F26B4F",
        probability=ramp(
            "#FFFFFF", "#C8EBE0", "#5FC0AE", "#2E8A8F", "#2B5576", "#0B1F33"
        ),
    ),
    "mono": Theme(
        unknown="#D6D6D6",
        free="#FFFFFF",
        occupied="#D62828",
        shape="#111111",
        true_negative="#FFFFFF",
        true_positive="#111111",
        false_positive="#D62828",
        false_negative="#9E9E9E",
        accent="#D62828",
        probability=ramp("#FFFFFF", "#BDBDBD", "#6E6E6E", "#111111"),
    ),
    # Matplotlib's diverging colormaps: white at p = 0.5
    "rdbu": Theme(
        unknown="#E0E0E0",
        free="#4393C3",
        occupied="#B2182B",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#B2182B",
        false_positive="#F4A582",
        false_negative="#4393C3",
        accent="#1A1A1A",
        probability="RdBu_r",
    ),
    "coolwarm": Theme(
        unknown="#DDDDDD",
        free="#6F92F3",
        occupied="#B40426",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#B40426",
        false_positive="#F7A889",
        false_negative="#6F92F3",
        accent="#1A1A1A",
        probability="coolwarm",
    ),
    "seismic": Theme(
        unknown="#E0E0E0",
        free="#3030FF",
        occupied="#C00000",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#C00000",
        false_positive="#FF8080",
        false_negative="#3030FF",
        accent="#1A1A1A",
        probability="seismic",
    ),
    "prgn": Theme(
        unknown="#E0E0E0",
        free="#9970AB",
        occupied="#1B7837",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#1B7837",
        false_positive="#C2A5CF",
        false_negative="#762A83",
        accent="#1A1A1A",
        probability="PRGn",
    ),
    "piyg": Theme(
        unknown="#E0E0E0",
        free="#DE77AE",
        occupied="#4D9221",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#4D9221",
        false_positive="#F1B6DA",
        false_negative="#C51B7D",
        accent="#1A1A1A",
        probability="PiYG",
    ),
    "brbg": Theme(
        unknown="#E0E0E0",
        free="#BF812D",
        occupied="#01665E",
        shape="#2B2B2B",
        true_negative="#FFFFFF",
        true_positive="#01665E",
        false_positive="#DFC27D",
        false_negative="#8C510A",
        accent="#1A1A1A",
        probability="BrBG",
    ),
}

_active: Theme | None = None


def use_theme(theme: str | Theme) -> Theme:
    """Activate a theme, given by name or as an object, for all plots created from now on."""
    global _active
    if isinstance(theme, str):
        if theme not in THEMES:
            raise ValueError(
                f"Unknown theme {theme!r}. Available themes: {', '.join(THEMES)}"
            )
        theme = THEMES[theme]
    # Matplotlib only accepts registered names as the default colormap.
    cmap = theme.probability
    if isinstance(cmap, str):
        cmap = mpl.colormaps[cmap]
    mpl.colormaps.unregister(_DEFAULT_CMAP)
    mpl.colormaps.register(cmap, name=_DEFAULT_CMAP)
    mpl.rcParams.update(theme.rc_params())
    _active = theme
    return theme


def get_theme() -> Theme:
    """Return the active theme; initially the one selected with `TACTEX_THEME`."""
    if _active is None:
        return use_theme(get_settings().theme)
    return _active
