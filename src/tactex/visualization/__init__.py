from tactex.visualization.themes import THEMES, Theme, get_theme, use_theme

__all__ = ["THEMES", "Theme", "get_theme", "use_theme"]

get_theme()  # applies the selected theme to matplotlib, so that every plot uses it
