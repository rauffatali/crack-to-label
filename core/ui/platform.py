from __future__ import annotations

import sys

IS_MACOS = sys.platform == "darwin"
IS_WINDOWS = sys.platform.startswith("win")

SHORTCUT_MODIFIER = "Command" if IS_MACOS else "Control"
SHORTCUT_LABEL = "Cmd" if IS_MACOS else "Ctrl"
SHORTCUT_STATE_MASK = 0x8 if IS_MACOS else 0x4

UI_FONT_FAMILY = (
    "Helvetica Neue" if IS_MACOS else "Segoe UI" if IS_WINDOWS else "DejaVu Sans"
)
EMOJI_FONT_FAMILY = (
    "Apple Color Emoji" if IS_MACOS else "Segoe UI Emoji" if IS_WINDOWS else "Noto Color Emoji"
)


def shortcut_event(key: str) -> str:
    return f"<{SHORTCUT_MODIFIER}-{key}>"


def shortcut_label(key: str) -> str:
    return f"{SHORTCUT_LABEL}+{key}"


def shortcut_state_mask() -> int:
    return SHORTCUT_STATE_MASK
