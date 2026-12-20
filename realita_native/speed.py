"""Shared acceleration settings. Safe to import before loading PyTorch."""

SPEED_MODES = ("auto", "off", "turbo")


def validate_speed_mode(mode):
    if not isinstance(mode, str) or mode not in SPEED_MODES:
        raise ValueError("加速模式须为 auto、off 或 turbo")
    return mode
