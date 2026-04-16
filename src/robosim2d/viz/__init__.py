"""可視化モジュール（matplotlib必須）"""

try:
    from robosim2d.viz.renderer import RealtimeVisualizer

    __all__ = ["RealtimeVisualizer"]
except ImportError:
    __all__ = []
