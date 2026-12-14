"""Animation output shared by the run_*.py scripts.

Animations are written as animated WebP rather than GIF: at the same pixel
size a WebP is about five times smaller, and it keeps full colour (a GIF has
at most 256 colours per frame, which bands smooth colour maps).  Every current
browser plays animated WebP.
"""

from matplotlib.animation import PillowWriter

ANIM_DPI = 150          # ~2x the old GIFs: sharp on high-density screens


class WebPWriter(PillowWriter):
    """matplotlib PillowWriter that saves an animated WebP with a set quality,
    and optionally holds the last frame for `hold_last_ms` before looping."""

    def __init__(self, fps=10, quality=80, hold_last_ms=0, **kw):
        super().__init__(fps=fps, **kw)
        self.quality = quality
        self.hold_last_ms = hold_last_ms

    def finish(self):
        frames = [im.convert("RGB") for im in self._frames]
        d = int(1000 / self.fps)
        durations = [d] * len(frames)
        durations[-1] += self.hold_last_ms
        frames[0].save(self.outfile, format="WEBP", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, quality=self.quality, method=6)


def save_webp_frames(path, frames, durations, quality=80):
    """Save a list of PIL images as an animated WebP."""
    frames = [im.convert("RGB") for im in frames]
    frames[0].save(path, format="WEBP", save_all=True, append_images=frames[1:],
                   duration=list(durations), loop=0, quality=quality, method=6)
