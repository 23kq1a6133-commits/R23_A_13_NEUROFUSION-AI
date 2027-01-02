from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    """Rectangle in normalised (0..1) frame coordinates. A polygon region can later
    replace this class as long as it keeps `name` and `contains(nx, ny)`."""
    name: str
    x1: float
    y1: float
    x2: float
    y2: float

    def contains(self, nx, ny):
        return self.x1 <= nx < self.x2 and self.y1 <= ny < self.y2

    def pixels(self, w, h):
        return int(self.x1 * w), int(self.y1 * h), int(self.x2 * w), int(self.y2 * h)


class RegionManager:
    def __init__(self, regions):
        self.regions = list(regions)

    @classmethod
    def grid(cls, rows, cols):
        return cls(Region(f"R{r + 1}C{c + 1}", c / cols, r / rows, (c + 1) / cols, (r + 1) / rows)
                   for r in range(rows) for c in range(cols))

    def locate(self, x, y, w, h):
        """Region name for a pixel position; positions on/over the frame edge are clamped in."""
        if w <= 0 or h <= 0:
            return None
        nx, ny = min(max(x / w, 0.0), 0.999999), min(max(y / h, 0.0), 0.999999)
        for r in self.regions:
            if r.contains(nx, ny):
                return r.name
        return None
