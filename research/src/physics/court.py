"""Metric court geometry in the right-handed, near-baseline coordinate frame."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Court:
    length_m: float = 23.77
    singles_width_m: float = 8.23
    doubles_width_m: float = 10.97
    baseline_width_m: float = .05
    line_width_m: float = .05
    service_distance_m: float = 6.40
    center_mark_length_m: float = .1

    def __post_init__(self):
        if not (.025 <= self.baseline_width_m <= .10 and .025 <= self.line_width_m <= .05):
            raise ValueError('Invalid line widths')
        if not (0 < self.singles_width_m < self.doubles_width_m and 0 < self.service_distance_m < self.length_m / 2):
            raise ValueError('Invalid court')

    @classmethod
    def from_config(cls, config):
        d = config['controls']['court']
        if d['baseline_outer_x_m'] != 0:
            raise ValueError('Baseline origin must be the outside edge')
        return cls(**{k: v for k, v in d.items() if k in cls.__annotations__})

    def bounds(self, doubles=False):
        w = (self.doubles_width_m if doubles else self.singles_width_m) / 2
        return np.array([[-self.length_m, -w], [0., w]])

    def contains(self, xy, doubles=False):
        low, high = self.bounds(doubles)
        p = np.asarray(xy)
        return np.all((p >= low) & (p <= high), axis=-1)

    def geometry(self):
        """Paint rectangles [xmin,ymin,xmax,ymax] in metres. Boundaries are outside edges."""
        l, a, b = self.length_m, self.singles_width_m / 2, self.doubles_width_m / 2
        t, w, m = self.baseline_width_m, self.line_width_m, self.center_mark_length_m
        net = -l / 2
        lo, hi = net - self.service_distance_m, net + self.service_distance_m
        paint = dict(near_baseline=[-t, -b, 0., b], far_baseline=[-l, -b, -l + t, b],
                     center_mark_near=[-t - m, -.025, -t, .025], center_mark_far=[-l + t, -.025, -l + t + m, .025],
                     near_service=[hi - w, -a, hi, a], far_service=[lo, -a, lo + w, a],
                     center_service=[lo, -.025, hi, .025])
        for key, y in [('singles', a), ('doubles', b)]:
            paint[key + '_y_plus'] = [-l, y - w, 0., y]
            paint[key + '_y_minus'] = [-l, -y, 0., -y + w]
        return dict(paint_m=paint, singles_bounds_m=self.bounds().tolist(), doubles_bounds_m=self.bounds(True).tolist(),
                    net=dict(x_m=net, center_height_m=.914, post_height_m=1.07,
                             doubles_posts_abs_y_m=b + .914, singles_sticks_abs_y_m=a + .914))
