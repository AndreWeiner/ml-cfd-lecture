"""Generate the POD plane example: python notebooks/rom_plane_animation.py notebooks/media"""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

from figure_style import WIDTH_MM, figure_style


def render(folder, theme):
    # The columns are orthonormal. Both panels use the same phase at each frame.
    basis = np.array([[1 / np.sqrt(2), 0], [0, 1], [1 / np.sqrt(2), 0]])
    phase = np.linspace(0, 2 * np.pi, 121)
    z = np.array([np.cos(phase), np.sin(phase)])
    x = basis @ z
    extent = np.array([[-1.15, 1.15], [-1.15, 1.15]])
    style = figure_style()
    style.update({"axes.prop_cycle": mpl.rcParamsDefault["axes.prop_cycle"],
                  "figure.facecolor": "#111111" if theme == "dark" else "white"})
    with plt.style.context("dark_background" if theme == "dark" else "default"), mpl.rc_context(style):
        fig = plt.figure(figsize=(WIDTH_MM["double"]/25.4, 3.2))
        fig.subplots_adjust(left=.04, right=.97, top=.87, bottom=.17, wspace=.23)
        space = fig.add_subplot(121, projection="3d", proj_type="ortho")
        space.set_facecolor(fig.get_facecolor())
        space.view_init(elev=18, azim=-125)
        space.plot_surface(extent / np.sqrt(2), extent.T, extent / np.sqrt(2),
                           color="C0", alpha=.17, shade=False)
        space.plot(*x, color="C0")
        point, = space.plot(*x[:, :1], "o", color="C1", ms=8)
        space.set(xlabel=r"$x_1$", ylabel=r"$x_2$", zlabel=r"$x_3$",
                  title="Full state", xlim=(-1,1), ylim=(-1.2,1.2), zlim=(-1,1))
        space.set_box_aspect((2, 2.4, 2))
        for axis in (space.xaxis, space.yaxis, space.zaxis):
            axis.set_ticks([-1, 0, 1])
            axis.pane.fill = False
        space.grid(False)
        plane = fig.add_subplot(122, aspect="equal")
        plane.set_facecolor(fig.get_facecolor())
        plane.plot(*z, color="C0")
        dot, = plane.plot(*z[:, :1], "o", color="C1", ms=8)
        plane.set(title="Coordinates in the plane", xlabel=r"$z_1$", ylabel=r"$z_2$",
                  xlim=(-1.2,1.2), ylim=(-1.2,1.2), xticks=[-1,0,1], yticks=[-1,0,1])
        fig.savefig(BytesIO(), format="png", dpi=100)
        stem = folder / f"rom-plane-{theme}"
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        writer = FFMpegWriter(fps=20, codec="h264", extra_args=["-pix_fmt","yuv420p"])
        with writer.saving(fig, stem.with_suffix(".mp4"), dpi=160):
            for i in range(len(phase)-1):
                point.set_data_3d(*x[:, i:i+1])
                dot.set_data(*z[:, i:i+1])
                writer.grab_frame()
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        render(folder, mode)
