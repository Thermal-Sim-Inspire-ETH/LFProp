from __future__ import annotations

from collections.abc import Iterable, Mapping
from os import PathLike
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

if TYPE_CHECKING:
    from ..propeller import Propeller


LevelArray = np.ndarray | torch.Tensor
FigureSize = tuple[float, float]
SavePath = str | PathLike[str]
ACOUSTIC_MAP_MIN_DB = -80.0


class Plotter:
    """Visualization utilities for propeller acoustic and stress results."""

    def __init__(self, propeller: Propeller) -> None:
        self.propeller = propeller

    @staticmethod
    def combine_level_maps(*levels: LevelArray) -> np.ndarray:
        """Combine decibel maps by summing their linear acoustic power."""
        total_power = sum(
            10.0 ** (Plotter._as_numpy(level).astype(float) / 10.0) for level in levels
        )
        return 10.0 * np.log10(np.maximum(total_power, np.finfo(float).tiny))

    @staticmethod
    def _as_numpy(values: LevelArray) -> np.ndarray:
        """Convert arrays or tensors to NumPy without changing values."""
        if isinstance(values, torch.Tensor):
            return values.detach().cpu().numpy()
        return np.asarray(values)

    @staticmethod
    def _map_grid(levels: LevelArray, *, grid_size: int, mirror: bool) -> np.ndarray:
        """Reshape a flat map and apply the acoustic-map mirroring convention."""
        level_grid = Plotter._as_numpy(levels).reshape(grid_size, grid_size)
        if mirror:
            return np.vstack([level_grid[::-1, :], level_grid[1:, :]])
        return level_grid

    @staticmethod
    def _contour_levels(
        contour_levels: float | Iterable[float] | None,
    ) -> tuple[float, ...]:
        """Normalize contour input to zero or more dB levels."""
        if contour_levels is None:
            return ()
        return tuple(np.atleast_1d(np.asarray(contour_levels, dtype=float)))

    def plot_acoustic_maps(
        self,
        levels_by_title: Mapping[str, LevelArray],
        *,
        grid_size: int = 26,
        domain_size: float = 5.0,
        metric: str = "oaspl",
        columns: int = 3,
        figsize: FigureSize | None = None,
        cmap: str = "magma",
        contour_levels: float | Iterable[float] | None = None,
        mirror: bool = True,
        shared_color_scale: bool = False,
        save_path: SavePath | None = None,
    ) -> None:
        """Plot one or more acoustic level maps.

        Args:
            levels_by_title: Mapping from subplot titles to flat level maps in dB.
            grid_size: Number of samples along each input-map dimension.
            domain_size: Positive and negative extent of each plot axis.
            metric: ``"oaspl"`` for a dB(A) colorbar, otherwise dB.
            columns: Maximum number of subplot columns.
            figsize: Figure width and height in inches.
            cmap: Matplotlib color-map name.
            contour_levels: Optional labeled contour levels in dB.
            mirror: Mirror the half-plane map across its first row.
            shared_color_scale: Use one color scale and colorbar for all maps.
            save_path: Optional image output path.
        """
        metric = metric.lower()
        titles = list(levels_by_title)
        maps = [
            self._map_grid(levels_by_title[title], grid_size=grid_size, mirror=mirror)
            for title in titles
        ]
        contour_level_values = self._contour_levels(contour_levels)
        columns = min(int(columns), len(maps))
        rows = int(np.ceil(len(maps) / columns))
        figsize = figsize or (4.2 * columns, 3.2 * rows)

        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=figsize,
            constrained_layout=True,
            squeeze=False,
        )
        images = self._draw_level_maps(
            axes,
            titles,
            maps,
            grid_size=grid_size,
            domain_size=domain_size,
            cmap=cmap,
            contour_levels=contour_level_values,
            mirror=mirror,
            shared_color_scale=shared_color_scale,
        )
        colorbar_label = "OASPL [dB(A)]" if metric == "oaspl" else "OSPL [dB]"
        active_axes = list(axes.flat[: len(maps)])
        colorbar_targets = (
            [(images[0], active_axes)]
            if shared_color_scale
            else list(zip(images, active_axes))
        )
        for image, target_axes in colorbar_targets:
            colorbar = fig.colorbar(
                image,
                ax=target_axes,
                shrink=1,
                aspect=10,
                pad=0.05,
                ticks=np.arange(image.norm.vmin, image.norm.vmax + 10.0, 10.0),
            )
            colorbar.set_label(colorbar_label, fontsize=12)
            colorbar.ax.tick_params(labelsize=12)

        if save_path is not None:
            fig.savefig(save_path, dpi=200)
        plt.show()

    def _draw_level_maps(
        self,
        axes: np.ndarray,
        titles: list[str],
        maps: list[np.ndarray],
        *,
        grid_size: int,
        domain_size: float,
        cmap: str,
        contour_levels: tuple[float, ...],
        mirror: bool,
        shared_color_scale: bool,
    ) -> list[mpl.collections.QuadMesh]:
        bounds = (
            [self._level_map_bounds(maps)] * len(maps)
            if shared_color_scale
            else [self._level_map_bounds([level_map]) for level_map in maps]
        )
        x_range = np.linspace(-domain_size, domain_size, grid_size)
        y_count = 2 * grid_size - 1 if mirror else grid_size
        y_range = np.linspace(-domain_size, domain_size, y_count)
        x_plot, y_plot = np.meshgrid(x_range, y_range)
        disk_angles = np.linspace(-np.pi, np.pi, 100)
        disk_radius = 10.0 * self.propeller.geometry["tip_radius"]
        images = []

        for axis, title, level_map, (vmin, vmax) in zip(
            axes.flat, titles, maps, bounds
        ):
            display_map = np.maximum(level_map, vmin)
            image = axis.pcolormesh(
                y_plot,
                x_plot,
                display_map,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                shading="gouraud",
                zorder=1,
            )
            images.append(image)
            axis.plot(
                disk_radius * np.cos(disk_angles),
                disk_radius * np.sin(disk_angles),
                "--",
                c="g",
                linewidth=1,
            )
            self._draw_contours(axis, y_plot, x_plot, level_map, contour_levels)
            axis.set_title(title, fontsize=12)
            axis.set_xlabel("r [m]", fontsize=12)
            axis.set_ylabel("Z [m]", fontsize=12)
            axis.tick_params(axis="both", labelsize=12)
            axis.grid(True, alpha=0.15, color="white")

        for axis in axes.flat[len(maps) :]:
            axis.set_axis_off()
        return images

    @staticmethod
    def _level_map_bounds(maps: list[np.ndarray]) -> tuple[float, float]:
        """Return rounded dB bounds for one color scale."""
        values = np.concatenate([level_map.ravel() for level_map in maps])
        vmax = max(10.0, np.ceil(float(np.nanmax(values)) / 10.0) * 10.0)
        vmin = max(
            ACOUSTIC_MAP_MIN_DB,
            np.floor(float(np.nanmin(values)) / 10.0) * 10.0,
        )
        if vmax <= vmin:
            vmax = vmin + 10.0
        return vmin, vmax

    @staticmethod
    def _draw_contours(
        axis: plt.Axes,
        x: np.ndarray,
        y: np.ndarray,
        values: np.ndarray,
        contour_levels: tuple[float, ...],
    ) -> None:
        for level in contour_levels:
            contour = axis.contour(
                x,
                y,
                values,
                levels=[level],
                colors="white",
                linewidths=0.8,
                alpha=0.5,
            )
            axis.clabel(
                contour,
                inline=True,
                fontsize=12,
                fmt="%1.0f dB",
            )

    def plot_acoustic_map(
        self,
        levels: LevelArray,
        *,
        title: str = "Acoustic level",
        grid_size: int = 26,
        domain_size: float = 5.0,
        metric: str = "oaspl",
        figsize: FigureSize = (4.5, 2),
        cmap: str = "magma",
        contour_levels: float | Iterable[float] | None = None,
        mirror: bool = True,
        save_path: SavePath | None = None,
    ) -> None:
        """Plot one acoustic level map supplied explicitly in dB.

        Args:
            levels: Flat acoustic level map.
            title: Subplot title.
            grid_size: Number of samples along each input-map dimension.
            domain_size: Positive and negative extent of each plot axis.
            metric: ``"oaspl"`` for a dB(A) colorbar, otherwise dB.
            figsize: Figure width and height in inches.
            cmap: Matplotlib color-map name.
            contour_levels: Optional labeled contour levels in dB.
            mirror: Mirror the half-plane map across its first row.
            save_path: Optional image output path.
        """
        self.plot_acoustic_maps(
            {title: levels},
            grid_size=grid_size,
            domain_size=domain_size,
            metric=metric,
            columns=1,
            figsize=figsize,
            cmap=cmap,
            contour_levels=contour_levels,
            mirror=mirror,
            save_path=save_path,
        )
