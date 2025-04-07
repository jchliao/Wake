from typing import Callable, Optional
import numpy as np
import pandas as pd


class WindDirection:
    def __init__(self, time_series: pd.Series):
        """Initialize wind direction generator

        Args:
            time_series (pd.Series): Datetime series that defines the time points
        """
        self.time_series = time_series
        self.n_points = len(time_series)

    @staticmethod
    def _to_cartesian(angles: np.ndarray) -> np.ndarray:
        """Convert angles in degrees to cartesian coordinates

        Args:
            angles (np.ndarray): Array of angles in degrees

        Returns:
            np.ndarray: Array of [x, y] coordinates
        """
        rad_angles = np.radians(angles)
        x = np.cos(rad_angles)
        y = np.sin(rad_angles)
        return np.column_stack((x, y))

    @staticmethod
    def _to_angle(vectors: np.ndarray) -> np.ndarray:
        """Convert cartesian coordinates to angles in degrees

        Args:
            vectors (np.ndarray): Array of [x, y] coordinates

        Returns:
            np.ndarray: Array of angles in degrees (0-360)
        """
        return (np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) + 360) % 360

    def uniform_direction(self, angle: float, return_angle: bool = False) -> np.ndarray:
        """Generate uniform wind direction vectors

        Args:
            angle (float): Wind direction angle in degrees
            return_angle (bool): If True, return angles instead of vectors

        Returns:
            np.ndarray: Array of wind vectors or angles
        """
        angles = np.full(self.n_points, angle)
        return angles if return_angle else self._to_cartesian(angles)

    def random_direction(
        self, seed: Optional[int] = None, return_angle: bool = False
    ) -> np.ndarray:
        """Generate random wind direction vectors

        Args:
            seed (int, optional): Random seed for reproducibility
            return_angle (bool): If True, return angles instead of vectors

        Returns:
            np.ndarray: Array of wind vectors or angles
        """
        if seed is not None:
            np.random.seed(seed)
        angles = np.random.uniform(0, 360, self.n_points)
        return angles if return_angle else self._to_cartesian(angles)

    def worst_case_direction(
        self, sun_vectors: np.ndarray, return_angle: bool = False
    ) -> np.ndarray:
        """Generate worst case wind directions aligned with sun vectors

        Creates wind directions that align with sun positions, which typically
        represents the worst case for shadow flicker as shadows would be cast
        in the same direction as the wind wake.

        Args:
            sun_vectors (np.ndarray): Array of sun position vectors [x, y]
            return_angle (bool): If True, return angles instead of vectors

        Returns:
            np.ndarray: Array of wind vectors [x, y] or angles in degrees
        """
        if len(sun_vectors) != self.n_points:
            raise ValueError(
                "Sun vectors length must match time series length")

        # Extract x-y components and normalize
        xy_vectors = sun_vectors[:, :2]
        norms = np.linalg.norm(xy_vectors, axis=1)
        mask = norms > 0  # Avoid division by zero

        # Initialize output array
        normalized = np.zeros_like(xy_vectors)
        normalized[mask] = xy_vectors[mask] / norms[mask, np.newaxis]

        if return_angle:
            return (
                np.degrees(np.arctan2(
                    normalized[:, 1], normalized[:, 0])) + 360
            ) % 360

        return normalized

    def probabilistic_direction(
        self,
        wd: np.ndarray,
        f: np.ndarray,
        seed: Optional[int] = None,
        return_angle: bool = False,
    ) -> np.ndarray:
        """Generate probabilistic wind directions

        Args:
            wd (np.ndarray): Array of wind directions in degrees
            f (np.ndarray): Array of probabilities for each direction
            seed (int, optional): Random seed for reproducibility
            return_angle (bool): If True, return angles instead of vectors

        Returns:
            np.ndarray: Array of wind vectors or angles
        """
        if seed is not None:
            np.random.seed(seed)

        # Normalize probabilities
        f_normalized = f / np.sum(f)

        # Calculate sector width assuming equal sectors
        if len(np.atleast_1d(wd)) > 1:
            sector_widths = np.diff(wd)
            if not np.allclose(sector_widths, sector_widths[0]):
                raise ValueError("All sectors must have the same width")
            sector_width = sector_widths[0]
        else:
            sector_width = 360

        # Generate random directions
        chosen_sectors = np.random.choice(
            wd, size=self.n_points, p=f_normalized)
        random_offsets = np.random.uniform(
            -sector_width / 2, sector_width / 2, self.n_points
        )
        angles = chosen_sectors + random_offsets

        return angles if return_angle else self._to_cartesian(angles)

    def custom_direction(
        self, direction_func: Callable[[pd.Series], np.ndarray]
    ) -> np.ndarray:
        """Apply custom wind direction function

        Args:
            direction_func (Callable): Function that takes time series and returns directions

        Returns:
            np.ndarray: Array of wind vectors
        """
        return direction_func(self.time_series)


def main():
    if __name__ == "__main__":
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.dates import DateFormatter
        from py_wake.shadow_models.suncalc import solar_position

        # Setup data
        f = [0, 0.039, 0.052, 0.07, 0, 0, 0, 0.118, 0.152, 0.147, 0.1, 0]
        wd = np.linspace(0, 360, len(f), endpoint=False)

        dates = pd.date_range(start="2024-01-01", end="2024-01-02", freq="min")
        time_series = pd.Series(dates)
        wind_dir = WindDirection(time_series)

        # Set style
        date_formatter = DateFormatter("%H:%M")

        fig = plt.figure(figsize=(12, 15))
        gs = fig.add_gridspec(5, 2, width_ratios=[3, 1])  # Increased rows to 5
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[2, 0])
        ax4 = fig.add_subplot(gs[3, 0])  # Random direction
        ax5 = fig.add_subplot(gs[4, 0])  # Worst case direction
        ax_rose = fig.add_subplot(gs[1, 1], projection="polar")

        # Plot 1: Uniform Direction
        uniform_angles = wind_dir.uniform_direction(150, return_angle=True)
        ax1.scatter(dates, uniform_angles, alpha=0.5, s=1, c="navy")
        ax1.set_ylabel("Wind Direction (degrees)")
        ax1.set_title("Uniform Wind Direction")
        ax1.set_ylim(-5, 365)
        ax1.xaxis.set_major_formatter(date_formatter)

        # Plot 2: Probabilistic Direction
        wind_angles = wind_dir.probabilistic_direction(
            wd, f, return_angle=True)
        ax2.scatter(dates, wind_angles, alpha=0.5, s=1, c="darkgreen")
        ax2.set_ylabel("Wind Direction (degrees)")
        ax2.set_title("Probabilistic Wind Direction")
        ax2.set_ylim(-5, 365)
        ax2.xaxis.set_major_formatter(date_formatter)

        # Wind rose plot
        wd_rad = np.radians(wd)
        ax_rose.bar(
            wd_rad, f, width=np.radians(np.diff(wd)[0]), alpha=0.6, color="darkgreen"
        )
        ax_rose.set_theta_direction(-1)  # clockwise
        ax_rose.set_theta_zero_location("N")
        ax_rose.set_title("Wind Rose")

        # Plot 3: Time-based Direction
        def time_based_direction(times):
            hours = times.dt.hour
            angles = hours * 15  # 15 degrees per hour
            rad_angles = np.radians(angles)
            # return np.column_stack((np.cos(rad_angles), np.sin(rad_angles)))
            return (np.degrees(rad_angles) + 360) % 360

        custom_angles = wind_dir.custom_direction(time_based_direction)
        ax3.scatter(dates, custom_angles, alpha=0.5, s=1, c="darkred")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("Wind Direction (degrees)")
        ax3.set_title("Time-based Wind Direction")
        ax3.set_ylim(-5, 365)
        ax3.xaxis.set_major_formatter(date_formatter)

        # Plot 4: Random Direction
        random_angles = wind_dir.random_direction(seed=42, return_angle=True)
        ax4.scatter(dates, random_angles, alpha=0.5, s=1, c="purple")
        ax4.set_ylabel("Wind Direction (degrees)")
        ax4.set_title("Random Wind Direction")
        ax4.set_ylim(-5, 365)
        ax4.xaxis.set_major_formatter(date_formatter)

        # Plot 5: Worst Case Direction
        # Create example sun vectors (simplified for demonstration)

        sun_vectors, celestial_coord = solar_position(dates, [55], [12])

        worst_case_angles = wind_dir.worst_case_direction(
            sun_vectors.squeeze(), return_angle=True
        )
        ax5.scatter(dates, worst_case_angles, alpha=0.5, s=1, c="orange")
        ax5.set_xlabel("Time")
        ax5.set_ylabel("Wind Direction (degrees)")
        ax5.set_title("Worst Case Wind Direction")
        ax5.set_ylim(-5, 365)
        ax5.xaxis.set_major_formatter(date_formatter)

        # Adjust layout and display
        plt.tight_layout()
        plt.show()


main()
