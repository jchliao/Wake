from typing import Callable, Union
import pandas as pd
import numpy as np
import xarray as xr 

class WindDirection:
    def __init__(self, time_series: pd.Series):
        """Initialize with a pandas datetime series
        
        Args:
            time_series (pd.Series): Datetime series that defines the time points
        """
        self.time_series = time_series
        self.n_points = len(time_series)
    
    def uniform_direction(self, direction: np.ndarray) -> np.ndarray:
        """Generate uniform wind direction vectors
        
        Args:
            direction (np.ndarray): [x, y] wind direction vector
            
        Returns:
            np.ndarray: Array of wind vectors for each timestamp
        """
        return np.tile(direction, (self.n_points, 1))
    
    def random_direction(self) -> np.ndarray:
        """Generate random wind direction vectors
        
        Returns:
            np.ndarray: Array of random wind vectors for each timestamp
        """
        x = np.random.uniform(size=self.n_points)
        y = np.random.uniform(size=self.n_points)
        return np.column_stack((x, y, np.zeros(self.n_points)))
    
    def worst_case_direction(self, sun_vectors: np.ndarray) -> np.ndarray:
        """Generate worst case wind directions based on sun vectors
        
        Args:
            sun_vectors (np.ndarray): Array of sun position vectors
            
        Returns:
            np.ndarray: Array of wind vectors aligned with sun positions
        """
        if len(sun_vectors) != self.n_points:
            raise ValueError("Sun vectors length must match time series length")
        return np.column_stack((sun_vectors[:, 0], sun_vectors[:, 1], 
                              np.zeros(self.n_points)))
    
    def probabilistic_direction(self, dataset: xr.Dataset) -> np.ndarray:
        """Generate wind directions based on wind direction probability distribution from xarray Dataset
        
        Args:
            dataset (xr.Dataset): Dataset containing wind direction probabilities
                Must have:
                - 'P' variable with wind direction probabilities
                - 'wd' coordinate with wind directions
                - 'sector_width' attribute
                
        Returns:
            np.ndarray: Array of wind vectors based on probability distribution
        """
        # Verify required dataset components
        required_components = ['P', 'wd']
        for comp in required_components:
            if comp not in dataset:
                raise ValueError(f"Dataset must contain '{comp}'")
        
        if 'sector_width' not in dataset.attrs:
            raise ValueError("Dataset must have 'sector_width' attribute")
        
        probabilities = dataset.P.values
        wind_directions = dataset.wd.values
        sector_width = float(dataset.attrs['sector_width'])
        
        # Normalize probabilities if they don't sum to 1
        probabilities = probabilities / np.sum(probabilities)
        
        # Generate random sectors for each timestamp
        chosen_sectors = np.random.choice(wind_directions, size=self.n_points, 
                                        p=probabilities)
        
        # Generate random offsets within +/- half sector width
        random_offsets = np.random.uniform(-sector_width/2, sector_width/2, 
                                        self.n_points)
        
        # Calculate final angles
        angles = chosen_sectors + random_offsets
        
        # Convert to cartesian coordinates
        rad_angles = np.radians(angles)
        x = np.cos(rad_angles)
        y = np.sin(rad_angles)
        
        return np.column_stack((x, y, np.zeros(self.n_points)))

    
    def custom_direction(self, direction_func: Callable) -> np.ndarray:
        """Apply custom wind direction function
        
        Args:
            direction_func (Callable): Function that generates wind directions
            
        Returns:
            np.ndarray: Array of wind vectors from custom function
        """
        return direction_func(self.time_series)
    

if __name__ == "__main__":
    import numpy as np
    import xarray as xr

    from py_wake.examples.data.hornsrev1 import V80
    from py_wake.site import XRSite
    from py_wake.utils.layouts import rectangle
    import matplotlib.pyplot as plt
    wt = V80()
    f = [0.036, 0.039, 0.052, 0.07, 0.084, 0.064, 0.086, 0.118, 0.152, 0.147, 0.1, 0.052]
    A = [9.177, 9.782, 9.532, 9.91, 10.043, 9.594, 9.584, 10.515, 11.399, 11.687, 11.637, 10.088]
    k = [2.393, 2.447, 2.412, 2.592, 2.756, 2.596, 2.584, 2.549, 2.471, 2.607, 2.627, 2.326]
    wd = np.linspace(0, 360, len(f), endpoint=False)
    ti = .1

    uniform_site = XRSite(
        ds=xr.Dataset(data_vars={'WS': 10, 'P': ('wd', f), 'TI': ti},
                    coords={'wd': wd}))

    x, y = rectangle(5, 5, 5 * wt.diameter())
    
        # Create a sample datetime series
    dates = pd.date_range(start='2024-01-01', end='2024-01-02', freq='min')
    time_series = pd.Series(dates)

    # Initialize WindDirection with time series
    wind_dir = WindDirection(time_series)

    # Example: Uniform direction
    uniform_vectors = wind_dir.uniform_direction(np.array([1, 0]))  # East wind

    wind_dir = WindDirection(time_series)
    wind_vectors = wind_dir.probabilistic_direction(uniform_site.ds)
    fig, ax = plt.subplots()
    ax.scatter(dates, wind_vectors[:,0])
    plt.show()

    # Example: Custom direction based on time of day
    def time_based_direction(times):
        hours = times.dt.hour
        angles = hours * 15  # 15 degrees per hour
        rad_angles = np.radians(angles)
        x = np.cos(rad_angles)
        y = np.sin(rad_angles)
        return np.column_stack((x, y, np.zeros(len(times))))

    custom_vectors = wind_dir.custom_direction(time_based_direction)
    print(custom_vectors)

        
