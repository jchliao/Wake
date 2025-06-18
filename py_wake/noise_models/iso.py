import numpy as np
from py_wake.site.distance import StraightDistance
from numpy import newaxis as na
from py_wake.utils.grid_interpolator import GridInterpolator
import warnings


class ISONoiseModel:

    def __init__(self, src_x, src_y, src_h, freqs, sound_power_level,
                 elevation_function=lambda x, y: np.zeros(np.shape(x)),
                 delta_swl_correction=None):
        """ISO 9613-2 noise model for outdoor sound propagation with atmospheric absorption (ISO 9613-1).
        
        Calculates sound pressure levels including spherical spreading, ground effects, 
        and atmospheric absorption. Supports directional sound power level corrections.

        Parameters
        ----------
        src_x, src_y : array_like
            Source coordinates
        src_h : array_like or float
            Source heights (typically hub height)
        freqs : array_like
            Frequencies of sound_power_level
        sound_power_level : array_like
            Emitted sound power level, shape=(n_sources, n_freq)
        elevation_function : callable, optional
            Function returning ground elevation
        delta_swl_correction : callable, optional
            Function for directional sound power level corrections
        """

        self.elevation_function = elevation_function
        self.src_x, self.src_y = src_x, src_y
        self.src_h = np.zeros_like(src_x) + src_h
        self.src_z = elevation_function(src_x, src_y)
        self.n_src = len(src_x)
        self.distance = StraightDistance()
        self.freqs = freqs
        self.sound_power_level = sound_power_level
        self.delta_swl_correction = delta_swl_correction

    def ground_eff(self, ground_distance_ijlk, distance_ijlk, ground_type):
        # Ground effects ISO

        freqs_init = np.array([63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 8000.0])

        src_h_ijlk = self.distance.src_h_ilk[:, na]
        rec_h_ijlk = self.distance.dst_h_j[na, :, na, na]

        hei_check_ijlk = 30.0 * (src_h_ijlk + rec_h_ijlk)

        q_ijlk = np.where(ground_distance_ijlk <= hei_check_ijlk, 0, 1 - hei_check_ijlk / ground_distance_ijlk)

        Gs = Gr = Gm = ground_type

        # for f=63Hz Am =-3*q, for other frequencies Am = -3 * q * (1-Gm)
        fak = np.where(freqs_init == 63.0, 1, (1 - Gm))
        Am_fijlk = -3.0 * q_ijlk[na] * fak[:, na, na, na, na]

        # 125 Hz
        a_source_ijlk = 1.5 + 3.0 * np.exp(-0.12 * (src_h_ijlk - 5.0)**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0)) + \
            5.7 * np.exp(-0.09 * src_h_ijlk**2) * \
            (1.0 - np.exp(-2.8 * (10.0**(-6.0)) * (ground_distance_ijlk**2)))
        a_rec_ijlk = 1.5 + 3.0 * np.exp(-0.12 * (rec_h_ijlk - 5.0)**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0)) + \
            5.7 * np.exp(-0.09 * rec_h_ijlk**2) * (1.0 - np.exp(-2.8 * (10.0**(-6.0)) * (ground_distance_ijlk**2)))

        # 250 Hz
        b_source_ijlk = 1.5 + 8.6 * np.exp(-0.09 * src_h_ijlk**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0))
        b_rec_ijlk = 1.5 + 8.6 * np.exp(-0.09 * rec_h_ijlk**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0))

        # 500 Hz
        c_source_ijlk = 1.5 + 14.0 * np.exp(-0.46 * src_h_ijlk**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0))
        c_rec_ijlk = 1.5 + 14.0 * np.exp(-0.46 * rec_h_ijlk**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0))

        # 1000 Hz
        d_source_ijlk = 1.5 + 5.0 * np.exp(-0.9 * src_h_ijlk**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0))
        d_rec_ijlk = 1.5 + 5.0 * np.exp(-0.9 * rec_h_ijlk**2) * (1.0 - np.exp(-ground_distance_ijlk / 50.0))

        zeros = np.zeros_like(ground_distance_ijlk)
        As_fijlk = np.array([zeros - 1.5,  # 63Hz
                             -1.5 + Gs * a_source_ijlk,  # 125Hz
                             -1.5 + Gs * b_source_ijlk,  # 250Hz
                             -1.5 + Gs * c_source_ijlk,  # 500Hz
                             -1.5 + Gs * d_source_ijlk,  # 1000Hz
                             zeros - 1.5 * (1.0 - Gs),  # 2000Hz
                             zeros - 1.5 * (1.0 - Gs)  # 8000Hz
                             ])

        Ar_fijlk = np.array([zeros - 1.5,  # 63 Hz
                             -1.5 + Gr * a_rec_ijlk,  # 125 Hz
                             -1.5 + Gr * b_rec_ijlk,  # 250 Hz
                             -1.5 + Gr * c_rec_ijlk,  # 500 Hz
                             -1.5 + Gr * d_rec_ijlk,  # 1000 Hz
                             zeros - 1.5 * (1.0 - Gr),  # 2000 Hz
                             zeros - 1.5 * (1.0 - Gr)  # 8000 Hz
                             ])

        # sum up As+Ar+Am
        Agr_fijlk = np.sum([As_fijlk, Ar_fijlk, Am_fijlk], 0)

        # Interpolation to other frequencies are actually not following the standard completely.
        ip = GridInterpolator([freqs_init], Agr_fijlk)
        Agr_ijlkf = np.moveaxis(ip(np.array([self.freqs]).T), 0, -1)

        # Area of sphere: 4pi R^2
        # 10*log_10(4pi) ~ 11
        # 10 * log_10(R^2) = 20 * log_10(R) =
        # reference area = 1.0 m^2
        Adiv_ijlk = 20.0 * np.log10(distance_ijlk / 1.0) + 11.0  # The geometrical spreading (divergence)

        ISO_ground_ijlkf = - Adiv_ijlk[:, :, :, :, na] - Agr_ijlkf

        return ISO_ground_ijlkf

    def atmab(self, distance_ij, T0, RH0, p_s):
        """ Atmospheric absorption

        Source: H. E. Bass, L. C. Sutherland, A. J. Zuckerwar, D. T. Blackstock, D. M. Hester;
        Atmospheric absorption of sound: Further developments. J. Acoust. Soc. Am. 1 January 1995; 97 (1): 680–683. https://doi.org/10.1121/1.412989
        Note that an erratum was published to correct eq. 3

        # inputs
        distance_ij : distance between source and observer in meter
        T0 : atmospheric temperature in deg C
        RH0 : relative humidity in pct
        p_s : atmospheric pressure in atm
        """
        T_0 = 293.15  # reference temperature in K
        T_01 = 273.16  # triple point isotherm temperature in K
        T = T0 + 273.15  # convert temperature from deg to K
        p_s0 = 1.0  # reference atmospheric pressure in atm
        #
        log10psatps0 = -6.8346 * (T_01 / T)**1.261 + 4.6151
        psatps0 = 10**log10psatps0  # saturation pressure of water vapor normalised by reference atmospheric pressure
        #
        h = RH0 * p_s0 / p_s * psatps0  # absolute humidity in pct
        #
        F = self.freqs / p_s  # frequency normalised by atmospheric pressure
        F2 = F**2
        #
        # relaxation frequency of oxygen normalised by atmospheric pressure
        F_rO = 1.0 / p_s0 * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
        F_rN = 1.0 / p_s0 * (T_0 / T)**(0.5) * (9.0 + 2.8e2 * h *
                                                np.exp(-4.17 * ((T_0 / T)**(1.0 / 3.0) - 1.0)))  # relaxation frequency of nitrogen normalised by atmospheric pressure
        #
        alpha = F2 * (1.84e-11 * (T / T_0)**(0.5) * p_s0 + (T / T_0)**(-5.0 / 2.0) *
                      (1.275e-2 * np.exp(-2239.1 / T) / (F_rO + F2 / F_rO) +
                       0.1068 * np.exp(-3352.0 / T) / (F_rN + F2 / F_rN)))  # sound absorption coefficient in nepers normalised by distance and atmospheric pressure
        #
        alpha_ps = alpha * p_s  # sound absorption coefficient in nepers normalised by distance
        #
        ISO_alpha = alpha_ps[na, na] * 20.0 / np.log(10.0) * distance_ij[:, :, na]  # sound absorption coefficient in dB
        return ISO_alpha

    def transmission_loss(self, rec_x, rec_y, rec_h, ground_type, patm, Temp, RHum):
        patm /= 101325.0  # convert unit of atmospheric pressure from pascal to atmosphere

        # transmission loss = ground effects + atmospheric absorption
        rec_h = np.zeros_like(rec_x) + rec_h
        rec_z = self.elevation_function(rec_x, rec_y)
        self.distance.setup(self.src_x, self.src_y, self.src_h, self.src_z, [rec_x, rec_y, rec_h, rec_z])
        ground_distance_ijlk = np.sqrt(self.distance.dx_ijlk**2 + self.distance.dy_ijlk**2)
        distance_ijlk = np.sqrt(self.distance.dx_ijlk**2 + self.distance.dy_ijlk**2 + self.distance.dh_ijlk**2)

        atm_abs_ijlkf = self.atmab(distance_ijlk, T0=Temp, RH0=RHum, p_s=patm)  # The atmospheric absorption term
        ground_eff_ijlkf = self.ground_eff(ground_distance_ijlk, distance_ijlk, ground_type)

        return ground_eff_ijlkf - atm_abs_ijlkf  # Delta_SPL

    def __call__(self, rec_x, rec_y, rec_h, patm, Temp, RHum, ground_type, **kwargs):
        """Calculate the sound pressure level at a list of reveicers

        Parameters
        ----------
        rec_x : array_like
            x coordinate, [m], of receivers
        rec_y : array_like
            y coordinate, [m], of receivers
        rec_h : array_like or float
            height, [m], of receivers (typically 2m)
        patm : float
            atmospheric pressure (Pa)
        Temp : float
            Temperature (deg celcius)
        RHum : float
            Relative humidity (%)
        ground_type : float
            Factor describing the amount of ground absorption, 0=hard reflective ground,
            e.g. paving, water, ice and concrete. 1= soft porous absorbing ground,
            e.g. grass, trees, other vegetation and farming land

        Returns
        -------
        total_spl : array_like
            Total sound pressure level at each receiver
        spl : array_like
            Sound pressure level of freqs, dim=(n_receiver, n_freq)
        """

        Delta_SPL_ijlkf = self.transmission_loss(rec_x, rec_y, rec_h, ground_type, patm, Temp, RHum)
        
        n_receivers = len(rec_x)
        
        sound_power_ijlkf = self.sound_power_level[:, na, na, na, :]
        sound_power_ijlkf = np.broadcast_to(sound_power_ijlkf, 
                                          (len(self.src_x), n_receivers, 1, 1, len(self.freqs)))

        if self.delta_swl_correction is not None:
            correction = self.delta_swl_correction(rec_x, rec_y, rec_h, self.freqs, **kwargs)
            sound_power_ijlkf = sound_power_ijlkf + correction * 100

        spl_jlkf = 10.0 * np.log10(np.sum(10.0**((sound_power_ijlkf + Delta_SPL_ijlkf) / 10.0), axis=0))
        total_spl_jlk = 10.0 * np.log10(np.sum(10.0**(spl_jlkf / 10.0), axis=-1))
        return total_spl_jlk, spl_jlkf


def main():
    if __name__ == '__main__':
        import matplotlib.pyplot as plt
        from py_wake.site._site import UniformSite
        from py_wake.examples.data.noise_example.turbine_noise import TurbineNoise
        from py_wake.utils.layouts import rectangle
        from py_wake.turbulence_models.crespo import CrespoHernandez
        from py_wake.deficit_models.gaussian import ZongGaussian
        from py_wake.flow_map import XYGrid
        from py_wake.utils.plotting import setup_plot

        wt = TurbineNoise()
        site = UniformSite()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'The .* model is not representative of the setup used in the literature')
        wfm = ZongGaussian(site, wt, turbulenceModel=CrespoHernandez())

        x, y = rectangle(4, 4, 5 * wt.diameter())
    
        
        sim_res = wfm(x, y, wd=[270, 271], ws=[8, 10], mode=[1], yaw=[0, 10])

        rec_x = np.array([x[0], x[-1]])
        rec_y = np.array([1000, 1000])
        rec_h = 2
        
        noise_map = sim_res.sel(wd=270, ws=8).noise_map(
            noiseModel=ISONoiseModel,
            grid=XYGrid(x=np.linspace(x.min()-500, x.max()+1500, 50),
                       y=np.linspace(y.min()-500, y.max()+1500, 40),
                       h=2),
            ground_type=0.0,
            atmopheric_pressure=101325,
            temperature=20,
            relative_humidity=80
        )
        
        nm = sim_res.sel(wd=270, ws=8).noise_model(noiseModel=ISONoiseModel)
        total_sp_jlk, spl_jlkf = nm(rec_x=rec_x, rec_y=rec_y, rec_h=rec_h, 
                                                      patm=101325, Temp=20, RHum=80, ground_type=0.0)
        

        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
        
        sim_res.flow_map(wd=270, ws=8).plot_wake_map(ax=ax1)
        ax1.plot(rec_x, rec_y, 'ro', markersize=8, label='Receivers')
        ax1.legend()
        
        ax2.plot(nm.freqs, spl_jlkf[0, 0, 0], 'b-', label='Receiver 1')
        ax2.plot(nm.freqs, spl_jlkf[1, 0, 0], 'r-', label='Receiver 2')
        setup_plot(xlabel='Frequency [Hz]', ylabel='Sound pressure level [dB]', ax=ax2)
        ax2.legend()
        
        total_spl_map = noise_map['Total sound pressure level']
        if len(total_spl_map.shape) > 2:
            total_spl_map = total_spl_map.squeeze()
        
        im = ax3.contourf(noise_map.x, noise_map.y, total_spl_map, levels=20, cmap='viridis')
        ax3.plot(x, y, 'wo', markersize=8, label='Turbines')
        ax3.plot(rec_x, rec_y, 'ro', markersize=8, label='Receivers')
        ax3.set_xlabel('x [m]')
        ax3.set_ylabel('y [m]')
        ax3.legend()
        ax3.set_aspect('equal')
        
        cbar = plt.colorbar(im, ax=ax3)
        cbar.set_label('Total SPL [dB]')
        
        plt.tight_layout()
        plt.show()


main()
