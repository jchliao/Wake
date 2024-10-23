from abc import ABC, abstractmethod
from py_wake import np
from numpy import newaxis as na
from py_wake.utils.gradients import cabs
from py_wake.utils.model_utils import method_args, RotorAvgAndGroundModelContainer, XRLUTModel
from py_wake.superposition_models import WeightedSum
from py_wake.utils.grid_interpolator import GridInterpolator
import inspect


class DeficitModel(ABC, RotorAvgAndGroundModelContainer):
    deficit_initalized = False

    def __init__(self, rotorAvgModel=None, groundModel=None, use_effective_ws=True, use_effective_ti=False):
        RotorAvgAndGroundModelContainer.__init__(self, rotorAvgModel=rotorAvgModel, groundModel=groundModel)

        self.WS_key = ['WS_ilk', 'WS_eff_ilk'][use_effective_ws]
        self.TI_key = ['TI_ilk', 'TI_eff_ilk'][use_effective_ti]

    @property
    def additional_args(self):
        return {self.WS_key, self.TI_key}

    @property
    def args4deficit(self):
        args4deficit = RotorAvgAndGroundModelContainer.args4model.fget(self)  # @UndefinedVariable
        args4deficit |= method_args(self.calc_deficit)
        if hasattr(self, 'calc_deficit_downwind'):
            args4deficit |= method_args(self.calc_deficit_downwind)
        args4deficit |= method_args(self._calc_layout_terms)
        args4deficit |= self.additional_args

        return args4deficit - {'WS_ref_ilk', 'WS_ref_ijlk'}

    def _calc_layout_terms(self, **_):
        """Calculate layout dependent terms, which is not updated during simulation"""

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in {'layout_factor_ijlk', 'denominator_ijlk'}}

    @abstractmethod
    def calc_deficit(self):
        """Calculate wake deficit caused by the x'th most upstream wind turbines
        for all wind directions(l) and wind speeds(k) on a set of points(j)

        This method must be overridden by subclass

        See documentation of EngineeringWindFarmModel for a list of available input arguments

        Returns
        -------
        deficit_jlk : array_like
        """

    # def calc_deficit_downwind(self, yaw_ilk, **kwargs):
    #     if np.any(yaw_ilk != 0):
    #         deficit_normal = self.calc_deficit(yaw_ilk=yaw_ilk, **kwargs)
    #         return deficit_normal
    #         return np.cos(yaw_ilk[:, na]) * deficit_normal
    #     else:
    #         return self.calc_deficit(yaw_ilk=yaw_ilk, **kwargs)

    def get_WS_ref_kwargs(self, kwargs):
        WS_key = self.WS_key
        if WS_key not in kwargs:
            return {}
        if WS_key == 'WS_jlk':
            return {'WS_ref_ijlk': kwargs[WS_key][na]}
        else:
            return {'WS_ref_ilk': kwargs[WS_key],
                    'WS_ref_ijlk': kwargs[WS_key][:, na]}

    def __call__(self, **kwargs):
        return self.wrap(self.calc_deficit)(**kwargs, **self.get_WS_ref_kwargs(kwargs))

    def calc_layout_terms(self, **kwargs):
        return self.wrap(self._calc_layout_terms, '_calc_layout_terms')(**kwargs)


class WakeRadiusTopHat():
    """Super class of Models with a tophat shapt limited by the wake radius, e.g. NOJDeficit, GCLTurbulence etc"""


class BlockageDeficitModel(DeficitModel):
    def __init__(self, upstream_only=False, superpositionModel=None, rotorAvgModel=None, groundModel=None,
                 use_effective_ws=False):
        """Parameters
        ----------
        upstream_only : bool, optional
            if true, downstream deficit from this model is set to zero
        superpositionModel : SuperpositionModel or None
            Superposition model used to sum blockage deficit.
            If None, the superposition model of the wind farm model is used
        """
        DeficitModel.__init__(self, rotorAvgModel=rotorAvgModel, groundModel=groundModel,
                              use_effective_ws=use_effective_ws)
        self.upstream_only = upstream_only
        self.superpositionModel = superpositionModel

    def calc_blockage_deficit(self, dw_ijlk, **kwargs):
        deficit_ijlk = self.wrap(self.calc_deficit)(dw_ijlk=dw_ijlk, **kwargs)
        if self.upstream_only:
            rotor_pos = -1e-10
            deficit_ijlk *= (dw_ijlk < rotor_pos)
        return deficit_ijlk

    def remove_wake(self, deficit_ijlk, dw_ijlk, cw_ijlk, D_src_il, wake_radius_ijlk, induc_ijlk=None):
        # indices in downstream where cw < wake_radius
        R_ijlk = (D_src_il / 2)[:, na, :, na]
        iw = ((dw_ijlk / R_ijlk >= -self.limiter) & (cabs(cw_ijlk) <= wake_radius_ijlk))
        deficit_ijlk = np.where(iw, 0., deficit_ijlk)

        if induc_ijlk is not None:
            # Close to the rotor the induced velocities become unphysical in some models and are
            # limited to the induction in the rotor plane estimated by BEM.
            deficit_ijlk = np.where(np.abs(deficit_ijlk) > induc_ijlk, induc_ijlk * np.sign(deficit_ijlk), deficit_ijlk)
        return deficit_ijlk


class WakeDeficitModel(DeficitModel, ABC):

    def wake_radius(self, dw_ijlk, **_):
        """Calculates the radius of the wake of the i'th turbine
        for all wind directions(l) and wind speeds(k) at a set of points(j)

        This method must be overridden by subclass

        Arguments required by this method must be added to the class list
        args4deficit

        Returns
        -------
        wake_radius_ijlk : array_like
        """
        raise NotImplementedError("wake_radius not implemented for %s" % self.__class__.__name__)


class ConvectionDeficitModel(WakeDeficitModel):

    @property
    def args4deficit(self):
        args4deficit = WakeDeficitModel.args4deficit.fget(self)
        try:
            if isinstance(self.windFarmModel.superpositionModel, WeightedSum):
                args4deficit |= method_args(self.calc_deficit_convection)
        except AttributeError:
            # A deficit model instantiated and not attached to a wind farm model has no windFarmModel attribute)
            pass
        return args4deficit

    @abstractmethod
    def calc_deficit_convection(self):
        """Calculate wake deficit caused by the x'th most upstream wind turbines
        for all wind directions(l) and wind speeds(k) on a set of points(j)

        This method must be overridden by subclass

        Arguments required by this method must be added to the class list
        args4deficit

        See documentation of EngineeringWindFarmModel for a list of available input arguments

        Returns
        -------
        deficit_centre_ijlk : array_like
            Wind speed deficit caused by the i'th turbine at j'th downstream location, without accounting for crosswind distance (ie cw = 0)
        uc_ijlk : array_like
            Convection velocity of the i'th turbine at locations j
        sigma_sqr_ijlk : array_like
            Squared wake width of i'th turbine at j
        """


class XRLUTDeficitModel(WakeDeficitModel, BlockageDeficitModel, XRLUTModel):
    """Deficit model based on xarray.dataarray look-up table with linear interpolation"""

    def __init__(self, da, get_input=None, get_output=None,
                 method='linear', bounds='limit',
                 rotorAvgModel=None, groundModel=None, use_effective_ws=True, use_effective_ti=False):
        """
        Parameters
        ----------
        da : xarray.dataarray
            dataarray containing lookup table.
        get_input : function or None, optional
            if None (default): The get_input method of XRDeficitModel is used. This option requires that the
            names of the input dimensions matches names of the default PyWake keyword arguments, e.g. dw_ijlk, WS_ilk,
            D_src_il, etc, or user-specified custom inputs
            if function: The names of the input for the function should match the names of the default PyWake
            keyword arguments, e.g. dw_ijlk, WS_ilk, D_src_il, etc, or user-specified custom inputs.
            The function should output interpolation coordinates [x_ijlk, y_ijlk, ...], where (x,y,...) match
            the order of the dimensions of the dataarray
        get_output : function or None, optional
            if None (default): The interpolated output is scaled with the local wind speed, WS_ilk,
            or local effective wind speed, WS_eff_ilk, depending on the value of <use_effective_ws>.
            if function: The function should take the argument output_ijlk and an optional set of PyWake inputs. The
            names of the PyWake inputs should match the names of the default PyWake keyword arguments,
            e.g. dw_ijlk, WS_ilk, D_src_il, etc, or user-specified custom inputs.
            The function should return deficit_ijlk
        method : {'linear' or 'nearest} or [{'linear' or 'nearest}, ...]
            interpolation method
        bounds : {'limit', 'check', 'ignore'}
            how to handle out-of-bounds coordinate interpolation, see GridInterpolator
        """
        XRLUTModel.__init__(self, da, get_input, get_output, method=method, bounds=bounds)
        BlockageDeficitModel.__init__(self, upstream_only=True, rotorAvgModel=rotorAvgModel, groundModel=groundModel)
        WakeDeficitModel.__init__(self, rotorAvgModel, groundModel, use_effective_ws, use_effective_ti)

    @property
    def args4deficit(self):
        return XRLUTModel.args4model.fget(self) | WakeDeficitModel.args4deficit.fget(self)

    def get_output(self, output_ijlk, **kwargs):
        """Default get_output function.
        This function just scales the interpolated values with the local wind speed, WS_ilk, or local effective
        wind speed, WS_eff_ilk, depending on the value of <use_effective_ws>"""
        return output_ijlk * kwargs[self.WS_key][:, na]

    def calc_deficit(self, **kwargs):
        return XRLUTModel.__call__(self, **kwargs)


class SurrogateDeficitModel(WakeDeficitModel, BlockageDeficitModel):
    """Deficit model based on py_wake.utils.tensorflow_surrogate_utils.TensorFlowModel"""

    def __init__(self, surrogateModel, get_input, get_output=None,
                 rotorAvgModel=None, groundModel=None, use_effective_ws=True, use_effective_ti=False):
        """
        Parameters
        ----------
        surrogateModel : SurrogateModel
            Surrogate model, e.g. a TensorFlowModel
        get_input : function or None, optional
            if None (default): The get_input method of XRDeficitModel is used. This option requires that the
            names of the input dimensions matches names of the default PyWake keyword arguments, e.g. dw_ijlk, WS_ilk,
            D_src_il, etc, or user-specified custom inputs
            if function: The names of the input for the function should match the names of the default PyWake
            keyword arguments, e.g. dw_ijlk, WS_ilk, D_src_il, etc, or user-specified custom inputs.
            The function should output interpolation coordinates [x_ijlk, y_ijlk, ...], where (x,y,...) match
            the order of the dimensions of the dataarray
        get_output : function or None, optional
            if None (default): The interpolated output is scaled with the local wind speed, WS_ilk,
            or local effective wind speed, WS_eff_ilk, depending on the value of <use_effective_ws>.
            if function: The function should take the argument output_ijlk and an optional set of PyWake inputs. The
            names of the PyWake inputs should match the names of the default PyWake keyword arguments,
            e.g. dw_ijlk, WS_ilk, D_src_il, etc, or user-specified custom inputs.
            The function should return deficit_ijlk
        """
        BlockageDeficitModel.__init__(self, upstream_only=True, rotorAvgModel=rotorAvgModel, groundModel=groundModel)
        WakeDeficitModel.__init__(self, rotorAvgModel, groundModel, use_effective_ws, use_effective_ti)
        self.surrogateModel = surrogateModel
        self.get_input = get_input
        if get_output:
            self.get_output = get_output
        self._args4model = (set(inspect.getfullargspec(self.get_input).args) |
                            set(inspect.getfullargspec(self.get_output).args)) - {'self', 'output_ijlk'}

    @property
    def args4deficit(self):
        return WakeDeficitModel.args4deficit.fget(self) | set(self._args4model)

    def get_output(self, output_ijlk, **kwargs):
        """Default get_output function.
        This function just scales the surrogate values with the local wind speed, WS_ilk, or local effective
        wind speed, WS_eff_ilk, depending on the value of <use_effective_ws>"""
        return output_ijlk * kwargs[self.WS_key][:, na]

    # TODO:
    # def calc_deficit(self, **kwargs):
    #     inputs = self.get_input(**kwargs)
    #     max_dim = max([len(v.shape) for v in inputs])
    #     shape = np.max([(v.shape + (1,) * max_dim)[:max_dim] for v in inputs], 0)
    #     inputs = np.array([np.broadcast_to(v, shape).ravel() for v in inputs]).T
    #     deficit = self.get_output(self.surrogateModel.predict_output(inputs).reshape(shape), **kwargs)
    #     return deficit

    def calc_deficit(self, **kwargs):
        inputs = self.get_input(**kwargs)
        max_dims = [0, 0, 0, 0]
        for inp in inputs:
            if len(inp.shape) == 3:
                max_dims[0] = max(max_dims[0], inp.shape[0])
                max_dims[2] = max(max_dims[2], inp.shape[1])
                max_dims[3] = max(max_dims[3], inp.shape[2])
            elif len(inp.shape) == 4:
                for j in range(4):
                    max_dims[j] = max(max_dims[j], inp.shape[j])
            else:
                raise Exception("Invalid input shape")
        inputs = np.array(
            [
                np.broadcast_to(
                    v,
                    tuple(max_dims),
                ).ravel()
                for v in inputs
            ]
        ).T
        deficit = self.get_output(
            self.surrogateModel.predict_output(inputs).reshape(tuple(max_dims)),
            **kwargs,
        )
        return deficit

    def wake_radius(self, D_src_il, dw_ijlk, **_):
        # Set at twice the source radius for now
        return np.zeros_like(dw_ijlk) + D_src_il[:, na, :, na]
