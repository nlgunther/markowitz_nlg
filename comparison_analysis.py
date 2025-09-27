# from backtest.py
@dataclass
class OptimizationInput:
    """
    At time t, we have data from t-lookback to t-1.
    """

    prices: pd.DataFrame
    mean: pd.Series
    chol: np.array
    volas: np.array
    spread: pd.DataFrame
    quantities: np.ndarray
    cash: float
    risk_target: float
    risk_free: float

    @property
    def n_assets(self) -> int:
        return self.prices.shape[1]
    

#from markowitz.py
@dataclass
class Data:
    w_prevdataclass: np.ndarray  # (n_assets,) array of previous asset weights
    idio_mean: np.ndarray  # (n_assets,) array of idiosyncratic mean returns
    factor_mean: np.ndarray  # (n_factors,) array of factor mean returns
    risk_free: float  # risk-free rate
    factor_covariance_chol: np.ndarray  # (n_factors, n_factors) covariance matrix of factor returns
    idio_volas: np.ndarray  # (n_assets,) array of idiosyncratic volatilities
    F: np.ndarray  # (n_assets, n_factors) array of factor exposures
    kappa_short: np.ndarray  # (n_assets,) array of shorting cost
    kappa_borrow: float  # borrowing cost
    kappa_spread: np.ndarray  # (n_assets,) array of bid-ask spreads
    kappa_impact: np.ndarray  # (n_assets,) array of market impact costs

    @property
    def n_assets(self) -> int:
        return self.w_prev.size

    @property
    def volas(self) -> np.ndarray:
        return self.idio_volas + np.linalg.norm(self.F @ self.factor_covariance_chol, axis=1)
    

@dataclass
class Parameters:
    w_min: np.ndarray  # (n_assets,) array of lower bounds on asset weights
    w_max: np.ndarray  # (n_assets,) array of upper bounds on asset weights
    c_min: float  # lower bound on cash weight
    c_max: float  # upper bound on cash weight
    z_min: np.ndarray  # (n_assets,) array of lower bounds on trades
    z_max: np.ndarray  # (n_assets,) array of upper bounds on trades
    T_tar: float  # turnover target
    L_tar: float  # leverage target
    rho_mean: np.ndarray  # (n_assets,) array of mean returns for rho
    rho_covariance: float  # uncertainty in covariance matrix
    gamma_hold: float  # holding cost
    gamma_trade: float  # trading cost
    gamma_turn: float  # turnover cost
    gamma_risk: float  # risk cost
    gamma_leverage: float  # leverage cost
    risk_target: float  # risk target as volatility


'''
In taming.py, the strategies are created with a single OptimizationInput argument
and then passed as the first argument to run_backtest().
Inputs in the form of OptimizationInput are created in backtest.py and passed to the strategy at each time step.
Basic strategies are created in taming.py, such as equal_weighted() and ewma(), and more complex strategies are created in tuning_utils.py, such as markowitz() and markowitz_soft().
The strategy function is expected to have the signature strategy(inputs: OptimizationInput) -> tuple[np.ndarray, float, cp.Problem].
The strategy returns a tuple (w, c, problem), where w is the new weights, c is the cash weight, and problem is the cvxpy Problem instance.
The strategy can use the data in inputs to set up and solve a portfolio optimization problem by first converting the OptimizationInput to Data and Parameters instances
So the plan should be to create OptimizationInput in the style of taming.py and pass it to markowitz().
This leaves open the use of markowitz & markwitz_*() in other contexts, such as tuning_utils.py, where the inputs are not in the form of OptimizationInput
but rather in the form of the more primitive Data and Parameters.
The program control flow is:
taming.py -> run_backtest() (loads prices, spreads and risk-free rate) 
-> backtest.py (creates OptimizationInput) 
-> strategy {in line 128} -> markowitz() -> returns (w, c, problem)
get_basic_data_and_parameters() in taming.py creates Data and Parameters directly from raw inputs encode as OptimizationInput.
get_data_and_parameters() in tuning_utils.py creates Data and Parameters from OptimizationInputs, a HyperParameters object
and a Targets object, the latter two from tuning_utils.py.  Note that markowitz() is called in both taming.py and tuning_utils.py
and in both cases it is passed Data and Parameters instances, and markowitz_soft() is called in tuning_utils.py and is also passed
Data and Parameters instances.
'''