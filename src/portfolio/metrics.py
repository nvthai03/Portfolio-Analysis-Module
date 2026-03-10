import numpy as np
import pandas as pd


def calculate_beta(portfolio_returns: pd.Series, benchmark_returns: pd.Series):
    covariance = portfolio_returns.cov(benchmark_returns)
    benchmark_variance = benchmark_returns.var()
    return covariance / benchmark_variance if benchmark_variance != 0 else 0


def calculate_var_cvar(returns: pd.Series, confidence_level: float = 95):
    var = np.percentile(returns, 100 - confidence_level)
    cvar = returns[returns <= var].mean()
    return var, cvar


def calculate_drawdown(portfolio_returns: pd.Series):
    cumulative_returns = (1 + portfolio_returns).cumprod()
    peak = cumulative_returns.expanding(min_periods=1).max()
    drawdown_series = (cumulative_returns - peak) / peak
    max_drawdown = drawdown_series.min()
    return drawdown_series, max_drawdown


def calculate_covariance_matrices(returns_df: pd.DataFrame, annualize_factor: int = 252):
    covariance_matrix = returns_df.cov() * annualize_factor

    negative_returns_df = returns_df.where(returns_df < returns_df.mean(), 0.0)
    semi_covariance_matrix = negative_returns_df.cov() * annualize_factor

    return {
        "covariance_matrix": covariance_matrix,
        "semi_covariance_matrix": semi_covariance_matrix,
    }