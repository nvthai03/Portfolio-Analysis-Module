import numpy as np
import pandas as pd


def fix_covariance_matrix(matrix: np.ndarray) -> np.ndarray:
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues[eigenvalues < 0] = 0
        return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    except np.linalg.LinAlgError:
        return np.diag(np.diag(matrix))


def simulate_paths(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    weights: np.ndarray,
    initial_investment: float,
    num_simulations: int,
    num_days: int,
) -> np.ndarray:
    """
    Vectorized Monte Carlo simulation.
    Output shape: (num_days, num_simulations)
    """
    random_returns = np.random.multivariate_normal(
        mean_returns,
        cov_matrix,
        size=(num_simulations, num_days)
    )  # (num_simulations, num_days, num_assets)

    portfolio_returns = random_returns @ weights  # (num_simulations, num_days)
    sim_paths = initial_investment * np.cumprod(1 + portfolio_returns, axis=1)

    return sim_paths.T  # (num_days, num_simulations)


def run_monte_carlo_simulation(
    returns_df: pd.DataFrame,
    weights_array: np.ndarray,
    initial_investment: float,
    num_simulations: int,
    num_days: int,
) -> pd.DataFrame:
    mean_returns = returns_df.mean().values
    cov_matrix = returns_df.cov().values
    fixed_cov_matrix = fix_covariance_matrix(cov_matrix)

    sim_array = simulate_paths(
        mean_returns=mean_returns,
        cov_matrix=fixed_cov_matrix,
        weights=weights_array,
        initial_investment=initial_investment,
        num_simulations=num_simulations,
        num_days=num_days,
    )
    return pd.DataFrame(sim_array, index=range(1, num_days + 1))


def run_mpt_simulation_vectorized(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    num_simulations: int,
    risk_free_rate: float,
):
    num_assets = len(mean_returns)

    raw_weights = np.random.random((num_simulations, num_assets))
    weights_matrix = raw_weights / raw_weights.sum(axis=1, keepdims=True)

    portfolio_returns = weights_matrix @ mean_returns.values
    temp = weights_matrix @ cov_matrix.values
    portfolio_volatility = np.sqrt(np.einsum("ij,ij->i", temp, weights_matrix))
    sharpe_ratios = (portfolio_returns - risk_free_rate) / portfolio_volatility

    results = np.array([portfolio_returns, portfolio_volatility, sharpe_ratios])
    return results, weights_matrix