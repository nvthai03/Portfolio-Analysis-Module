import numpy as np
import pandas as pd
from scipy.optimize import minimize, Bounds


def format_portfolio_output(
    weights: np.ndarray,
    total_investment: float,
    latest_prices: pd.Series,
    returns_df: pd.DataFrame,
    tickers: list,
    risk_free_rate: float,
):
    weights = np.array(weights)
    mean_returns = returns_df.mean() * 252
    cov_matrix = returns_df.cov() * 252

    initial_shares = (weights * total_investment) / latest_prices.values
    final_shares_series = np.floor(initial_shares / 100) * 100

    value_per_stock = final_shares_series * latest_prices.values
    actual_portfolio_value = np.sum(value_per_stock)

    actual_weights = (
        value_per_stock / actual_portfolio_value
        if actual_portfolio_value > 0
        else weights
    )

    actual_return = np.sum(mean_returns.values * actual_weights)
    actual_volatility = np.sqrt(actual_weights.T @ cov_matrix.values @ actual_weights)
    actual_sharpe = (
        (actual_return - risk_free_rate) / actual_volatility
        if actual_volatility > 0 else 0
    )

    return {
        "shares": pd.Series(final_shares_series, index=tickers).to_dict(),
        "value": {ticker: f"${val:,.0f}" for ticker, val in zip(tickers, value_per_stock)},
        "weights": {ticker: f"{w:.2%}" for ticker, w in zip(tickers, actual_weights)},
        "metrics": {
            "Annual Return": f"{actual_return:.2%}",
            "Volatility": f"{actual_volatility:.2%}",
            "Sharpe Ratio": f"{actual_sharpe:.2f}",
        },
    }


def optimize_portfolio(
    returns_df: pd.DataFrame,
    tickers: list,
    latest_prices: pd.Series,
    total_investment: float,
    risk_free_rate: float,
    objective: str = "max_sharpe",
    weight_bounds=(0.0, 1.0),
    target_return: float = None,
    constraint_vol: float = None,
    cvar_alpha: float = 0.05,
):
    mean_returns_annual = returns_df.mean() * 252
    cov_matrix_annual = returns_df.cov() * 252
    num_assets = len(tickers)

    def portfolio_volatility(weights):
        return np.sqrt(weights.T @ cov_matrix_annual.values @ weights)

    def portfolio_return(weights):
        return np.sum(mean_returns_annual.values * weights)

    def negative_portfolio_return(weights):
        return -portfolio_return(weights)

    def negative_sharpe_ratio(weights):
        p_return = portfolio_return(weights)
        p_volatility = portfolio_volatility(weights)
        return -(p_return - risk_free_rate) / p_volatility if p_volatility != 0 else -np.inf

    def risk_contribution_objective(weights):
        p_vol = portfolio_volatility(weights)
        risk_contributions = (weights * (cov_matrix_annual.values @ weights)) / p_vol
        return np.sum((risk_contributions - risk_contributions.mean()) ** 2)

    def portfolio_cvar(weights):
        portfolio_hist_returns = returns_df.dot(weights)
        var = np.percentile(portfolio_hist_returns, cvar_alpha * 100)
        cvar = portfolio_hist_returns[portfolio_hist_returns <= var].mean()
        return -cvar

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = Bounds(weight_bounds[0], weight_bounds[1])

    if objective == "max_sharpe":
        objective_func = negative_sharpe_ratio
    elif objective == "min_vol":
        objective_func = portfolio_volatility
    elif objective == "max_return":
        objective_func = negative_portfolio_return
    elif objective == "min_risk_for_return":
        if target_return is None:
            raise ValueError("You must provide `target_return`.")
        objective_func = portfolio_volatility
        constraints.append({"type": "ineq", "fun": lambda w: portfolio_return(w) - target_return})
    elif objective == "max_return_for_vol":
        if constraint_vol is None:
            raise ValueError("You must provide `constraint_vol`.")
        objective_func = negative_portfolio_return
        constraints.append({"type": "ineq", "fun": lambda w: constraint_vol - portfolio_volatility(w)})
    elif objective == "risk_parity":
        objective_func = risk_contribution_objective
    elif objective == "min_cvar":
        objective_func = portfolio_cvar
    else:
        raise ValueError(f"Objective '{objective}' is invalid.")

    initial_weights = np.array(num_assets * [1.0 / num_assets])

    optimization_result = minimize(
        fun=objective_func,
        x0=initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not optimization_result.success:
        raise Exception(f"Optimization failed: {optimization_result.message}")

    return format_portfolio_output(
        weights=optimization_result.x,
        total_investment=total_investment,
        latest_prices=latest_prices,
        returns_df=returns_df,
        tickers=tickers,
        risk_free_rate=risk_free_rate,
    )


def run_black_litterman(
    returns_df: pd.DataFrame,
    tickers: list,
    latest_prices: pd.Series,
    market_caps: dict,
    views: list,
    risk_free_rate: float,
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    total_investment: float = 1.0,
):
    cov_matrix = returns_df.cov() * 252
    num_assets = len(tickers)

    total_market_cap = sum(market_caps.values())
    w_mkt = np.array([market_caps[ticker] / total_market_cap for ticker in tickers])

    implied_returns = risk_aversion * cov_matrix.values @ w_mkt

    num_views = len(views)
    P = np.zeros((num_views, num_assets))
    Q = np.zeros(num_views)
    confidences = np.zeros(num_views)

    for i, view in enumerate(views):
        confidences[i] = view["confidence"]
        Q[i] = view["return"]

        if view["type"] == "absolute":
            P[i, tickers.index(view["ticker"])] = 1
        elif view["type"] == "relative":
            idx1 = tickers.index(view["tickers"][0])
            idx2 = tickers.index(view["tickers"][1])
            P[i, idx1] = 1
            P[i, idx2] = -1

    omega_diag = np.diag(P @ (tau * cov_matrix.values) @ P.T)
    omega = np.diag(omega_diag / confidences)

    tau_cov_inv = np.linalg.inv(tau * cov_matrix.values)
    omega_inv = np.linalg.inv(omega)

    posterior_returns = np.linalg.inv(tau_cov_inv + P.T @ omega_inv @ P) @ (
        tau_cov_inv @ implied_returns + P.T @ omega_inv @ Q
    )

    def negative_sharpe_ratio_bl(weights):
        p_return = np.sum(posterior_returns * weights)
        p_volatility = np.sqrt(weights.T @ cov_matrix.values @ weights)
        return -(p_return - risk_free_rate) / p_volatility if p_volatility != 0 else -np.inf

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = Bounds(0.0, 1.0)
    initial_weights = np.array(num_assets * [1.0 / num_assets])

    optimization_result = minimize(
        fun=negative_sharpe_ratio_bl,
        x0=initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not optimization_result.success:
        raise Exception(f"Black-Litterman optimization failed: {optimization_result.message}")

    comparison_df = pd.DataFrame(
        {
            "Market Implied": implied_returns,
            "Posterior (View-Adjusted)": posterior_returns,
        },
        index=tickers,
    )

    portfolio_output = format_portfolio_output(
        weights=optimization_result.x,
        total_investment=total_investment,
        latest_prices=latest_prices,
        returns_df=returns_df,
        tickers=tickers,
        risk_free_rate=risk_free_rate,
    )

    return {
        "portfolio": portfolio_output,
        "return_comparison": comparison_df,
    }