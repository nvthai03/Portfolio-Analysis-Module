import numpy as np
import pandas as pd
from scipy.stats import norm

from .metrics import (
    calculate_beta,
    calculate_var_cvar,
    calculate_drawdown,
    calculate_covariance_matrices,
)
from .simulation import run_monte_carlo_simulation
from .optimization import optimize_portfolio, run_black_litterman
from .charts import (
    create_pie_chart,
    create_drawdown_chart,
    create_monte_carlo_chart,
    create_mpt_chart,
    create_portfolios_comparison_chart,
)


class PortfolioModule:
    """
    Main class for portfolio risk analysis and portfolio optimization.
    """

    def __init__(
        self,
        prices_df: pd.DataFrame,
        shares: dict,
        benchmark_df: pd.DataFrame = None,
        risk_free_rate: float = 0.04,
    ):
        if prices_df.empty or not shares:
            raise ValueError("prices_df and shares must not be empty.")

        self.prices_df = prices_df
        self.shares = shares
        self.benchmark_df = benchmark_df
        self.risk_free_rate = risk_free_rate
        self.tickers = self.prices_df.columns.tolist()

        self.returns_df = self.prices_df.pct_change().dropna()
        self._calculate_initial_state()

    def _calculate_initial_state(self):
        self.latest_prices = self.prices_df.iloc[-1]
        values = {
            ticker: self.shares.get(ticker, 0) * self.latest_prices[ticker]
            for ticker in self.tickers
        }
        self.total_portfolio_value = sum(values.values())

        if self.total_portfolio_value == 0:
            raise ValueError("Total portfolio value is 0. Please re-check share quantities.")

        self.weights_dict = {
            ticker: value / self.total_portfolio_value
            for ticker, value in values.items()
        }
        self.weights_array = np.array([self.weights_dict[ticker] for ticker in self.tickers])

        self.portfolio_returns = self.returns_df.dot(self.weights_array)

        if self.benchmark_df is not None:
            self.benchmark_returns = self.benchmark_df.pct_change().dropna().squeeze()
            common_idx = self.portfolio_returns.index.intersection(self.benchmark_returns.index)
            self.portfolio_returns = self.portfolio_returns.loc[common_idx]
            self.benchmark_returns = self.benchmark_returns.loc[common_idx]

        self.annual_return = self.portfolio_returns.mean() * 252
        self.volatility = self.portfolio_returns.std() * np.sqrt(252)

        self.drawdown_series, self.max_drawdown = calculate_drawdown(self.portfolio_returns)

    def initial_analysis(self, initial_investment=None, num_sim=500, num_days=252):
        if initial_investment is None:
            initial_investment = self.total_portfolio_value

        fig_pie = create_pie_chart(self.weights_dict)
        fig_mpt = create_mpt_chart(
            returns_df=self.returns_df,
            annual_return=self.annual_return,
            volatility=self.volatility,
            risk_free_rate=self.risk_free_rate,
        )
        fig_dd = create_drawdown_chart(self.drawdown_series)

        sim_df = run_monte_carlo_simulation(
            returns_df=self.returns_df,
            weights_array=self.weights_array,
            initial_investment=initial_investment,
            num_simulations=num_sim,
            num_days=num_days,
        )

        p5 = sim_df.iloc[-1].quantile(0.05)
        p50 = sim_df.iloc[-1].quantile(0.50)
        p95 = sim_df.iloc[-1].quantile(0.95)

        fig_mc = create_monte_carlo_chart(sim_df, num_sim)

        beta = (
            calculate_beta(self.portfolio_returns, self.benchmark_returns)
            if self.benchmark_df is not None
            else "N/A"
        )
        var_1d, cvar_1d = calculate_var_cvar(self.portfolio_returns)

        return {
            "metrics": {
                "Total Portfolio Value": f"${self.total_portfolio_value:,.0f}",
                "Annual Return": f"{self.annual_return:.2%}",
                "Volatility": f"{self.volatility:.2%}",
                "Max Drawdown": f"{self.max_drawdown:.2%}",
                "1D VaR 95%": f"{var_1d:.2%}",
                "1D CVaR 95%": f"{cvar_1d:.2%}",
                "Beta": f"{beta:.2f}" if isinstance(beta, float) else beta,
            },
            "charts": {
                "pie_chart": fig_pie,
                "mpt_chart": fig_mpt,
                "drawdown_chart": fig_dd,
                "monte_carlo_chart": fig_mc,
            },
            "monte_carlo_results": {
                "Pessimistic (5%)": f"${p5:,.0f}",
                "Median (50%)": f"${p50:,.0f}",
                "Optimistic (95%)": f"${p95:,.0f}",
            },
        }

    def calculate_var_analysis(self, time_horizons_days=[1, 5, 21], confidence_level=95):
        results = []
        alpha = 1 - (confidence_level / 100)

        for t in time_horizons_days:
            returns_t = self.portfolio_returns.rolling(window=t).sum().dropna()
            hist_var = returns_t.quantile(alpha)
            hist_cvar = returns_t[returns_t <= hist_var].mean()

            mean_t = self.portfolio_returns.mean() * t
            std_t = self.portfolio_returns.std() * np.sqrt(t)
            param_var = norm.ppf(alpha, loc=mean_t, scale=std_t)
            param_cvar = mean_t - std_t * norm.pdf(norm.ppf(alpha)) / alpha

            sim_df = run_monte_carlo_simulation(
                returns_df=self.returns_df,
                weights_array=self.weights_array,
                initial_investment=1,
                num_simulations=2000,
                num_days=t,
            )
            sim_returns = sim_df.iloc[-1] - 1
            mc_var = sim_returns.quantile(alpha)
            mc_cvar = sim_returns[sim_returns <= mc_var].mean()

            results.append(
                {
                    "Time Horizon": f"{t} days",
                    "Historical VaR": hist_var,
                    "Historical CVaR": hist_cvar,
                    "Parametric VaR": param_var,
                    "Parametric CVaR": param_cvar,
                    "Monte Carlo VaR": mc_var,
                    "Monte Carlo CVaR": mc_cvar,
                }
            )

        results_df = pd.DataFrame(results).set_index("Time Horizon")
        return results_df.style.format("{:.2%}").set_caption(
            f"VaR & CVaR Analysis (Confidence Level {confidence_level}%)"
        )

    def optimal_portfolios(
        self,
        total_investment,
        objective: str = "max_sharpe",
        weight_bounds=(0.0, 1.0),
        target_return: float = None,
        constraint_vol: float = None,
        cvar_alpha: float = 0.05,
    ):
        return optimize_portfolio(
            returns_df=self.returns_df,
            tickers=self.tickers,
            latest_prices=self.latest_prices,
            total_investment=total_investment,
            risk_free_rate=self.risk_free_rate,
            objective=objective,
            weight_bounds=weight_bounds,
            target_return=target_return,
            constraint_vol=constraint_vol,
            cvar_alpha=cvar_alpha,
        )

    def portfolios_comparison(self, portfolio_dict: dict):
        return create_portfolios_comparison_chart(portfolio_dict)

    def run_black_litterman(
        self,
        market_caps: dict,
        views: list,
        tau: float = 0.05,
        risk_aversion: float = 2.5,
        total_investment: float = 1.0,
    ):
        return run_black_litterman(
            returns_df=self.returns_df,
            tickers=self.tickers,
            latest_prices=self.latest_prices,
            market_caps=market_caps,
            views=views,
            risk_free_rate=self.risk_free_rate,
            tau=tau,
            risk_aversion=risk_aversion,
            total_investment=total_investment,
        )

    def calculate_covariance_matrices(self, annualize_factor=252) -> dict:
        return calculate_covariance_matrices(
            returns_df=self.returns_df,
            annualize_factor=annualize_factor,
        )