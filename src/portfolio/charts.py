import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from .simulation import run_mpt_simulation_vectorized


def create_pie_chart(weights_dict: dict):
    weights_df = pd.DataFrame(weights_dict.items(), columns=["Ticker", "Weight"])
    fig = px.pie(
        weights_df,
        names="Ticker",
        values="Weight",
        title="🥧 Portfolio Weight Allocation",
        hole=0.3,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def create_drawdown_chart(drawdown_series: pd.Series):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown_series.index,
            y=drawdown_series,
            fill="tozeroy",
            name="Drawdown",
            line_color="red",
        )
    )
    fig.update_layout(
        title="📉 Historical Drawdown",
        yaxis_title="Drawdown",
        yaxis_tickformat=".1%",
    )
    return fig


def create_monte_carlo_chart(sim_df: pd.DataFrame, num_sim: int):
    fig = go.Figure(
        data=[
            go.Scatter(
                x=sim_df.index,
                y=sim_df[col],
                line=dict(width=1, color="lightblue"),
                showlegend=False,
            )
            for col in sim_df.columns[: min(200, num_sim)]
        ]
    )

    fig.add_trace(
        go.Scatter(
            x=sim_df.index,
            y=sim_df.quantile(0.5, axis=1),
            name="Median (P50)",
            line=dict(color="blue", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_df.index,
            y=sim_df.quantile(0.05, axis=1),
            name="Pessimistic (P5)",
            line=dict(color="red", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_df.index,
            y=sim_df.quantile(0.95, axis=1),
            name="Optimistic (P95)",
            line=dict(color="green", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"📈 Monte Carlo Simulation ({len(sim_df.index)} days)",
        yaxis_title="Portfolio Value",
    )
    return fig


def create_mpt_chart(returns_df: pd.DataFrame, annual_return: float, volatility: float, risk_free_rate: float):
    mean_returns = returns_df.mean() * 252
    cov_matrix = returns_df.cov() * 252

    mpt_results, _ = run_mpt_simulation_vectorized(
        mean_returns=mean_returns,
        cov_matrix=cov_matrix,
        num_simulations=10000,
        risk_free_rate=risk_free_rate,
    )

    max_sharpe_idx = np.argmax(mpt_results[2])
    max_sharpe_return = mpt_results[0, max_sharpe_idx]
    max_sharpe_stddev = mpt_results[1, max_sharpe_idx]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=mpt_results[1, :],
            y=mpt_results[0, :],
            mode="markers",
            marker=dict(
                color=mpt_results[2, :],
                showscale=True,
                colorscale="YlGnBu",
                colorbar=dict(title="Sharpe Ratio"),
            ),
            name="Random Portfolios",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[max_sharpe_stddev],
            y=[max_sharpe_return],
            mode="markers",
            marker=dict(color="red", size=15, symbol="star"),
            name="Max Sharpe Portfolio",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[volatility],
            y=[annual_return],
            mode="markers",
            marker=dict(color="orange", size=15, symbol="diamond"),
            name="Current Portfolio",
        )
    )

    cal_x = np.linspace(0, max_sharpe_stddev * 1.5, 100)
    cal_y = risk_free_rate + (max_sharpe_return - risk_free_rate) / max_sharpe_stddev * cal_x
    fig.add_trace(
        go.Scatter(
            x=cal_x,
            y=cal_y,
            mode="lines",
            line=dict(color="purple", width=2, dash="dash"),
            name="Capital Allocation Line (CAL)",
        )
    )

    fig.update_layout(
        title="📊 Modern Portfolio Theory (MPT)",
        xaxis_title="Volatility (Risk)",
        yaxis_title="Expected Return",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_portfolios_comparison_chart(portfolio_dict: dict):
    categories, returns, vols, sharpes = [], [], [], []

    for name, port_data in portfolio_dict.items():
        metrics = port_data["metrics"]
        categories.append(name)
        returns.append(float(metrics["Annual Return"].strip("%")) / 100)
        vols.append(float(metrics["Volatility"].strip("%")) / 100)
        sharpes.append(float(metrics["Sharpe Ratio"]))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=categories,
            y=returns,
            name="📈 Annual Return",
            marker_color="#00CC96",
            text=[f"{r:.2%}" for r in returns],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            x=categories,
            y=vols,
            name="📉 Volatility",
            marker_color="#EF553B",
            text=[f"{v:.2%}" for v in vols],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            x=categories,
            y=sharpes,
            name="📊 Sharpe Ratio",
            marker_color="#636EFA",
            text=[f"{s:.2f}" for s in sharpes],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="📊 Optimized Portfolio Comparison",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig