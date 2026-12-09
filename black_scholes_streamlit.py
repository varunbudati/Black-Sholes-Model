import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import norm, lognorm
from scipy import optimize
import plotly.graph_objs as go

# Constants
DAYS_PER_YEAR = 365.0

class BlackScholesModel:
    def __init__(self, S, K, T, r, sigma):
        self.validate_inputs(S, K, T, r, sigma)
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    @staticmethod
    def validate_inputs(S, K, T, r, sigma):
        if S <= 0 or K <= 0:
            raise ValueError("Stock price and strike price must be positive.")
        if T <= 0:
            raise ValueError("Time to maturity must be positive.")
        if r < 0 or r > 1:
            raise ValueError("Risk-free rate should be between 0 and 1.")
        if sigma <= 0 or sigma > 1:
            raise ValueError("Volatility should be between 0 and 1.")

    def d1(self):
        return (np.log(self.S / self.K) + (self.r + self.sigma**2 / 2) * self.T) / (self.sigma * np.sqrt(self.T))

    def d2(self):
        return self.d1() - self.sigma * np.sqrt(self.T)

    def call_price(self):
        return self.S * norm.cdf(self.d1()) - self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2())

    def put_price(self):
        return self.K * np.exp(-self.r * self.T) - self.S + self.call_price()

    def call_delta(self):
        return norm.cdf(self.d1())

    def put_delta(self):
        return -norm.cdf(-self.d1())

    def gamma(self):
        return norm.pdf(self.d1()) / (self.S * self.sigma * np.sqrt(self.T))

    def vega(self):
        """Change in value for one point of volatility (20% to 21%)."""
        return 0.01 * self.S * norm.pdf(self.d1()) * np.sqrt(self.T)

    def _decay(self):
        return -(self.S * norm.pdf(self.d1()) * self.sigma) / (2 * np.sqrt(self.T))

    def call_theta(self):
        """Change in value over one calendar day."""
        annual = self._decay() - self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2())
        return annual / DAYS_PER_YEAR

    def put_theta(self):
        """Change in value over one calendar day."""
        annual = self._decay() + self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2())
        return annual / DAYS_PER_YEAR

    def call_rho(self):
        """Change in value for one point of the rate."""
        return 0.01 * self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(self.d2())

    def put_rho(self):
        """Change in value for one point of the rate."""
        return -0.01 * self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-self.d2())

    def implied_volatility(self, option_type, market_price, tol=1e-10, max_iterations=200):
        """Volatility that reproduces market_price, searched between 0.01% and 500%.

        Value rises with volatility, so a bracketing solver always converges when
        a solution exists; Newton's method from 20% could wander negative.
        Raises ValueError when the price is outside the no-arbitrage bounds.
        """
        def objective(sigma):
            self.sigma = sigma
            if option_type == 'C':
                return self.call_price() - market_price
            return self.put_price() - market_price

        return optimize.brentq(objective, 1e-4, 5.0, xtol=tol, maxiter=max_iterations)


def terminal_distribution(S, T, r, sigma):
    """Risk-neutral distribution of the stock price at maturity (lognormal)."""
    return lognorm(s=sigma * np.sqrt(T), scale=S * np.exp((r - sigma ** 2 / 2) * T))


# Streamlit app
def main():
    st.set_page_config(page_title="Black-Scholes Option's Pricing Calculator", layout="wide")
    st.markdown("""
        <style>
        .underline {
            text-decoration: underline;
            text-decoration-color: #4CAF50;
            text-decoration-thickness: 4px;
            padding-bottom: 10px;
        }
        .contact-container {
            position: fixed;
            top: 60px;
            right: 20px;
            display: flex;
            gap: 10px;
            z-index: 1000;
        }
        .contact-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 0.5em 1em;
            border-radius: 2em;
            text-decoration: none;
            font-family: 'Roboto', sans-serif;
            font-weight: 300;
            font-size: 14px;
            color: white;
            transition: all 0.2s;
            border: 2px solid transparent;
        }
        .contact-btn:hover {
            border-color: rgba(255,255,255,0.5);
        }
        .contact-btn svg {
            margin-right: 5px;
            height: 20px;
            fill: currentColor;
        }
        
        </style>
        """, unsafe_allow_html=True)

    def display_contact_buttons():
        contact_html = """
        <div class="contact-container">
            <span class="contact-label">Contact Me:</span>
            <a href="https://github.com/varunbudati" target="_blank" class="contact-btn">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg>
                GitHub
            </a>
            <a href="https://varunbudati.com/" target="_blank" class="contact-btn">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M21 13v10h-21v-19h12v2h-10v15h17v-8h2zm3-12h-10.988l4.035 4-6.977 7.07 2.828 2.828 6.977-7.07 4.125 4.172v-11z"/></svg>
                Portfolio
            </a>
            <a href="https://www.linkedin.com/in/varun-budati/" target="_blank" class="contact-btn">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14c2.762 0 5-2.239 5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11zm-1.5-12.268c-.966 0-1.75-.79-1.75-1.764s.784-1.764 1.75-1.764 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777 7 2.476v6.759z"/></svg>
                LinkedIn
            </a>
        </div>
        """
        st.markdown(contact_html, unsafe_allow_html=True)
    display_contact_buttons()
    
    st.markdown("<h1 class='bold'>Black-Scholes Option's Pricing Calculator</h1>", unsafe_allow_html=True)

    # Input parameters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        stock_price = st.number_input("Stock Price", value=100.0, min_value=0.01, step=0.01)
        strike_price = st.number_input("Strike Price", value=110.0, min_value=0.01, step=0.01)
    
    with col2:
        maturity_time = st.number_input("Time to Maturity (days)", value=30, min_value=1, step=1)
        risk_free_rate = st.number_input("Risk-free Rate (%)", value=5.0, min_value=0.0, max_value=100.0, step=0.1)
    
    with col3:
        volatility = st.number_input("Volatility (%)", value=8.0, min_value=0.1, max_value=100.0, step=0.1)

    # Convert inputs
    maturity_time = maturity_time / 365.0
    risk_free_rate = risk_free_rate / 100
    volatility = volatility / 100

    # Create BSM object
    bsm = BlackScholesModel(stock_price, strike_price, maturity_time, risk_free_rate, volatility)

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Option Prices & Greeks", "Model Visualization", "Sensitivity Analysis", "Probability Distribution"])

    with tab1:
        # Option Prices
        st.subheader("Option Prices")
        col1, col2 = st.columns(2)
        col1.metric("Call Option Price", f"${bsm.call_price():.2f}")
        col2.metric("Put Option Price", f"${bsm.put_price():.2f}")

        # Greeks
        st.subheader("Greeks")
        col1, col2, col3, col4 = st.columns(4)
        def fmt(x):
            # A value that rounds to zero has no sign: no "-0.0000".
            text = f"{x:.4f}"
            return "0.0000" if text == "-0.0000" else text

        col1.metric("Call Delta", fmt(bsm.call_delta()))
        col1.metric("Put Delta", fmt(bsm.put_delta()))
        col2.metric("Gamma", fmt(bsm.gamma()))
        col2.metric("Vega (per vol point)", fmt(bsm.vega()))
        col3.metric("Call Theta (per day)", fmt(bsm.call_theta()))
        col3.metric("Put Theta (per day)", fmt(bsm.put_theta()))
        col4.metric("Call Rho (per rate point)", fmt(bsm.call_rho()))
        col4.metric("Put Rho (per rate point)", fmt(bsm.put_rho()))

    with tab2:
        st.subheader("Black-Scholes Model Visualization")
        stock_prices = np.linspace(stock_price * 0.5, stock_price * 1.5, 100)
        call_prices = [BlackScholesModel(s, strike_price, maturity_time, risk_free_rate, volatility).call_price() for s in stock_prices]
        put_prices = [BlackScholesModel(s, strike_price, maturity_time, risk_free_rate, volatility).put_price() for s in stock_prices]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=stock_prices, y=call_prices, mode='lines', name='Call Option'))
        fig.add_trace(go.Scatter(x=stock_prices, y=put_prices, mode='lines', name='Put Option'))
        fig.update_layout(title='Option Prices vs Stock Price', xaxis_title='Stock Price', yaxis_title='Option Price')
        st.plotly_chart(fig)

    with tab3:
        st.subheader("Sensitivity Analysis")
        # One chart per parameter: stock prices and volatilities don't share an x-axis.
        volatilities = np.linspace(max(0.01, volatility * 0.5), min(1, volatility * 1.5), 50)
        vol_models = [BlackScholesModel(stock_price, strike_price, maturity_time, risk_free_rate, v) for v in volatilities]
        days = np.linspace(1, max(2, maturity_time * DAYS_PER_YEAR * 2), 50)
        day_models = [BlackScholesModel(stock_price, strike_price, d / DAYS_PER_YEAR, risk_free_rate, volatility) for d in days]

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=volatilities * 100, y=[m.call_price() for m in vol_models], mode='lines', name='Call'))
            fig.add_trace(go.Scatter(x=volatilities * 100, y=[m.put_price() for m in vol_models], mode='lines', name='Put'))
            fig.update_layout(title='Price vs Volatility', xaxis_title='Volatility (%)', yaxis_title='Option Price')
            st.plotly_chart(fig)
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=days, y=[m.call_price() for m in day_models], mode='lines', name='Call'))
            fig.add_trace(go.Scatter(x=days, y=[m.put_price() for m in day_models], mode='lines', name='Put'))
            fig.update_layout(title='Price vs Time to Maturity', xaxis_title='Days to Maturity', yaxis_title='Option Price')
            st.plotly_chart(fig)

    with tab4:
        st.subheader("Probability Distribution of Stock Price at Maturity")
        # Black-Scholes makes the price at maturity lognormal: under the
        # risk-neutral measure ln(S_T) ~ N(ln S + (r - sigma^2 / 2) T, sigma^2 T).
        dist = terminal_distribution(stock_price, maturity_time, risk_free_rate, volatility)
        prices = np.linspace(dist.ppf(0.001), dist.ppf(0.999), 200)

        col1, col2 = st.columns(2)
        col1.metric("Chance the call finishes in the money", f"{norm.cdf(bsm.d2()):.1%}")
        col2.metric("Chance the put finishes in the money", f"{norm.cdf(-bsm.d2()):.1%}")

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=prices, y=dist.pdf(prices), mode='lines', name='Density'))
            fig.add_vline(x=strike_price, line_dash='dot', annotation_text='Strike')
            fig.update_layout(title='Density', xaxis_title='Stock Price at Maturity', yaxis_title='Probability Density')
            st.plotly_chart(fig)
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=prices, y=dist.cdf(prices), mode='lines', name='Cumulative'))
            fig.add_vline(x=strike_price, line_dash='dot', annotation_text='Strike')
            fig.update_layout(title='Cumulative Probability', xaxis_title='Stock Price at Maturity', yaxis_title='P(price at maturity <= x)')
            st.plotly_chart(fig)


if __name__ == "__main__":
    main()