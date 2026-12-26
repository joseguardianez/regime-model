"""Default settings for the website: the four buckets of stocks, colors, the indicator
windows (same as the spreadsheet) and the warning signals. Edit these here, or change
the buckets and signals in the sidebar while the site runs."""
import lab

# ----------------------------------------------------------------------------------
# Default settings: edit these here (or change them in the sidebar while the app runs)
# ----------------------------------------------------------------------------------
DEFAULT_BUCKETS = {
    "Disinflation": ["TSLA", "PANW", "META", "AVGO", "AMZN"],   # Quad 1
    "Reflation":    ["XOM", "PWR", "PG", "CVX", "JNJ"],         # Quad 2
    "Stagflation":  ["YTRA", "INTG", "SPWH", "JILL", "DOGZ"],   # Quad 3
    "Deflation":    ["HSY", "ELA", "SMMT", "CCLD", "LNTH"],     # Quad 4
}
DEFAULT_OUTSIDE = ["QQQ", "AMD"]
DEFAULT_START = "2018-10-12"
REGIMES = list(DEFAULT_BUCKETS)        # order matters for ties (same as the IF chain in AJ)
COLORS = {"Disinflation": "#2a7de1", "Reflation": "#2ca02c",
          "Stagflation": "#d62728", "Deflation": "#7f7f7f"}

# Macro quad calendar from ETF_Bucketing.xlsm (kept in lab.py so the daily job can use it too)
QUAD_RUNS, QUAD_START = lab.QUAD_RUNS, lab.QUAD_START

# Indicator windows (same as the spreadsheet)
HV_DAYS = 5                    # D: HV-5
VRP_AVG_DAYS = 5               # G: VRP 5DMA
MACD_LONG = (12, 26, 9)        # I, J, L  (calm market)
MACD_SHORT = (6, 15, 4)        # N, O, Q  (stressed market; the sheet's O formula averages 15 days)
RSI_LONG = 21                  # W..AA    (calm market)
RSI_SHORT = 14                 # AE..AI   (stressed market)

# Warning signals. "ratio" signals warn when the ratio is lower than it was `lookback` days ago.
SIGNALS = {
    "Contango (VIX / VIX3M)": dict(
        kind="vixterm", tickers=["^VIX", "^VIX3M"],
        about="Short-term fear vs 3-month fear. Above 1 (backwardation) means traders are paying "
              "up for protection right now. Warning when the 5-day average is above 1."),
    "Lumber vs gold (WOOD / GLD)": dict(
        kind="ratio", tickers=["WOOD", "GLD"],
        about="Growth-sensitive timber vs safe-haven gold (Michael Gayed's lumber/gold idea, using "
              "ETFs). Warning when timber has lagged gold over the lookback."),
    "Credit (HYG / IEF)": dict(
        kind="ratio", tickers=["HYG", "IEF"],
        about="Junk bonds vs Treasuries. Warning when junk bonds lag, a sign investors are "
              "pulling back from risk."),
    "Copper vs gold (CPER / GLD)": dict(
        kind="ratio", tickers=["CPER", "GLD"],
        about="Industrial copper vs gold. Warning when copper lags, a sign of slowing growth."),
    "Small vs large caps (IWM / SPY)": dict(
        kind="ratio", tickers=["IWM", "SPY"],
        about="Russell 2000 vs S&P 500. Warning when small caps lag, a sign of falling risk appetite."),
    "Breadth (RSP / SPY)": dict(
        kind="ratio", tickers=["RSP", "SPY"],
        about="Equal-weight vs regular S&P 500. Warning when the average stock lags the index, "
              "meaning only a few big stocks are holding the market up."),
    "Yield curve (10y - 3m)": dict(
        kind="curve", tickers=["^TNX", "^IRX"],
        about="10-year Treasury yield minus 3-month T-bill yield. Warning when negative (inverted), "
              "a classic recession signal that tends to come months early."),
}
