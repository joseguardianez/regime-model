# Bottoms-Up Regime Segmentation

**Live website: https://jose-regime-model.streamlit.app**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jose-regime-model.streamlit.app)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joseguardianez/regime-model/blob/main/colab_quickstart.ipynb)
[![Tests](https://github.com/joseguardianez/regime-model/actions/workflows/tests.yml/badge.svg)](https://github.com/joseguardianez/regime-model/actions/workflows/tests.yml)

This project estimates which economic regime the market is pricing in, from the bottom up. Twenty stocks vote every trading day, five for each regime: Disinflation, Reflation, Stagflation and Deflation. Whichever regime has the most stocks giving buy signals is the regime the market is currently rewarding. The model started as a Google Sheets project for SJSUs ECON 139 Fall 2026 class (Mid-Term 3: Bottoms-Up Regime Segmentation). It was then rebuilt in Python and published as an interactive website that updates itself with new market data.

---

## How to use the website (step by step)

1. **Open the link.** Go to **https://jose-regime-model.streamlit.app** in any browser, on a computer or a phone. You don't need an account.
2. **Wake it up if it's asleep.** Free Streamlit apps go to sleep after 12 hours with no visitors. If you see *"This app has gone to sleep due to inactivity"*, click **"Yes, get this app back up!"** and wait about a minute while it starts. Anyone can do this, not just the owner.
3. **Start on Start here.** The first tab shows today's regime, what the model does, what the testing found (including what didn't work), the live paper-trading record and every regime change since the daily job started saving its call, each graded on whether the called group's stocks did best while it stood. The site reads prices the daily job saved after the last market close, so it opens in a few seconds. If that file is missing or out of date, it downloads from Yahoo Finance instead, which takes 20–30 seconds.
4. **Read the current regime.** Click **Regime model**. The top row shows the **Current regime** and each regime's score from 0 to 1. A score is the share of that regime's stocks voting buy, averaged over 19 days. The small green or red number shows how much it changed over the past week.
5. **Explore the main chart.**
   - Hover over any date to see all four regime scores and the outside asset's price.
   - Drag the slider under the chart, or click and drag on the chart, to zoom into a period such as the COVID crash in 2020. Double-click to zoom back out.
   - Click a name in the legend to hide or show that line.
   - Use **Compare against** to switch the outside asset. Pick one from the list (QQQ, AMD) or type **any ticker**: a stock, an ETF, an index like `^GSPC`, or crypto like `BTC-USD`. A ticker you type is added to your list so you can switch back to it.
6. **Check the Regime Winner chart.** It shows which regime was on top each day, numbered 1 to 4. Use **Overlay Cboe options flows** to draw the class Tactical Z-score of COR1M, PUTY or any other Cboe index on top of it. If the COR1M early warning is on, a yellow box at the top of the page says so.
7. **Look at the lag test.** It shows how many trading days the regime score trails the outside asset. The blue bar marks the best match.
8. **See today's votes.** The **Votes on …** table lists every stock and whether it's voting BUY or SELL on the latest day. Click any stock (here, in the **Add tickers** tables, or the link under **Compare against**) to open its Yahoo Finance page.
9. **Change the settings (optional).** Open the sidebar to edit the settings. On a phone, tap the **>>** arrow at the top left.
   - **Start date:** how far back to go.
   - **Smoothing (days):** 19 matches the spreadsheet. Smaller numbers react faster but jump around more.
   - **Buckets:** type tickers separated by commas to try different stocks in each regime.
   - **Outside assets:** your saved list of tickers to compare against. Tickers you type into **Compare against** or **Test against** are added here automatically.
   - **Refresh data:** downloads the newest prices right away.

   These changes are just for you. Your buckets and outside assets are saved in the page link, so they stay when you reload. Bookmark the link to keep them.
10. **Download the data (optional).** Click **Download CSV** at the bottom for every date's votes, scores and Regime Winner. Open **All data** to browse it on the page.
11. **Run the model on your own stocks.** Click **My portfolio**, type what you own (one line each: account, ticker, shares), and the site shows which regime each stock likes and what the model's tools would have done with each account (details below).
12. **Check the Warning signals tab.** Click **Warning signals** at the top of the page to see market indicators that may move before stocks do, plus the Cboe options signals and the COR1M early warning (details below).
13. **Look at the economy.** Click **Macro** to compare the economy's quad with your stock vote, build your own GDP from FRED series, and see the class 137A Monte Carlo forecast of the next 3 years of quads (details below).
14. **Add your own tickers.** Click **Add tickers**, type one or more symbols, and click **Rank tickers**. The site ranks each one the same way the getETF macro does and puts it in the bucket where it ranks first (details below).
15. **Backtest it.** Click **Backtest** to see whether the model picks the right quad and whether trading on it would have beaten just holding (details below).
16. **Explore the Lab.** Click **Backtest**, then **Lab**, for options expiration dates, dealer gamma, a quad from real GDP and CPI data, an optimizer that tests 120+ improved versions of the model, a machine-learning version, and the nightly ML model trained on every signal (details below).
17. **Check the options levels.** Click **Warning signals**, then **Options levels**, for dealer gamma by strike, the gamma flip, call and put walls, a 3D gamma surface, volatility smile and surface, VIX gamma, volume-profile levels and this morning's pre-market plan (details below).
18. **Follow the paper trades.** Click **Tracker** to see how four locked portfolios have done since Nov 30, 2026, what they hold now, and today's readings (details below).

Only the tab you're on runs, so the site responds quickly, and the address bar remembers the tab (for example `https://jose-regime-model.streamlit.app/?tab=Backtest&bt=Lab`), so you can bookmark any tab. Old links to `?tab=Lab` and `?tab=Options` still open those pages.

---

## My portfolio tab

Runs the model on **your** holdings instead of its 20 stocks. Your holdings are kept only in the page link (the `pf=` part of the address), never on the server or in this repo. Bookmark the link to keep them, and share the plain site address if you don't want anyone to see them.

1. **Type your holdings**, one per line: `Main VOO 5.2` (account, ticker, shares). Add `@151.22` for your average cost to see gain or loss, `Main CASH 2314.79` for cash, or `Roth QQQ $900` for a dollar amount. Account names can be anything.
2. **Your accounts now.** Each account is priced separately at the latest Yahoo quote (after-hours included), with each holding's best regime from the getETF method. A bar chart shows how each account splits across the four regime buckets next to the model's own 25% each.
3. **Which regime each stock likes.** Each stock's yearly return on days in each regime of the 20-stock vote, with today's regime marked.
4. **What the model's tools say today**, account by account:
   - **Volatility sizing** (the setup the ML lab picked): a linear model forecasts the mix's swings over the next month and invests 15% ÷ that forecast, never more than 100%.
   - **Regime filter:** In when the mix has beaten T-bills on past days in today's regime.
   - **ML timing:** logistic regression on the VIX, VIX/VIX3M, the mix's momentum and swings and the regime; half invested when it gives less than even odds of beating T-bills over the next month.
   - **Regime-picked stocks:** the top half of the account's stocks by their average return so far in today's regime.
   - The market-wide **crash gauge** from Lab section 6.
5. **Backtest.** Pick an account to see what each tool would have done with today's weights held back in time, next to QQQ, SPY and the model's own pick. Every model is retrained each January on earlier data only, trades happen the day after each signal, and uninvested money earns T-bills. A stock that started trading inside the test only counts from then.

---

## Add tickers tab

1. Type ticker symbols, separated by commas or spaces (up to 100 at once), for example `NVDA, KO, NEM`.
2. Click **Rank tickers**. For each stock, the site downloads daily prices since Jan 3, 2005 (or since it started trading) and averages its daily return in each macro quad, using the same quad calendar and method as `ETF_Bucketing.xlsm`. The table shows the rank order, the average daily return in each quad, and the bucket where it ranks first.
3. Choose which tickers to keep and click **Add … ticker(s) to the model**. Each one goes into its best bucket, and it's removed from any other bucket it was in.

Your buckets are saved in the page link, so they stay when you reload. Bookmark or share that link to keep them. To remove a ticker, delete it from its box in the sidebar. **Reset buckets to defaults** in the sidebar undoes all changes.

---

## Backtest tab

Checks whether the model works, using only information that was available at the time: a signal at one day's close is traded at the close one or more days later (**Trade delay**), and every strategy is tested over the same dates.

**1. Strategy results.** Compared over the same period:

| Strategy | What it does |
|---|---|
| Buy & hold | Hold the asset you pick (QQQ by default, or type any ticker) the whole time |
| Regime strategy | Hold the asset only while the Regime Winner is one of the regimes you pick (Disinflation + Reflation by default); cash otherwise |
| Opposite of regime strategy | Hold it during the other regimes |
| Cash at N+ warnings | Go to cash when N or more warning signals are flashing |
| Winning bucket's stocks | Hold the 5 stocks of whichever regime is winning, at equal weight |
| Losing bucket's stocks | Hold the 5 stocks of the lowest-scoring regime |
| All bucket stocks | Hold all 20 stocks at equal weight, the fair comparison for the two bucket strategies |

Each one shows total return, return per year, volatility, Sharpe ratio (return above cash per unit of risk), worst drop, time invested and trades per year, plus charts of growth and drawdowns. Cash earns the 3-month T-bill rate unless you turn that off, and every trade pays the cost you set.

**2. Does it pick the right quad?** How often the Regime Winner matches the macro quad calendar from `ETF_Bucketing.xlsm`, compared with pure chance, broken down by quad and by year, and whether the model's calls tend to come before or after the calendar.

**3. Is it robust, or just luck?**
- The regime strategy with every combination of smoothing (5 to 40 days) and trade delay (1 to 5 days). A real edge holds up across most of them.
- Every combination of regimes to be invested in (15 of them), sorted by Sharpe.
- Year-by-year returns.
- A luck test: the strategy's timing shifted to 1,000 random dates. Real skill should beat at least 95% of the random versions.

**What the numbers leave out:** the 20 stocks were chosen with getETF using data through 2026, which includes the backtest years, so the bucket strategies have a head start they wouldn't have had in real time. The quad calendar is known with hindsight, and testing many versions makes the best one look better than it will be. **Download backtest CSV** saves every strategy's daily returns.

---

## Lab (inside the Backtest tab)

Research aimed at making the model better. The code is in `lab.py`.

**1. Options expirations.** The next expiration dates and how QQQ has behaved around them since 2005:
- Monthly stock and index options expire on the third Friday, or the business day before if that Friday is a market holiday.
- Quad witching is the March, June, September and December expiration.
- VIX options and futures expire on the Wednesday 30 days before the third Friday of the next month. If that Wednesday or that Friday is a holiday, they expire the business day before the Wednesday.

**2. Dealer gamma (GEX) and DIX.** Daily data from [SqueezeMetrics](https://squeezemetrics.com/monitor/dix) since May 2011. GEX estimates how much options dealers have to buy or sell when the S&P 500 moves 1%. When it's positive, dealers trade against moves, which tends to calm the market. When it's negative, they trade with moves, which tends to make swings bigger. DIX is the share of dark-pool volume that is buying. The tab shows today's levels and what QQQ did over the next 20 trading days at each gamma level.

**3. The quad from real economic data.** Real GDP (FRED series `GDPC1`) and CPI (`CPIAUCSL`): growth or inflation is "speeding up" when its year-over-year rate is higher than the previous reading. Each figure only counts from roughly when it was published (GDP about a month after the quarter ends, CPI about two weeks after the month ends). The tab compares this quad with the ETF_Bucketing calendar and with your stock model.

**4. Optimizer.** Click **Run the optimizer** (about a minute the first time). It tests version 2 of the model:
- **Bucket sources:** your 20 stocks; sector ETFs (Disinflation: XLK, XLY, SMH, IWF; Reflation: XLE, XLB, XLI, XLF; Stagflation: GLD, XLU, TIP, DBC; Deflation: TLT, XLP, XLV, UUP); or **walk-forward picks**, where every January getETF re-ranks your stocks and the ETFs using only the previous 5 years and keeps the 5 names that fit each quad best.
- **Scoring:** the original BUY/SELL votes; **relative strength** (each bucket's 10, 20, 40 or 60-day return minus the average of all four buckets); or the GDP/CPI quad.
- **Smoothing** of 1, 5, 10 or 20 days, holding the top 1 or top 2 buckets.
- **Extra filters:** half invested when gamma was negative; half invested the week after monthly expiration; half invested when the GDP/CPI quad isn't one of the buckets held; **volatility targeting** (invest 15% ÷ the portfolio's annualized volatility over the past 20 days, never more than 100%); half invested when the CBOE SKEW index (the price of crash protection) is in the top 20% of its past year (**Skew cut**); half invested when 9-day VIX is above 30-day VIX, meaning short-term options are priced for trouble (**Stress cut**); fully invested when VIX is above VIX3M; half invested when Cboe's 1-month implied correlation is spiking, meaning COR1M's class Z-score 10'd is above 5 (**Correlation cut**, about 6% of days since 2006). The machine-learning model also gets 9-day vs 30-day VIX, VVIX (the volatility of VIX) and SKEW as inputs.

The best version is chosen using **2010-2018 only** and then graded on **2019 onward**, years it never saw. By default the winner can only come from the sector ETFs or the walk-forward picks: your 20 stocks were chosen with data that includes the test years, so they're shown for comparison but can't win unless you switch **Pick the winner from** to include them. If FRED can't be reached from the server, the GDP/CPI quad uses the saved copy in `macro_data.csv`. The tab shows that version against buy & hold QQQ and SPY and holding all 4 buckets equally, all 120+ versions with their before and after results, how well the 2010-2018 ranking predicted the 2019+ ranking, a luck test, this year's walk-forward buckets, and **today's pick**: which buckets and tickers the optimized model holds now and how much is invested. It also tests **the simple version**, holding all four buckets equally, with and without the gamma cut and volatility targeting. Nothing there is chosen by the optimizer, so its 2019+ numbers aren't inflated by picking the best of many.

**5. Machine-learning version.** Click **Train and test the model** (about a minute the first time). A gradient-boosting model from scikit-learn predicts which bucket will beat the other three over the next 21 trading days. It uses only what was known each day: relative strength over 10, 20 and 60 days, 20-day volatility, the share of BUY votes, VIX vs VIX3M, dealer gamma (from the day before) and the GDP/CPI quad. It's walk-forward: every January it's retrained on earlier years only, leaving a one-month gap so no answer leaks into training, then it holds the 2 buckets it likes best (5-day average of its predictions) for that year. It runs on the walk-forward buckets and on the sector ETFs, never on your current 20 stocks, so there's no hindsight. The tab shows its results for 2013-2018 and 2019+ against holding all four buckets and QQQ, a luck test, and how well its predictions lined up with what happened each year.

**6. ML everything (retrained every night).** `ml_lab.py` puts every signal on the site into one daily table (each bucket's momentum, volatility and BUY/SELL votes, your 20-stock regime vote, the VIX family, dealer gamma, both macro quads, all 13 Cboe indexes, the credit and growth ratios, the yield curve and the expiration calendar) and learns three things from it, walk-forward from 2013:

- **Which buckets:** boosted trees and a linear model rank the 4 buckets on next month's return vs the others (top 2, or a 40/30/20/10 tilt).
- **How much to invest:** boosted trees forecast whether the buckets beat T-bills next month; a linear model forecasts next month's volatility, and investing 15% ÷ that forecast (at most 100%) is a volatility target.
- **Crash gauge:** the chance QQQ is down 5% or more at some point in the next 21 trading days.

Each January the tree models tune themselves on the two years before (three model sizes, then they leave out any group of inputs that made those years worse). Every bucket choice is combined with every sizing choice (16 setups), plus a version that each month switches to whichever setup did best over the past 2 years. Each input group's value is measured by scrambling it on the years the model never saw.

What came out (Dec 27, 2026 run, 2015 onward):

| | Sharpe | Worst drop |
|---|---|---|
| All 4 buckets, sized by the volatility forecast (the **ML model** the site uses) | 0.93 | −20% |
| All 4 buckets equally, always invested | 0.90 | −30% |
| Buy & hold QQQ | 0.76 | −35% |
| Self-picking (best setup of the last 2 years; the tree models vary between runs) | 0.77–0.82 | −23% |
| Lab's optimized pick (Tracker rules; 2019+ only: 0.44) | 0.68 | −26% |

Self-picking used to score 0.45–0.59 with drops of 40–44%. It improved after the Dec 25 fix that stopped counting stocks as SELL before they started trading (see Notes); the other rows didn't change.

**How sure can we be?** `validation.py` reruns the comparison on 2,000 alternative histories built from random one-month blocks of the real days since 2015, with every strategy on the same days:
- **The Sharpe gain from volatility sizing is noise.** 0.93 vs 0.90: the gap's 95% range runs from −0.10 to +0.16, and sizing came out ahead in only 57% of the alternative histories.
- **The smaller worst drop mostly holds up, but rests on one crash.** Sizing had the smaller worst drop (20% vs 30%) in 85% of the alternative histories. In the real history the whole gap is Feb–Mar 2020; in 2018 and 2022 the two fell about the same (−19% vs −18%, −17% vs −17%).
- **The machine learning isn't what does it.** A plain rule using only the last 20 days' volatility scored a Sharpe of 0.91 with a worst drop of 18%.
- **Trying many setups flatters the best one.** With 16 setups tried, luck alone would put the best about 0.12 Sharpe ahead of equal weight; the best was 0.03 ahead.

Rotating between buckets with either model did worse than holding all 4, and timing with return forecasts didn't help; what held up was sizing by forecast volatility. The inputs that helped most were market trend (QQQ and the buckets' own recent returns and distance from their highs), VIX term structure and the credit and growth ratios. Your 20-stock regime vote, bucket momentum, the OECD quad, options expiration and the Cboe strategy indexes added nothing. The crash gauge (logistic regression on VIX, VIX/VIX3M, credit, QQQ's distance from its high, QQQ volatility, the correlation composite and VVIX) scores 0.61 (0.5 = coin flip), about the same as VIX alone; the boosted trees on every input scored 0.55. The setup was chosen after seeing these years, so `ml_live.csv`, which records what the model says each night, is the clean test from here on.

## Options levels (inside the Warning signals tab)

Built from **free Yahoo Finance option chains** (every expiration in the next 45 days). Pick SPY, QQQ, the S&P 500 index (^SPX), the Nasdaq 100 (^NDX), IWM, VIX, or type any ticker with listed options, and choose which expirations to count (all, the nearest only, this week, this month).

**How dealer gamma works.** Options dealers hedge to stay neutral. With **positive gamma** they sell rallies and buy dips, which dampens moves; with **negative gamma** they do the opposite, which amplifies moves. Gamma exposure per strike is

$$\text{GEX} = \Gamma \times \text{open interest} \times 100 \times S^2 \times 1\%$$

counted positive for calls and negative for puts (the usual public assumption that customers buy puts and sell calls; real dealer positions aren't public).

**Real vs estimated.** Prices, open interest, volume, implied volatility, the call and put walls and the volume-profile levels are real market data. Anything built on dealer gamma (gamma at the current price, the gamma flip, the 3D gamma surface, the gamma heatmaps) is an estimate and is labeled that way on the site, because nobody publishes which side of each trade dealers are on; paid tools estimate it too. Gamma comes from the Black-76 model using each expiration's forward price from put-call parity and a smoothed implied volatility from bid/ask prices.

1. **Key levels and plan:** price, whether dealer gamma is positive or negative here, the **gamma flip** (where total gamma crosses zero), the **call wall** above and **put wall** below (the strikes with the most call and put contracts open), the one-day expected move from option prices, and a plain-English list of levels to watch, including VIX's most negative gamma strike and upcoming expirations. A chart of the last two sessions' 5-minute bars shows these levels plus the previous session's volume profile (**value area high and low**, where 70% of volume traded, and the **point of control**, the busiest price). Order flow (footprint charts) needs paid tick data, so it isn't included.
2. **Open interest and gamma by strike:** open interest, today's volume or dealer gamma per strike, calls and puts split or netted, and the strikes with the most open interest.
3. **Gamma profile and 3D gamma surface:** total dealer gamma if price moved, and how that changes over the next 10 days as expirations roll off.
4. **Heatmap:** dealer gamma by strike and expiration.
5. **Implied volatility:** the smile for chosen expirations, the term structure with put skew (25-delta put minus call volatility), and a 3D volatility surface.
6. **VIX options gamma:** by strike and a strike-by-expiration heatmap (VIX options are priced off VIX futures, so forwards come from put-call parity).
7. **History:** the levels saved by the daily job each morning, so they can be studied over time.

Limits: Yahoo quotes can be delayed, open interest updates once a day, and there's no free history of option chains, so these levels can't be backtested until the daily job has saved months of them.

## Tracker tab

**Paper trading.** On Nov 30, 2026 four portfolios were locked, each starting with $10,000 at that day's close. Their rules never change, so this is the one test nothing can be fitted to:

| Portfolio | Rules |
|---|---|
| Four buckets, equal weight | All 4 walk-forward buckets at 25% each |
| Four buckets + gamma cut | Same, but half in cash the day after dealer gamma is negative |
| Four buckets + vol target | Same, but invest less when it has been swinging more than 15% a year |
| Lab's optimized pick | Walk-forward buckets, 60-day relative strength, 10-day smoothing, top 2 buckets, plus Macro check and Fear buy |

Buy & hold QQQ and SPY are tracked next to them. Trades happen the day after each signal and pay 5 basis points; cash earns the T-bill rate. The tab shows the growth of $10,000, each portfolio's return and worst drop, what each one holds now, and the latest readings (regime, dealer gamma, VIX vs VIX3M, GDP/CPI quad and upcoming expirations).

**The pre-market plan.** Every weekday at 13:15 UTC (8:15 am New York time in winter, 9:15 in summer), the job downloads the option chains for SPY, QQQ, SPX and VIX, works out the levels above, saves them to `levels_history.csv` and `gex_history.csv`, shows them at the top of Options levels, and posts them as a comment on the **Daily pre-market plan** issue, so GitHub emails them to you. To run it now: **Actions → Daily update → Run workflow**, then pick **plan**.

**The daily job.** Every weekday at 22:30 UTC (5:30 pm New York time in winter, 6:30 pm in summer), GitHub Actions first runs `data_sources.py`, which saves the latest Cboe indexes (`cboe_data.csv`), OECD leading indicators (`oecd_data.csv`) and FRED series (`fred_extra.csv`; FRED rarely answers GitHub's servers, so jobs and CPI then come from the BLS and the other series keep their saved copy). Then it runs `daily.py` (set up in `.github/workflows/daily.yml`), which refreshes `macro_data.csv` (from FRED, or straight from the BEA and BLS when FRED doesn't answer, which often happens from cloud servers), updates `tracker.csv` and `status.json`, adds the day's call to `regime_log.csv`, and saves them to this repo, which updates the website. To run it right away, open the repo's **Actions** tab, click **Daily update**, then **Run workflow** (pick **data** to only refresh the Cboe, OECD and FRED files).

**Alerts.** The job opens a GitHub issue labeled `alert` when:
- the Regime Winner flips;
- dealer gamma turns negative or positive;
- VIX's 5-day average crosses above or below VIX3M;
- the GDP/CPI quad or the Lab's optimized pick changes;
- the COR1M early warning turns on or off (see Warning signals);
- an options or VIX expiration is 1 or 2 business days away.

GitHub emails you about new issues in your repo. To get them on your phone, install the GitHub app and turn on notifications. Older alerts are closed automatically when a new one opens. If you don't get emails, open the repo, click **Watch → All Activity**, and check that email is turned on in [your notification settings](https://github.com/settings/notifications).

---

## Warning signals tab

The regime model reacts to price, so it trails the market by about a week. This tab tests indicators that are often said to move *first*. Each one is turned into a simple risk-off **warning (1)** or **all clear (0)**:

| Signal | Calculation | Warning when |
|---|---|---|
| Contango | VIX / VIX3M | 5-day average above 1 (backwardation) |
| Lumber vs gold | WOOD / GLD | Ratio lower than it was 65 trading days ago |
| Credit | HYG / IEF | Ratio lower than it was 65 trading days ago |
| Copper vs gold | CPER / GLD | Ratio lower than it was 65 trading days ago |
| Small vs large caps | IWM / SPY | Ratio lower than it was 65 trading days ago |
| Breadth | RSP / SPY | Ratio lower than it was 65 trading days ago |
| Yield curve | 10-year yield − 3-month yield | Below 0 (inverted) |

What the tab shows:
- **Signals warning today:** how many signals flag risk-off right now, plus an overall read of Risk-on, Mixed or Risk-off.
- **Signal scorecard:** each signal's latest value and status, whether it **leads or lags** the asset you pick in **Test against** (QQQ by default, or type any ticker), its correlation with the *next* 20 days, and that asset's average next-20-day return after a warning compared with all other days. The regime model is included as a baseline.
- **Combined warning score:** the number of signals warning each day, charted against the chosen asset, with a table of what it did next at each score.
- **Look at one signal:** a chart of any single signal with its warning days marked, plus its lead/lag profile.

In the sidebar you can change the ratio lookback (65 days is about 13 weeks) and choose which signals to include. The scorecard shows how each one has actually done, so you can see which ones lead and which ones only move with the market.

### Options signals (Cboe)

Below the signals above, the tab pulls Cboe's daily index files (saved in `cboe_data.csv` and refreshed every weekday) and runs each one through the two flows from the class **Tactical** tab:

| Flow | Calculation (21-day window) |
|---|---|
| RSI 10'd | (RSI − 50) / 5, where RSI = 100 − 100 / (1 + average gain / average loss). If there were no losses in the window, yesterday's ratio is kept. |
| Z-Score (5DMA) 10'd | 5-day average of (close − 21-day average) / 21-day standard deviation, × 3 |

| Index | What it is | Measured direction vs QQQ (daily changes, Oct 2018 – Nov 2026) |
|---|---|---|
| COR1M, COR3M, COR10D, COR30D, COR70D, COR90D | Implied correlation: how much traders expect big S&P 500 stocks to move together | against (−0.30 to −0.61) |
| LTV | Left-tail volatility: the price of crash protection | against (−0.54) |
| PUTY, PUT | Selling S&P 500 puts weekly / monthly | with (+0.75, +0.82) |
| PPUT, BXM, RXM | Protective put, covered call, risk reversal | with (+0.82 to +0.85) |
| CNDR | Iron condor | with (+0.26) |

The site measures the direction itself each time, so the labels update if the relationship changes.

- **Early warning:** on when COR1M's Z-score 10'd turns positive (you can raise the bar with the slider) while the stock vote still says quad 1 or 2. The box shows how often it fired, what the asset did over the next 20 days, and how often the stock vote reached quad 3 or 4 within 30 trading days, against the normal rate. With the class rule (above 0) it's on about a third of the time, and since 2018 what followed was about the same as any other day (QQQ +1.3% vs +1.5% over the next 20 days; quad 3 or 4 within 30 days 51% vs 50%).
- **The flows, over the regime model:** the chosen flows on one chart with the Regime Winner shaded behind them and the asset on the right axis.
- **Correlation composite:** Dr. N's idea of one score from all six implied-correlation indexes: each one's RSI 10'd and Z-score 10'd averaged together and capped at −10 and +10. Above 0 = stocks expected to move together more than usual.
- **Scorecard:** each index's direction, latest flow, risk-on or risk-off reading, lead/lag, what the asset did next when it read risk-off vs risk-on, sign flips per year, and its average level in each regime.

## Macro tab

1. **Top-down vs bottom-up.** The economy's quad next to your 20-stock vote, from either the class 137A method (OECD GDP+ and CPI, monthly, each month counted from the middle of the next month) or the Lab's real GDP and CPI. It shows today's two quads, the share of days they agree, a table of how often each pair happened, and what the asset you pick did over the next 20 days when both said growth, both said slowdown, or they disagreed.
2. **Build your own GDP.** A mix of monthly FRED series: building permits (PERMIT), payrolls (PAYEMS), manufacturers' new orders (AMTMNO), Case-Shiller home prices (CSUSHPISA) and the olive oil price (POLVOILUSDM). Each one becomes an index starting at 1 that moves by its own monthly % change, and the mix is their average. Add any other FRED ID. The tab compares the mix's growth with real GDP's and can feed it into the forecast.
3. **Quad forecast (Monte Carlo).** The method from `guardian_joseQUADS_USA.xlsx`:
   - GDP+ = average of the OECD's CLI, BCI and CCI; CPI = inflation over the past 12 months (FRED CPIAUCSL).
   - A month's quad: growth and inflation up or down from the month before.
   - Each future month = a trend-plus-67-month-cycle forecast (Excel's FORECAST.ETS; here the same kind of Holt-Winters model) built on everything before it, times a Brownian factor: $e^{\mu + (\sigma/3) Z}$ for CLI, BCI and CCI, and $\frac{e^{\mu + (\sigma/6) Z} - 1}{12} + 1$ for CPI, where $\mu$ = average monthly log change − variance / 2 and $Z$ is a standard normal draw (one per series per run, as in the sheet).
   - 1,000 runs (you can change it) for 36 months; the chart shows the share of runs in each quad by month, after the last 24 months of actual quads.

   On the real data, the drift and spread match the class sheet (CPI: −0.035 and 0.048). October 2025 CPI was never published (government shutdown), so that month's inflation is filled in halfway between its neighbors, and the tab says so.

---

## How the model works

### 1. Bucketing the stocks
Each stock was placed with the **getETF / PerformanceRank** macro in `ETF_Bucketing.xlsm`. The macro labels every trading day since Jan 3, 2005 with that month's macro quad and averages the stock's daily return within each quad. Stocks listed after 2005 use their history from the listing date. A stock goes in the quad where its average return is highest. All 20 stocks rank first in their assigned quad.

| Regime (Quad) | Growth / Inflation | Stocks |
|---|---|---|
| Disinflation (Q1) | Growth up, inflation down | TSLA, PANW, META, AVGO, AMZN |
| Reflation (Q2) | Growth up, inflation up | XOM, PWR, PG, CVX, JNJ |
| Stagflation (Q3) | Growth down, inflation up | YTRA, INTG, SPWH, JILL, DOGZ |
| Deflation (Q4) | Growth down, inflation down | HSY, ELA, SMMT, CCLD, LNTH |

Most of the Quad 3 and Quad 4 names came from screening hundreds of consumer discretionary and healthcare stocks listed before Oct 12, 2018, so every stock has the full history the model needs.

### 2. Each stock's daily buy/sell vote
1. **Volatility risk premium:** VIX minus the stock's 5-day realized volatility, averaged over 5 days.
2. **Calm vs. stressed:** if that premium is positive, the market is calm and the model uses the slower rules: MACD 12/26/9 and a 21-day RSI. If it's negative, the market is stressed and the model uses the faster rules: MACD 6/15/4 and a 14-day RSI.
3. **Vote:** a stock votes **BUY (1)** only when its MACD signal is above zero *and* its RSI is above 50. Otherwise it votes **SELL (0)**.

### 3. From votes to a regime
- **Raw score:** the share of a regime's stocks voting buy that day.
- **Regime score:** the raw score averaged over the last 19 days.
- **Regime Winner:** the regime with the highest score. Ties go to the earlier regime, Q1 before Q2 and so on, the same as the spreadsheet.

---

## Findings
These results come from the spreadsheet version, Oct 12, 2018 – Nov 6, 2026.

- **The model lags the market.** Against QQQ, the regime scores match QQQ's return from about **7 trading days earlier** best (correlation 0.80, versus 0.60 for the same day). Against AMD the lag is about 8 trading days. The lag comes from the method itself: MACD and RSI are built from past prices, and the 19-day average slows changes further.
- **Early warning before COVID.** The model switched to Deflation on **Feb 12, 2020**, four trading days before QQQ peaked on Feb 19, and stayed there through the crash.
- **Late in 2025.** During the April 2025 tariff selloff, the model only switched to Deflation on **Apr 22**, after QQQ had already bottomed on Apr 8.
- **Stagflation as a rebound signal.** After the 18 times Stagflation took the lead, QQQ rose an average of **4.3%** over the next 20 trading days, compared with 1.7% normally.
- **Markets, not macro data.** The Regime Winner matches the official macro quads on only about 25% of days. The model reflects what the market is pricing in more than it forecasts the next quad.

### Ideas to improve it
- Compare each stock's vote to its own normal buy rate, because Disinflation stocks vote buy more often (about 52% of days versus 39% for Stagflation).
- Shorten the 19-day average, or use an exponential average, to cut the lag.
- Re-run getETF every year on a rolling 5-year window (now in the Lab as walk-forward picks).
- Add more stocks or sector ETFs to each bucket so no single stock can swing a regime.
- Add macro data such as CPI and the yield curve, and backtest a trading rule (now in the Lab and the Backtest tab).

---

## Files in this repo

| File | What it is |
|---|---|
| `streamlit_app.py` | The website. Streamlit runs this file: it builds the sidebar, loads the prices and regimes every tab shares, and calls each tab's file. |
| `app_settings.py` | Default settings: the four buckets of stocks, colors, indicator windows and the warning signals. |
| `app_calc.py` | The math: stock votes and regimes, warning signals and their lead/lag test, backtest helpers. No Streamlit, so the tests can check it directly. |
| `app_data.py` | Loading prices (saved file first, then Yahoo), the Lab's inputs and runs, and the ticker ranking, cached so the site stays fast. |
| `app_ui.py` | Small page pieces: number formats, Yahoo Finance links, reading typed tickers, the bucket buttons, tables that keep their first column in view. |
| `model_tab.py` / `signals_tab.py` / `add_tab.py` / `backtest_tab.py` / `lab_tab.py` / `tracker_tab.py` | The Regime model, Signals, Add tickers, Backtest, Lab and Tracker tabs. |
| `start_tab.py` | The Start here tab: today's regime, what the testing found, the live record and the log of regime changes. |
| `price_cache.py` / `site_cache.py` / `build_cache.py` | Saved prices so the site loads fast: the daily job builds one file of prices since 2005 and uploads it to the repo's `data-cache` release; the site reads it and falls back to Yahoo if it's missing or old. |
| `lab.py` | The Lab tab's research: expiration calendar, gamma, GDP/CPI quad, version 2 of the model and the optimizer. |
| `macro_data.csv` | Real GDP and CPI, refreshed by the daily job every evening. The site reads this copy and only asks FRED when it's out of date, since FRED often doesn't answer cloud servers. |
| `cboe.py` / `cboe_tab.py` | Cboe options signals: the class Tactical flows, the correlation composite, the early warning, and their part of the Warning signals tab. |
| `macro_lab.py` / `macro_tab.py` | The Macro tab: class 137A quads, the build-your-own-GDP mix, the Monte Carlo forecast and the top-down vs bottom-up comparison. |
| `portfolio_tab.py` | The My portfolio tab: runs the model on holdings you type in (kept only in the page link). |
| `ml_lab.py` / `ml_tab.py` | ML everything: the nightly table of every signal, the walk-forward models, what each input is worth, and Lab section 6. Results in `ml_all.json`, nightly picks in `ml_live.csv`. |
| `validation.py` | Statistical checks: 95% ranges for Sharpe and worst drop from a block bootstrap, the biggest drops, a luck bar for trying many setups, and how many live calls it takes to beat chance. The nightly job runs them and Start here shows them. |
| `data_sources.py` | Downloads the Cboe, OECD and FRED data into `cboe_data.csv`, `oecd_data.csv` and `fred_extra.csv` (run by the daily job). |
| `daily.py` | The daily job: refreshes the economic data, updates the paper tracker, writes alerts, and each morning builds the pre-market plan. |
| `options_lab.py` | Options math: option chains, implied volatility, dealer gamma, flip and walls, surfaces, volume profile and the plan text. |
| `options_tab.py` | Options levels, inside the Warning signals tab. |
| `levels_history.csv` / `gex_history.csv` | Each morning's levels and gamma by strike (written by the daily job). |
| `.github/workflows/daily.yml` | Tells GitHub Actions to run `daily.py` every weekday evening and save the prices the site reads. |
| `tests/` | Automatic tests (see below). |
| `.github/workflows/tests.yml` | Runs the tests on GitHub every time the code changes; the Tests badge at the top shows the result. |
| `tracker.csv` | Growth of $10,000 for each paper portfolio since Nov 30, 2026 (written by the daily job). |
| `status.json` | The latest readings and holdings (written by the daily job). |
| `regime_log.csv` | The regime the daily job called after each close since Dec 11, 2026, with each group's buy votes and when it was saved. A day already in the file is never rewritten. |
| `regime_model.py` | The same model as a script for Colab or your computer. It saves a CSV and charts and prints the lag test. |
| `colab_quickstart.ipynb` | A Google Colab notebook that downloads `regime_model.py` from this repo and runs it. |
| `requirements.txt` | Python packages the website installs. |

## Running it yourself

**Google Colab (easiest):** click the *Open in Colab* badge at the top, then run the cells in order (Runtime → Run all).

**On your computer:**
```bash
pip install -r requirements.txt openpyxl matplotlib
streamlit run streamlit_app.py      # the website, at http://localhost:8501
python regime_model.py              # the script version; results go to ./output
pip install pytest && pytest        # the tests, about 15 seconds
```
To use the prices from the original spreadsheet instead of Yahoo:
```bash
python regime_model.py --source excel --file "your_workbook.xlsx"
```

## Tests
The `tests/` folder checks the code every time it changes, with no internet: Yahoo Finance is replaced by made-up prices that are the same every run. It checks that:
- the website (one VIX series, its own buckets) and the daily job (a VIX column per stock) call the same regime on every day, and a stock has no vote before it started trading,
- ties go to the first regime like the spreadsheet, trades happen a day after the signal (no peeking), and the lead/lag test finds a delay it was given,
- holdings typed into My portfolio survive the trip through the page link,
- the statistical checks give known answers (a strategy against itself has no gap, a 95% range covers the true Sharpe about 95% of the time),
- the regime log never rewrites a saved day, and the saved-price file is judged fresh or stale on the right days,
- every tab and sub-tab opens without errors and shows its sections, and the sidebar and Add tickers buttons work.

GitHub runs them on every change to the code (`.github/workflows/tests.yml`); the Tests badge at the top turns red if one fails.

## Updating the website
1. Open `app_settings.py` on GitHub and click the **pencil** icon.
2. Make your change, for example the tickers in `DEFAULT_BUCKETS` near the top.
3. Click **Commit changes**. The website updates within a few seconds. If it doesn't, open the app, click **Manage app → Reboot app**.

## Notes and known issues
- **The Python version matches the spreadsheet exactly.** On the spreadsheet's own prices, the Python code reproduces every stock's vote, all four regime scores and the Regime Winner on every day from Dec 31, 2018 onward.
- **The spreadsheet's VIX is frozen.** In the class template the VIX column stays at 17.44 from Oct 31, 2025 onward, and the SPWH sheet has no VIX from Apr 6, 2026. The website uses the real VIX from Yahoo, so its last year of results differs from the spreadsheet.
- **A stock has no vote before it started trading.** The nightly machine-learning job looks back to 2005, before many of the 20 stocks existed (TSLA started trading in 2010, DOGZ in 2017). Until Dec 25, 2026 it counted those days as SELL votes; now they're left out of their group's average, as the website always did. Before about 2014 that leaves some groups with only one or two stocks. The regimes since Oct 2018 didn't change.
- **The short MACD window is 15 days.** The spreadsheet's header says 13, but its formula averages 15 days, so the code uses 15 to match.

## Credits
Built by [@joseguardianez](https://github.com/joseguardianez). The regime framework follows the growth/inflation "quad" approach used in the course's `ETF_Bucketing.xlsm` file. Price data comes from Yahoo Finance through the `yfinance` package.
