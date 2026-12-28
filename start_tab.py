"""
Start here: one screen with today's regime, what the model does, what the testing found
(including what didn't work), the live paper-trading record since the rules were locked and
every regime change the daily job has saved.
"""
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import validation

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "https://github.com/joseguardianez/regime-model"
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
LIVE_COLORS = {"Four buckets, equal weight": "#2a7de1", "Four buckets + gamma cut": "#9467bd",
               "Four buckets + vol target": "#2ca02c", "Lab's optimized pick": "#ff7f0e",
               "Buy & hold QQQ": "#222222", "Buy & hold SPY": "#888888"}


def ml_numbers():
    """2015+ results of the ML lab's pick and plain equal weight, from ml_all.json."""
    path = os.path.join(HERE, "ml_all.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = {r["Strategy"]: r for r in json.load(f).get("summary", [])}
    pick, ew = rows.get("ML model (Walk-forward picks)"), rows.get("4 buckets equally (Walk-forward picks)")
    if not pick or not ew:
        return None
    return {"pick_dd": pick["2015+ worst drop"], "ew_dd": ew["2015+ worst drop"],
            "pick_sharpe": pick["2015+ Sharpe"], "ew_sharpe": ew["2015+ Sharpe"]}


def ml_checks(source="Walk-forward picks"):
    """The statistical checks the nightly job saved in ml_all.json (validation.py), or None."""
    path = os.path.join(HERE, "ml_all.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        checks = json.load(f).get("validation", {}).get(source)
    return checks if checks and checks.get("model_vs_equal") else None


def how_sure(v):
    """The "How sure can we be?" section, from ml_checks()."""
    st.subheader("How sure can we be?")
    m, simple, pick = v["model_vs_equal"], v["simple_vs_equal"], v["selfpick_vs_equal"]
    a, b = m["a"], m["b"]
    lo, hi = m["sharpe_gap_range"]
    since = pd.Timestamp(m["first"])
    st.markdown(
        f"A backtest is one run of history. To see which findings would survive a different "
        f"run, the nightly job builds {m['n_boot']:,} alternative histories out of random "
        f"one-month blocks of the real days since {since:%b %Y}, and runs the strategies on "
        f"the same alternative days.")

    # 1. Sharpe
    if lo > 0:
        sharpe_line = (f"**The Sharpe gain holds up.** Sizing by volatility: {a['sharpe']:.2f} vs "
                       f"{b['sharpe']:.2f} for equal weight. The 95% range of the gap, "
                       f"{lo:+.2f} to {hi:+.2f}, stays above zero.")
    else:
        sharpe_line = (f"**The Sharpe gain is too small to tell from luck.** Sizing by volatility: "
                       f"{a['sharpe']:.2f} vs {b['sharpe']:.2f} for equal weight, a gap of "
                       f"{m['sharpe_gap']:+.2f}, but its 95% range runs from {lo:+.2f} to "
                       f"{hi:+.2f}, and sizing came out ahead in only "
                       f"{m['share_higher_sharpe']:.0%} of the alternative histories.")
    # 2. Worst drop, and which crash it comes from
    drops = v["drops"]
    eq_by_peak = {d["peak"]: d["depth"] for d in drops["equal"]}
    pairs = [(d["peak"], d["depth"], eq_by_peak.get(d["peak"])) for d in drops["model"]]
    pairs = [x for x in pairs if x[2] is not None]
    biggest = max(pairs, key=lambda x: x[1] - x[2]) if pairs else None
    drop_line = (f"**The smaller worst drop mostly holds up.** Sizing had the smaller worst drop "
                 f"({abs(a['worst_drop']):.0%} vs {abs(b['worst_drop']):.0%}) in "
                 f"{m['share_smaller_drop']:.0%} of the alternative histories.")
    if biggest and biggest[1] - biggest[2] > 0.03:
        others = [x for x in pairs if x is not biggest]
        same = all(abs(x[1] - x[2]) < 0.02 for x in others)
        drop_line += (f" But in the real history it comes from one crash: from "
                      f"{pd.Timestamp(biggest[0]):%b %Y} it fell {abs(biggest[1]):.0%} vs "
                      f"{abs(biggest[2]):.0%}" +
                      ("; in the other big drops the two fell about the same." if same and others
                       else "."))
    # 3. The machine learning itself
    sa = simple["a"]
    ml_line = (f"**The machine learning isn't what does it.** A plain rule that only looks at the "
               f"last 20 days of swings scored a Sharpe of {sa['sharpe']:.2f} with a worst drop "
               f"of {abs(sa['worst_drop']):.0%}, against {a['sharpe']:.2f} and "
               f"{abs(a['worst_drop']):.0%} for the machine-learning forecast.")
    # 4. Trying many setups
    luck_line = (f"**Trying many setups flatters the best one.** The lab tried {v['tried']} "
                 f"setups. Even if none were truly better than equal weight, the best would be "
                 f"expected to beat it by about {v['luck_bar']:+.2f} Sharpe from luck alone; "
                 f"the best actually beat it by {v['best_gap']:+.2f}" +
                 (", inside what luck explains." if v["best_gap"] <= v["luck_bar"] else
                  ", more than luck explains."))
    st.markdown("\n".join(f"{i}. {line}" for i, line in
                          enumerate([sharpe_line, drop_line, ml_line, luck_line], 1)))

    with st.expander("The numbers"):
        def row(name, x):
            return {"Strategy": name, "Sharpe": round(x["sharpe"], 2),
                    "Sharpe, 95% range": f"{x['sharpe_range'][0]:.2f} to "
                                         f"{x['sharpe_range'][1]:.2f}",
                    "Worst drop": f"{x['worst_drop']:.0%}",
                    "Worst drop, 95% range": f"{x['worst_drop_range'][0]:.0%} to "
                                             f"{x['worst_drop_range'][1]:.0%}",
                    "Per year": f"{x['per_year']:.1%}"}
        st.dataframe(pd.DataFrame([
            row("Sized by forecast volatility (ML)", a),
            row("Sized by last 20 days' volatility (no ML)", sa),
            row("Self-picking, best of 16 lately", pick["a"]),
            row("All 4 groups equally", b)]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame([{
            "Drop from": f"{pd.Timestamp(pk):%b %d, %Y}",
            "Sized by volatility": f"{md:.0%}",
            "All 4 equally": f"{ed:.0%}"} for pk, md, ed in pairs]), hide_index=True,
            width="stretch")
        st.caption(
            f"Paired block bootstrap: {m['n_boot']:,} alternative histories of {m['days']:,} "
            f"trading days ({m['first']} to {m['last']}), built from random {m['block']}-day "
            "blocks so calm and stormy stretches stay together, with every strategy run on the "
            "same alternative days. 95% range: the middle 95% of the alternative histories. "
            "The luck bar treats the setups as independent; they overlap a lot, so the real "
            "bar is somewhat lower. Computed by validation.py in the nightly job.")


def regime_since(winner_num):
    w = winner_num.dropna()
    if w.empty:
        return None
    changed = w[w != w.iloc[-1]]
    later = w.index[w.index > changed.index[-1]] if len(changed) else w.index
    return later[0]


def load_log():
    """The calls the daily job saved after each close (regime_log.csv), oldest first."""
    path = os.path.join(HERE, "regime_log.csv")
    if not os.path.exists(path):
        return None
    log = pd.read_csv(path, parse_dates=["Date"]).dropna(subset=["Regime"])
    return log.sort_values("Date").reset_index(drop=True) if len(log) else None


def call_runs(log):
    """Stretches of the same saved call: the regime, the day it was first saved and the day it
    was replaced (None while it's still the call)."""
    runs = []
    for day, reg in zip(log["Date"], log["Regime"]):
        if runs and runs[-1]["regime"] == reg:
            continue
        if runs:
            runs[-1]["replaced"] = day
        runs.append({"regime": reg, "from": day, "replaced": None})
    return runs


def group_returns(group_px, groups, a, b):
    """Each group's return from the close of day a to the close of day b, with equal money in
    each of its stocks at a (a stock with no price at a is left out). Best group first."""
    px = group_px.loc[:b]
    start, end = px.loc[:a].iloc[-1], px.iloc[-1]
    return pd.Series({g: (end[list(t)] / start[list(t)] - 1).mean()
                      for g, t in groups.items()}).sort_values(ascending=False, kind="stable")


def grade_call(group_px, groups, regime, a, b):
    """Was the call right? Right means the called group's stocks did better than the other
    three groups' from the close the call was first saved (a) to the close it changed (b)."""
    rets = group_returns(group_px, groups, a, b)
    place = list(rets.index).index(regime) + 1
    return {"Right?": "Yes" if place == 1 else "No",
            "Best group": f"{rets.index[0]} {rets.iloc[0]:+.1%}",
            "Called group": f"{rets[regime]:+.1%} ({ORDINAL[place]} of {len(rets)})"}


def change_log(qqq_px, page_last, page_regime, group_px=None, groups=None):
    st.subheader("Every regime change since going live")
    log = load_log()
    if log is None:
        st.info("The log starts after the first evening update.")
        return
    runs = call_runs(log)
    first, last = log["Date"].iloc[0], log["Date"].iloc[-1]
    px = qqq_px.dropna() if qqq_px is not None else pd.Series(dtype=float)

    def days(a, b):
        return int(((px.index > a) & (px.index <= b)).sum())

    def qqq(a, b):
        if px.empty or px.index[0] > a:
            return ""
        return f"{px.loc[:b].iloc[-1] / px.loc[:a].iloc[-1] - 1:+.1%}"

    end = px.index[-1] if len(px) else last
    now = runs[-1]
    graded = group_px is not None and groups is not None
    if len(runs) == 1:
        st.markdown(f"**No changes yet.** The saved call has been **{now['regime']}** on every "
                    f"saved day since {first:%b %d, %Y}" +
                    (f"; QQQ is {qqq(first, end)} since then." if qqq(first, end) else "."))
    else:
        n = len(runs) - 1
        st.markdown(f"The call has changed **{n} time{'s' if n > 1 else ''}** since "
                    f"{first:%b %d, %Y}. Current call: **{now['regime']}**, first saved for "
                    f"{now['from']:%b %d}" + (f" (QQQ {qqq(now['from'], end)} since)"
                                               if end > now["from"] and qqq(now["from"], end)
                                               else "") + ".")
        rows = []
        for old, new in zip(runs[:-1], runs[1:]):
            lasted = days(old["from"], new["from"])
            row = {"Date": f"{new['from']:%b %d, %Y}",
                   "Change": f"{old['regime']} → {new['regime']}"}
            if graded:
                row.update(grade_call(group_px, groups, old["regime"], old["from"], new["from"]))
            row.update({"Old call lasted": ("at least " if old is runs[0] else "")
                        + f"{lasted} trading day{'s' if lasted != 1 else ''}",
                        "QQQ while it stood": qqq(old["from"], new["from"])})
            rows.append(row)
        if graded:
            hits = sum(r["Right?"] == "Yes" for r in rows)
            st.markdown(f"**Was the call right?** The called group did best in **{hits} of {n}** "
                        f"finished call{'s' if n > 1 else ''}"
                        + (" (too few to judge yet)." if n < 10 else "."))
            luck = validation.binomial_tail(hits, n)
            st.caption(
                "Picking one of the four groups at random is right 1 time in 4. "
                + (f"Luck alone would do at least this well {luck:.0%} of the time. "
                   if hits else "")
                + f"To rule out luck at the usual 95% level would take "
                  f"{validation.calls_needed(max(n, 10))} right out of {max(n, 10)} calls, or "
                  f"{validation.calls_needed(max(n, 10) * 2)} out of {max(n, 10) * 2}.")
        st.dataframe(pd.DataFrame(rows[::-1]), hide_index=True, width="stretch")
    if graded and end > now["from"]:
        so_far = group_returns(group_px, groups, now["from"], end)
        st.markdown(f"So far in the current call, the best group is **{so_far.index[0]}** "
                    f"({so_far.iloc[0]:+.1%}); **{now['regime']}** is "
                    f"{so_far[now['regime']]:+.1%} "
                    f"({ORDINAL[list(so_far.index).index(now['regime']) + 1]} of 4).")
    if page_last is not None and page_last > last and page_regime != now["regime"]:
        st.markdown(f"The chart above already shows **{page_regime}** as of {page_last:%b %d}. "
                    "The log adds that day once the evening job saves it.")
    gaps = [d for d in px.index if first <= d <= last and d not in set(log["Date"])]
    st.caption(
        "Calls the daily job saved after each close, with the default settings, so they can "
        "differ from the chart if you've moved the sliders. Each save is a dated commit in the "
        f"repo's public history ([see it]({REPO}/commits/main/status.json)), so anyone can check "
        "a call was made when it says." +
        (" Right? means the called group's stocks did better than the other three "
         "groups' while the call stood, with equal money in each stock, from the close the "
         "call was first saved to the close it changed." if graded else "") +
        (f" No call was saved for {', '.join(f'{d:%b %d}' for d in gaps)}; a change on a "
         "missing day shows up on the next saved day." if gaps else ""))
    with st.expander("Every saved day"):
        st.dataframe(pd.DataFrame({
            "Date": log["Date"].dt.strftime("%b %d, %Y"), "Call": log["Regime"],
            "Buy votes in it": [f"{log.loc[i, r]:.0%}" for i, r in log["Regime"].items()],
            "Saved (New York time)": log["Saved (New York time)"]})[::-1],
            hide_index=True, width="stretch")


def render(winner_num, score, regimes, colors, smooth_days, lag_days, lag_text, qqq_px=None,
           group_px=None, groups=None):
    last = winner_num.last_valid_index()
    today = regimes[int(winner_num.loc[last]) - 1]
    since = regime_since(winner_num)
    c1, c2, c3 = st.columns(3)
    c1.metric("Today's regime", today, help="The group of stocks with the most buy votes, "
              f"averaged over the last {smooth_days} trading days.")
    c2.metric(f"In {today} since", f"{since:%b %d, %Y}" if since is not None else "")
    c3.metric(f"Buy votes in {today}", f"{score.loc[last, today]:.0%}",
              help="Share of that group's stocks voting buy, averaged over the smoothing window.")
    st.caption("Buy votes by group: " + " · ".join(
        f"{r} {score.loc[last, r]:.0%}" for r in regimes) + f" · as of {last:%b %d, %Y}")

    st.markdown(
        "**What it does.** Twenty stocks are split into four groups by the economic regime "
        "each has done best in: Disinflation, Reflation, Stagflation and Deflation. Every day "
        "each stock votes buy or sell from its MACD and RSI, and the group with the most buy "
        f"votes over the last {smooth_days} trading days is the market's current regime.")

    ml = ml_numbers()
    lag_line = (f"The regime lines up best with QQQ's return from about {lag_days} trading days "
                "earlier, so it tells you what regime the market is in, not what comes next."
                if lag_days and lag_days > 2 else
                f"Its timing against QQQ: {lag_text.lower()}. It tells you what regime the market "
                "is in, not what comes next.")
    vol_line = ("Holding all four groups and investing less when big swings are forecast cut "
                f"the worst drop from {abs(ml['ew_dd']):.0%} to {abs(ml['pick_dd']):.0%} since 2015, "
                f"with about the same return per unit of risk (Sharpe {ml['ew_sharpe']:.2f} → "
                f"{ml['pick_sharpe']:.2f}).") if ml else \
        "Holding all four groups and investing less when big swings are forecast was the " \
        "one machine-learning idea that held up."
    st.markdown(
        "**What the testing found**\n"
        f"1. **It identifies; it doesn't forecast.** {lag_line}\n"
        f"2. **Sizing by volatility softened the worst drop.** {vol_line}\n"
        "3. **What didn't work.** Machine learning that rotates between the groups lost to "
        "simply holding all four equally, and most warning signals move with or after the "
        "market, not before it.")

    checks = ml_checks()
    if checks:
        how_sure(checks)

    st.subheader("Live track record")
    path = os.path.join(HERE, "tracker.csv")
    if not os.path.exists(path):
        st.info("The paper-trading record starts after the first daily update.")
    else:
        nav = pd.read_csv(path, index_col="Date", parse_dates=True)
        days = len(nav) - 1
        st.caption(f"Paper trades with rules locked on {nav.index[0]:%b %d, %Y}, updated every "
                   f"trading evening. Nothing here was fitted to these days, so it's the honest "
                   f"test. {days} trading days so far" +
                   (", far too few to judge yet." if days < 60 else "."))
        growth = nav / nav.iloc[0] - 1
        fig = go.Figure([go.Scatter(x=growth.index, y=growth[c], name=c, mode="lines",
                                    line=dict(color=LIVE_COLORS.get(c), width=2.2 if
                                              c.startswith("Four buckets + vol") else 1.4,
                                              dash="dot" if c.startswith("Buy & hold") else None))
                         for c in growth])
        fig.update_layout(height=320, yaxis_tickformat="+.0%", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")
        res = pd.DataFrame({"Portfolio": nav.columns,
                            "Since start": [f"{nav[c].iloc[-1] / nav[c].iloc[0] - 1:+.1%}"
                                            for c in nav.columns]})
        st.dataframe(res, hide_index=True, width="stretch")
        st.caption("Rules for each portfolio are in the Tracker tab.")

    change_log(qqq_px, last, today, group_px, groups)

    st.subheader("Where to look next")
    st.markdown(
        "- **Regime model**: the daily votes, the regime chart and the lag test.\n"
        "- **Warning signals**: indicators said to move before stocks, scored on what "
        "followed, plus options levels.\n"
        "- **Macro**: the class's top-down quad from GDP and inflation next to this "
        "bottom-up one.\n"
        "- **Backtest**: trading rules built on the regimes, and the Lab with the optimizer "
        "and machine learning.\n"
        "- **Tracker**: the paper trades in detail.")
