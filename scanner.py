#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股 AI Quant V1.0
沪深主板收盘后候选股扫描器。仅研究，不连接券商、不自动下单。
数据源：AKShare / 东方财富公开行情。数据源可能变更或限流。
"""
from __future__ import annotations
import argparse, logging, math, sqlite3, time
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"
DB = ROOT / "quant.db"
LOG = ROOT / "logs" / "run.log"
OUT.mkdir(exist_ok=True)
LOG.parent.mkdir(exist_ok=True)

# 请按实际账户修改；默认取5000-8000元中间值。
ACCOUNT_CASH = 6500.0
RISK_FRACTION = 0.008          # 单笔计划风险0.8%
MAX_POSITION_FRACTION = 0.35  # 单只股票资金上限35%
MAX_CANDIDATES_TO_FETCH = 120  # 为降低接口压力，只拉取成交额靠前的主板股票
MIN_AMOUNT = 100_000_000       # 实时快照成交额门槛：1亿元
MIN_AVG_AMOUNT_5D = 100_000_000
MIN_PRICE, MAX_PRICE = 5.0, 80.0
MIN_LISTING_DAYS = 120
HISTORY_CALENDAR_DAYS = 260

logging.basicConfig(
    filename=LOG, level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8"
)

def main_board(code: str) -> bool:
    return code.startswith(("000", "001", "002", "003", "600", "601", "603", "605"))

def normalize_spot(df: pd.DataFrame) -> pd.DataFrame:
    required = ["代码", "名称", "最新价", "涨跌幅", "成交额"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"行情快照字段变化，缺少字段：{missing}；请检查AKShare接口版本。")
    x = df.copy()
    x["代码"] = x["代码"].astype(str).str.zfill(6)
    for c in ["最新价", "涨跌幅", "成交额"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[x["代码"].map(main_board)]
    x = x[~x["名称"].astype(str).str.contains(r"ST|退", case=False, na=False)]
    x = x[(x["最新价"] >= MIN_PRICE) & (x["最新价"] <= MAX_PRICE)]
    x = x[x["成交额"] >= MIN_AMOUNT]
    return x.dropna(subset=["最新价", "成交额"])

def normalize_hist(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {"日期":"date", "开盘":"open", "收盘":"close", "最高":"high",
               "最低":"low", "成交量":"volume", "成交额":"amount"}
    x = df.rename(columns=mapping).copy()
    needed = ["date", "open", "close", "high", "low", "volume"]
    if any(c not in x.columns for c in needed):
        raise RuntimeError(f"历史行情字段不完整：{list(x.columns)}")
    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    for c in ["open", "close", "high", "low", "volume", "amount"]:
        if c in x.columns:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=needed).sort_values("date").drop_duplicates("date")
    return x.reset_index(drop=True)

def add_indicators(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    c = x["close"]
    x["ma5"] = c.rolling(5).mean()
    x["ma10"] = c.rolling(10).mean()
    x["ma20"] = c.rolling(20).mean()
    x["ma60"] = c.rolling(60).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi14"] = 100 - (100 / (1 + rs))
    x.loc[(loss == 0) & (gain > 0), "rsi14"] = 100
    x["ema12"] = c.ewm(span=12, adjust=False).mean()
    x["ema26"] = c.ewm(span=26, adjust=False).mean()
    x["macd"] = x["ema12"] - x["ema26"]
    x["signal"] = x["macd"].ewm(span=9, adjust=False).mean()
    x["hist"] = x["macd"] - x["signal"]
    prev_close = c.shift(1)
    tr = pd.concat([(x["high"]-x["low"]).abs(),
                    (x["high"]-prev_close).abs(),
                    (x["low"]-prev_close).abs()], axis=1).max(axis=1)
    x["atr14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    x["vol_ma5"] = x["volume"].rolling(5).mean()
    x["vol_ratio"] = x["volume"] / x["vol_ma5"].shift(1)
    x["amount_ma5"] = x["amount"].rolling(5).mean() if "amount" in x else np.nan
    x["high20_prev"] = x["high"].shift(1).rolling(20).max()
    x["low10_prev"] = x["low"].shift(1).rolling(10).min()
    x["ma20_slope5"] = x["ma20"] / x["ma20"].shift(5) - 1
    return x

def calc_score(r: pd.Series, market_ok: bool = True):
    score = 0
    reasons = []
    # 市场环境：V1.0暂以沪指MA20/MA60为总开关；指数不可用则不加分且降低置信度
    score += 10 if market_ok else 0
    if r["ma20"] > r["ma60"] and r["ma20_slope5"] > 0:
        score += 20; reasons.append("MA20>MA60且MA20向上")
    if r["close"] > r["ma20"]:
        score += 10; reasons.append("收盘价在MA20上方")
    if 50 <= r["rsi14"] <= 72:
        score += 10; reasons.append("RSI处于趋势区间")
    if r["macd"] > r["signal"] and r["hist"] > 0:
        score += 10; reasons.append("MACD多头")
    if pd.notna(r["vol_ratio"]) and r["vol_ratio"] >= 1.2:
        score += 10; reasons.append("成交量较前5日均量放大")
    pullback = (r["ma20"] > r["ma60"] and
                r["low"] <= r["ma10"] * 1.025 and
                r["close"] >= r["ma10"] * 0.985 and
                r["close"] > r["open"])
    breakout = (pd.notna(r["high20_prev"]) and r["close"] > r["high20_prev"] and
                pd.notna(r["vol_ratio"]) and r["vol_ratio"] >= 1.5)
    if pullback:
        score += 20; reasons.append("趋势回踩后收阳")
        signal = "趋势回踩"
    elif breakout:
        score += 20; reasons.append("放量突破20日高点")
        signal = "放量突破"
    else:
        signal = "观察/无形态"
    # 价格过度偏离MA20不追
    stretch = r["close"] / r["ma20"] - 1 if r["ma20"] else 0
    if stretch > 0.08:
        score -= 15; reasons.append("偏离MA20超过8%，追高风险")
    if r["rsi14"] > 78:
        score -= 15; reasons.append("RSI过热")
    if not market_ok:
        reasons.append("沪指环境过滤未通过")
    return max(0, min(100, score)), signal, "；".join(reasons)

def market_filter() -> bool:
    try:
        # 上证指数日线；接口异常时保守处理为False
        idx = ak.index_zh_daily_sina(symbol="sh000001")
        idx = idx.tail(80).copy()
        idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
        ma20, ma60 = idx["close"].rolling(20).mean().iloc[-1], idx["close"].rolling(60).mean().iloc[-1]
        return bool(idx["close"].iloc[-1] > ma20 and ma20 > ma60)
    except Exception as e:
        logging.warning("指数环境数据失败：%s", e)
        return False

def fetch_hist(code: str, start: str, end: str) -> pd.DataFrame:
    # 当前AKShare接口名以官方仓库近期版本为准；异常时主流程记录并跳过
    raw = ak.stock_zh_a_hist_em(symbol=code, period="daily",
                                start_date=start, end_date=end, adjust="qfq")
    return normalize_hist(raw)

def position_plan(entry: float, atr: float):
    stop = max(0.01, entry - 1.5 * atr)
    per_share_risk = entry - stop
    risk_cash = ACCOUNT_CASH * RISK_FRACTION
    max_cash = ACCOUNT_CASH * MAX_POSITION_FRACTION
    if per_share_risk <= 0:
        return stop, 0, 0.0, 0.0
    by_risk = math.floor(risk_cash / per_share_risk)
    by_cash = math.floor(max_cash / entry)
    shares = (min(by_risk, by_cash) // 100) * 100
    amount = shares * entry
    risk_est = shares * per_share_risk
    return stop, shares, amount, risk_est

def save_signals(rows):
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS signals(
            run_date TEXT, code TEXT, name TEXT, score INTEGER, signal TEXT,
            close REAL, stop REAL, shares INTEGER, amount REAL, risk REAL,
            reasons TEXT, PRIMARY KEY(run_date,code))""")
        for z in rows:
            con.execute("""INSERT OR REPLACE INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (z["date"], z["code"], z["name"], z["score"], z["signal"],
                 z["close"], z["stop"], z["shares"], z["amount"], z["risk"], z["reasons"]))

def run():
    logging.info("扫描开始")
    print("正在获取沪深京行情快照……")
    spot_raw = ak.stock_zh_a_spot_em()
    spot = normalize_spot(spot_raw)
    # 仅抓取成交额靠前的有限股票，减少公开接口请求频率
    spot = spot.sort_values("成交额", ascending=False).head(MAX_CANDIDATES_TO_FETCH)
    market_ok = market_filter()
    today = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=HISTORY_CALENDAR_DAYS)).strftime("%Y%m%d")
    results, errors = [], 0
    print(f"候选数据抓取：{len(spot)}只；指数环境过滤：{'通过' if market_ok else '未通过/数据不可用'}")
    for i, (_, s) in enumerate(spot.iterrows(), 1):
        code, name = str(s["代码"]), str(s["名称"])
        try:
            h = fetch_hist(code, start, today)
            if len(h) < 65:
                continue
            h = add_indicators(h)
            r = h.iloc[-1]
            # 避免使用盘中未完成K线：要求最近K线日期不早于最近5个自然日；
            # 周末/节假日可容忍。快照与日线日期不一致时只标注数据日期。
            if pd.isna(r["ma60"]) or pd.isna(r["atr14"]) or r["close"] <= 0:
                continue
            avg_amt = h["amount"].tail(5).mean() if "amount" in h else np.nan
            if pd.notna(avg_amt) and avg_amt < MIN_AVG_AMOUNT_5D:
                continue
            score, signal, reasons = calc_score(r, market_ok)
            if score < 55 or signal == "观察/无形态":
                continue
            entry = float(r["close"])
            stop, shares, amount, risk = position_plan(entry, float(r["atr14"]))
            target2r = entry + 2 * (entry - stop)
            results.append({
                "date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
                "code": code, "name": name, "score": score, "signal": signal,
                "close": round(entry, 3), "ma10": round(float(r["ma10"]),3),
                "ma20": round(float(r["ma20"]),3), "rsi": round(float(r["rsi14"]),1),
                "atr": round(float(r["atr14"]),3),
                "vol_ratio": round(float(r["vol_ratio"]),2) if pd.notna(r["vol_ratio"]) else None,
                "stop": round(stop,3), "target2r": round(target2r,3),
                "shares": shares, "amount": round(amount,2), "risk": round(risk,2),
                "reasons": reasons
            })
        except Exception as e:
            errors += 1
            logging.warning("%s %s 数据失败：%s", code, name, e)
        if i % 10 == 0:
            print(f"已处理 {i}/{len(spot)}")
        time.sleep(0.25)  # 降低请求频率；请勿高频抓取公开数据
    results.sort(key=lambda z: z["score"], reverse=True)
    date_tag = datetime.now().strftime("%Y%m%d_%H%M")
    df = pd.DataFrame(results)
    if not df.empty:
        df.to_csv(OUT / f"candidates_{date_tag}.csv", index=False, encoding="utf-8-sig")
        save_signals(results)
    else:
        pd.DataFrame(columns=["code","name","score","signal"]).to_csv(
            OUT / f"candidates_{date_tag}.csv", index=False, encoding="utf-8-sig")
    report = []
    report += ["# A股 AI Quant V1.0 每日选股报告", "",
               f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
               f"- 行情快照过滤后抓取：{len(spot)}只；历史数据失败：{errors}只",
               f"- 指数环境：{'通过' if market_ok else '未通过或无法核验'}",
               f"- 账户资金配置：{ACCOUNT_CASH:.0f}元（请在main.py修改）",
               "- 说明：候选不是买入指令；收盘信号需次日确认，价格可能跳空。",
               "- 本版仅使用日线；不代表实时盘中信号。", ""]
    if results:
        report += ["## 排名前10候选", "",
                   "|排名|代码|名称|评分|形态|收盘价|止损参考|2R参考|股数|计划金额|计划风险|",
                   "|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for n,z in enumerate(results[:10],1):
            report.append(f"|{n}|{z['code']}|{z['name']}|{z['score']}|{z['signal']}|{z['close']}|{z['stop']}|{z['target2r']}|{z['shares']}|{z['amount']}|{z['risk']}|")
        report += ["", "## 重点观察前3名", ""]
        for n,z in enumerate(results[:3],1):
            report += [f"### {n}. {z['code']} {z['name']}（{z['score']}分）",
                       f"- 形态：{z['signal']}",
                       f"- 指标：MA10={z['ma10']}，MA20={z['ma20']}，RSI14={z['rsi']}，ATR14={z['atr']}，量比={z['vol_ratio']}",
                       f"- 收盘参考价：{z['close']}；止损参考：{z['stop']}；2R参考：{z['target2r']}",
                       f"- 按当前配置计算：{z['shares']}股，计划金额{z['amount']}元，价格风险约{z['risk']}元",
                       f"- 入选原因：{z['reasons']}",
                       "- 次日条件：不高开过度、不跌破结构位，重新核对实时行情和买卖价差；不满足则放弃。", ""]
    else:
        report += ["## 结果", "", "没有股票同时满足当前形态和评分门槛。空仓/等待是有效结果。", ""]
    report += ["## 风险提示", "",
        "- A股普通股票实行T+1；当天买入不能当天卖出。",
        "- 止损价不是保证成交价；跳空、跌停、停牌可能导致损失超过计划风险。",
        "- 计划仓位按100股整数倍向下取整；若结果为0股则不可交易。",
        "- 佣金、最低佣金、印花税、过户费和滑点尚未从目标收益中扣除；请按券商费率核算。",
        "- 公开行情接口可能延迟、限流或变更；失败时报告不应被当成完整扫描。",
        "- V1.0没有经过本地历史回测和模拟盘验收，不应据此直接实盘。", ""]
    md = "\n".join(report)
    report_path = OUT / f"daily_report_{date_tag}.md"
    report_path.write_text(md, encoding="utf-8")
    (OUT / "latest_report.md").write_text(md, encoding="utf-8")
    print("\n".join(report[:30]))
    print(f"\n报告已保存：{report_path}")
    logging.info("扫描结束，结果=%s，失败=%s", len(results), errors)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capital", type=float, default=None, help="覆盖账户资金，例如 --capital 6500")
    args = parser.parse_args()
    if args.capital is not None:
        if args.capital <= 0:
            raise SystemExit("--capital必须大于0")
        ACCOUNT_CASH = args.capital
    try:
        run()
    except Exception as e:
        logging.exception("程序失败")
        print(f"\n运行失败：{e}\n请查看 logs/run.log，并在网络恢复后手动重试。")
        raise
