#!/usr/bin/env python3
"""Fetch public MoneyDJ & Yahoo Finance data and generate data/analysis.json."""
import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def curl_text(url: str) -> str:
    res = subprocess.run(
        ["curl", "-fsSL", "-A", "Mozilla/5.0", url],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def parse_moneydj(raw: str) -> dict[str, float]:
    dates_s, navs_s = raw.strip().split(" ")[:2]
    dates = [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in dates_s.split(",")]
    navs = [float(x) for x in navs_s.split(",")]
    return dict(zip(dates, navs))


def main() -> None:
    print("Fetching MoneyDJ ACYT209 (TISA) and ACYT151 (Class A)...")
    tisa = parse_moneydj(
        curl_text("https://www.moneydj.com/funddj/bcd/tBCDNavList.djbcd?a=ACYT209&b=2025-6-30&c=2026-12-31")
    )
    cls_a = parse_moneydj(
        curl_text("https://www.moneydj.com/funddj/bcd/tBCDNavList.djbcd?a=ACYT151&b=2019-6-1&c=2026-12-31")
    )

    print("Fetching Yahoo Finance 0050.TW (2019-06 to latest)...")
    yf_raw = curl_text(
        "https://query1.finance.yahoo.com/v8/finance/chart/0050.TW?period1=1559347200&period2=1893456000&interval=1d&events=div,split"
    )
    yf = json.loads(yf_raw)["chart"]["result"][0]
    tz = timezone(timedelta(hours=8))
    ts = yf["timestamp"]
    closes = yf["indicators"]["quote"][0]["close"]
    adj = yf["indicators"]["adjclose"][0]["adjclose"]

    etf_close: dict[str, float] = {}
    etf_adj: dict[str, float] = {}
    for t, c, a in zip(ts, closes, adj):
        if c is None or a is None:
            continue
        d = datetime.fromtimestamp(t, tz).strftime("%Y-%m-%d")
        etf_close[d] = round(c, 4)
        etf_adj[d] = round(a, 6)

    divs = []
    for _, v in sorted(yf.get("events", {}).get("dividends", {}).items()):
        d = datetime.fromtimestamp(v["date"], tz).strftime("%Y-%m-%d")
        divs.append({"date": d, "amount": round(v["amount"], 4)})

    # Build daily series from 2025-06-30 to latest common date
    common_tisa = sorted(set(tisa) & set(cls_a) & set(etf_adj))
    latest_date = common_tisa[-1]

    daily = [
        {
            "d": d,
            "tisa": round(tisa[d], 2),
            "cls_a": round(cls_a[d], 2),
            "etf_adj": round(etf_adj[d], 4),
            "etf_close": round(etf_close[d], 2),
        }
        for d in common_tisa
    ]

    # 5-day return regression (2025-07-01 to latest)
    tisa_clean = [d for d in common_tisa if d >= "2025-07-01"]
    xs5, ys5 = [], []
    for i in range(5, len(tisa_clean), 5):
        d0, d1 = tisa_clean[i - 5], tisa_clean[i]
        xs5.append(etf_adj[d1] / etf_adj[d0] - 1)
        ys5.append(tisa[d1] / tisa[d0] - 1)
    mx, my = sum(xs5) / len(xs5), sum(ys5) / len(ys5)
    beta5 = sum((x - mx) * (y - my) for x, y in zip(xs5, ys5)) / sum((x - mx) ** 2 for x in xs5)

    # Calendar year comparison (2020-2026) using Class A
    common_a = sorted(set(cls_a) & set(etf_adj))
    annual = []
    for y in ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]:
        ydates = [d for d in common_a if d[:4] == y]
        prev_dates = [d for d in common_a if d[:4] < y]
        ds, de = prev_dates[-1], ydates[-1]
        re = etf_adj[de] / etf_adj[ds] - 1
        ra = cls_a[de] / cls_a[ds] - 1
        rel = (1 + ra) / (1 + re) - 1
        annual.append(
            {
                "year": f"{y}*" if y == "2026" else y,
                "etf": round(re * 100, 2),
                "feeder": round(ra * 100, 2),
                "diff_pp": round((ra - re) * 100, 2),
                "rel_pct": round(rel * 100, 2),
            }
        )

    # Full 7.5-yr Class A summary
    a0, a1 = common_a[0], common_a[-1]
    yrs_full = (datetime.strptime(a1, "%Y-%m-%d") - datetime.strptime(a0, "%Y-%m-%d")).days / 365.25
    re_full = etf_adj[a1] / etf_adj[a0] - 1
    ra_full = cls_a[a1] / cls_a[a0] - 1
    cagr_e_full = (1 + re_full) ** (1 / yrs_full) - 1
    cagr_a_full = (1 + ra_full) ** (1 / yrs_full) - 1

    # Average dividend yield 2020-2026
    div_map = {x["date"]: x["amount"] for x in divs}
    yearly_yields = []
    for y in range(2020, 2027):
        yd = sum(a for d, a in div_map.items() if d.startswith(str(y)))
        yc = [c for d, c in etf_close.items() if d.startswith(str(y))]
        yearly_yields.append(yd / (sum(yc) / len(yc)))
    avg_yield = sum(yearly_yields) / len(yearly_yields)

    # Bull vs pullback
    def seg(s: str, e: str) -> dict[str, float]:
        rt = tisa[e] / tisa[s] - 1
        re = etf_adj[e] / etf_adj[s] - 1
        return {
            "start": s,
            "end": e,
            "etf_pct": round(re * 100, 2),
            "tisa_pct": round(rt * 100, 2),
            "diff_pp": round((rt - re) * 100, 2),
            "rel_pct": round(((1 + rt) / (1 + re) - 1) * 100, 2),
        }

    out = {
        "as_of": latest_date,
        "trading_days": len(common_tisa),
        "beta_5d": round(beta5, 4),
        "avg_div_yield_pct": round(avg_yield * 100, 2),
        "long_term": {
            "start": a0,
            "end": a1,
            "years": round(yrs_full, 2),
            "etf_cum_pct": round(re_full * 100, 2),
            "feeder_cum_pct": round(ra_full * 100, 2),
            "etf_cagr_pct": round(cagr_e_full * 100, 2),
            "feeder_cagr_pct": round(cagr_a_full * 100, 2),
            "cagr_diff_pct": round((cagr_a_full - cagr_e_full) * 100, 2),
            "relative_wealth_pct": round((1 + ra_full) / (1 + re_full) * 100, 2),
        },
        "segments": {
            "bull": seg("2025-07-01", "2026-10-06"),
            "pullback": seg("2026-10-06", latest_date),
        },
        "dividends_recent": [
            {"ex_date": "2025-07-21", "pay_date": "2025-08-08", "amount": 0.36},
            {"ex_date": "2026-01-22", "pay_date": "2026-02-11", "amount": 1.00},
            {"ex_date": "2026-07-21", "pay_date": "2026-08-10", "amount": 0.60},
        ],
        "annual": annual,
        "daily": daily,
    }

    out_path = DATA_DIR / "analysis.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(daily)} daily rows, as_of={latest_date})")


if __name__ == "__main__":
    main()
