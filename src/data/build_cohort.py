"""Point-in-time panel of KOSPI/KOSDAQ firms at the end of each year, 2016-2022.

Stages (cached under data/raw/panel/; `prices` and `financials` can run in parallel):
    python -m src.data.build_cohort universe
    python -m src.data.build_cohort prices
    python -m src.data.build_cohort financials   # needs DART_API_KEY
    python -m src.data.build_cohort originals    # needs DART_API_KEY; after financials
    python -m src.data.build_cohort halts        # after universe
    python -m src.data.build_cohort followup     # prices after the last landmark
    python -m src.data.build_cohort assemble     # writes data/processed/krx_panel.parquet

Each firm-year uses only information available on its landmark date (31 December of
year Y): prices up to that date and the annual report for fiscal year Y-1 as filed by
then. It is followed for the next calendar year, so each delisting in 2017-2023 is
counted once.

Three outcomes are recorded. `event_distress` is the delisting itself. Because distressed
firms are usually suspended for a year or more first, `event_halt` marks the start of
the suspension that ended in a distress delisting (known up to the collection date).
`event_long_halt` marks the start of any suspension of 60 or more trading days, whatever
followed, so it does not depend on knowing which firms were later delisted.
"""
from __future__ import annotations

import io
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from src.data.build_dataset import PROC_DIR, RAW_DIR, _dart_key, _load_dart_corp_list

YEARS = range(2016, 2023)
PRICE_START, PRICE_END = "2015-12-01", f"{YEARS[-1]}-12-31"
CACHE = RAW_DIR / "panel"
WORKERS = 6
FOLLOWUP_PRICE_END = "2024-06-30"  # lets suspensions that begin in 2023 reach 60 days
LONG_HALT = 60
N_PRICES = 253  # closes needed for a 252-trading-day return


def landmark(year: int) -> pd.Timestamp:
    return pd.Timestamp(year, 12, 31)


def universe() -> None:
    """Candidates: every common share that may have been listed on a landmark date.

    Firms whose recorded listing date is missing or later are kept as candidates,
    because a market transfer can reset that date; prices settle the question.
    """
    import FinanceDataReader as fdr

    now = fdr.StockListing("KRX-DESC").rename(columns={"Code": "Symbol"})
    now = now[["Symbol", "Name", "Market", "Industry", "ListingDate"]]
    gone = fdr.StockListing("KRX-DELISTING")
    gone = gone[(gone["SecuGroup"] == "주권") & (gone["Kind"] == "보통주")]
    gone = gone[pd.to_datetime(gone["DelistingDate"]) > landmark(YEARS[0])]
    gone = gone[["Symbol", "Name", "Market", "Industry", "ListingDate",
                 "DelistingDate", "Reason", "ToSymbol", "ToName"]]
    df = pd.concat([now, gone], ignore_index=True)
    df["Symbol"] = df["Symbol"].astype(str).str.zfill(6)
    df.to_parquet(CACHE / "universe.parquet", index=False)
    print(f"universe: {len(now)} current + {len(gone)} delisted after {YEARS[0]}")


def _price(symbol: str, end: str = PRICE_END,
           start: str = PRICE_START) -> tuple[str, pd.DataFrame | None, str]:
    import FinanceDataReader as fdr

    err = ""
    for attempt in range(3):
        try:
            p = fdr.DataReader(symbol, start, end)
            return symbol, p[["Close", "Volume"]], ""
        except Exception as exc:  # recorded, not hidden
            err = type(exc).__name__
            time.sleep(1 + attempt)
    return symbol, None, err


def prices() -> None:
    symbols = pd.read_parquet(CACHE / "universe.parquet")["Symbol"].unique()
    with ThreadPoolExecutor(WORKERS) as pool:
        got = list(pool.map(_price, symbols))
    ok = [p.rename_axis("Date").reset_index().assign(Symbol=s)
          for s, p, _ in got if p is not None and len(p)]
    pd.concat(ok, ignore_index=True).to_parquet(CACHE / "prices.parquet", index=False)
    status = pd.DataFrame([(s, 0 if p is None else len(p), e) for s, p, e in got],
                          columns=["Symbol", "rows", "error"])
    status.to_parquet(CACHE / "price_status.parquet", index=False)
    print(f"prices: {len(ok)} of {len(symbols)} symbols have data; "
          f"errors {status['error'].value_counts().to_dict()}")


def terminal_halt(p: pd.DataFrame, liquidation: int = 12) -> pd.Timestamp:
    """First day of the suspension that ended in delisting.

    Skips the short liquidation-trading window KRX allows before removal. Without a
    suspension right before it, returns the last trading day.
    """
    p = p.sort_values("Date")
    traded = (p["Volume"] > 0).to_numpy()
    k = len(traded)
    while k > 0 and traded[k - 1] and len(traded) - k < liquidation:
        k -= 1
    if k == 0 or traded[k - 1]:
        return p["Date"].iloc[-1]
    while k > 0 and not traded[k - 1]:
        k -= 1
    return p["Date"].iloc[k]


def halts() -> None:
    u = pd.read_parquet(CACHE / "universe.parquet").dropna(subset=["DelistingDate"])
    u = u[u["Market"].isin(["KOSPI", "KOSDAQ"])]
    u = u[[cause_of(s, x) == "distress" for s, x in zip(u["Symbol"], u["Reason"])]]
    ends = u["DelistingDate"].dt.strftime("%Y-%m-%d")
    with ThreadPoolExecutor(WORKERS) as pool:
        got = list(pool.map(lambda a: _price(*a), zip(u["Symbol"], ends)))
    rows = [(s, terminal_halt(p.rename_axis("Date").reset_index()))
            for s, p, _ in got if p is not None and len(p)]
    pd.DataFrame(rows, columns=["Symbol", "halt_start"]).to_parquet(
        CACHE / "halts.parquet", index=False)
    print(f"halts: {len(rows)} of {len(u)} distress delistings")


def followup() -> None:
    symbols = pd.read_parquet(CACHE / "prices.parquet", columns=["Symbol"])["Symbol"].unique()
    start, end = f"{YEARS[-1] + 1}-01-01", FOLLOWUP_PRICE_END
    with ThreadPoolExecutor(WORKERS) as pool:
        got = list(pool.map(lambda s: _price(s, end, start), symbols))
    ok = [p.rename_axis("Date").reset_index().assign(Symbol=s)
          for s, p, _ in got if p is not None and len(p)]
    pd.concat(ok, ignore_index=True).to_parquet(CACHE / "followup.parquet", index=False)
    print(f"followup: {len(ok)} of {len(symbols)} symbols; "
          f"errors {sum(bool(e) for _, _, e in got)}")


def long_halts(px: pd.DataFrame, days: int = LONG_HALT) -> pd.DataFrame:
    """Start dates of runs of at least `days` consecutive days without trading."""
    px = px.sort_values(["Symbol", "Date"])
    still = px["Volume"] == 0
    run = ((still != still.shift()) | (px["Symbol"] != px["Symbol"].shift())).cumsum()
    g = px[still].groupby(run[still])
    runs = g.agg(Symbol=("Symbol", "first"), start=("Date", "first"), n=("Date", "size"))
    return runs[runs["n"] >= days].reset_index(drop=True)


def _fin_batch(args: tuple[str, int, list[str]]) -> tuple[str, list[dict]]:
    key, fiscal_year, codes = args
    r = _get("fnlttMultiAcnt.json", {"crtfc_key": key, "corp_code": ",".join(codes),
                                     "bsns_year": fiscal_year, "reprt_code": "11011"})
    if r is None:
        return "request failed", []
    body = r.json()
    return body["status"], [{**x, "fiscal_year": fiscal_year} for x in body.get("list", [])]


def financials() -> None:
    uni = pd.read_parquet(CACHE / "universe.parquet")
    key = _dart_key()
    corps = _load_dart_corp_list(key)  # downloaded once, then cached
    corps = corps[corps["stock_code"].isin(uni["Symbol"])]
    codes = sorted(corps["corp_code"].unique())
    batches = [(key, y - 1, codes[i:i + 100]) for y in YEARS for i in range(0, len(codes), 100)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(_fin_batch, batches))
    df = pd.DataFrame([row for _, rows in got for row in rows])
    df = df.merge(corps[["corp_code", "stock_code"]], on="corp_code", suffixes=("_api", ""))
    df.to_parquet(CACHE / "financials.parquet", index=False)
    print(df.groupby("fiscal_year")["corp_code"].nunique().to_dict())
    print("batch status", pd.Series([x for x, _ in got]).value_counts().to_dict())


# ── original filings ─────────────────────────────────────────────────────────
# DART's account API returns the latest amendment. For reports amended after the
# landmark we read the XBRL of the last version filed on or before it.

ITEMS = {"Assets": "assets", "Liabilities": "liabilities", "CurrentAssets": "current_assets",
         "CurrentLiabilities": "current_liabilities", "ProfitLoss": "net_income"}
DART = "https://opendart.fss.or.kr/api/"


def _get(url: str, params: dict) -> requests.Response | None:
    for attempt in range(3):
        try:
            r = requests.get(DART + url, params=params, timeout=40)
            r.raise_for_status()
            return r
        except Exception:  # message would contain the key
            time.sleep(1 + attempt)
    return None


def parse_xbrl(blob: bytes) -> dict:
    """Current-period totals, consolidated if reported, otherwise separate."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    root = ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".xbrl"))))
    ctx = {}
    for c in root.iter("{http://www.xbrl.org/2003/instance}context"):
        members = [(m.get("dimension", "").split(":")[-1], (m.text or "").split(":")[-1])
                   for m in c.iter("{http://xbrl.org/2006/xbrldi}explicitMember")]
        if len(members) != 1 or members[0][0] != "ConsolidatedAndSeparateFinancialStatementsAxis":
            continue
        d = {e.tag.split("}")[1]: (e.text or "").strip() for e in c.iter()}
        end = d.get("instant") or d.get("endDate")
        ctx[c.get("id")] = (members[0][1], end, d.get("startDate"))
    facts = []
    for e in root:
        name = e.tag.split("}")[-1]
        if name in ITEMS and "ifrs" in e.tag and e.get("contextRef") in ctx and e.text:
            facts.append((ITEMS[name], *ctx[e.get("contextRef")], float(e.text)))
    f = pd.DataFrame(facts, columns=["item", "scope", "end", "start", "value"])
    if f.empty:
        return {}
    for scope in ("ConsolidatedMember", "SeparateMember"):
        g = f[f["scope"] == scope]
        if not (g["item"] == "assets").any():
            continue
        end = g.loc[g["item"] == "assets", "end"].max()
        g = g[g["end"] == end].sort_values("start", na_position="first")
        return {"fs_div": "CFS" if scope[0] == "C" else "OFS", "period_end": end,
                **g.drop_duplicates("item").set_index("item")["value"].to_dict()}
    return {}


def _original(args: tuple[str, str, int]) -> dict:
    key, corp, fiscal_year = args
    out = {"corp_code": corp, "fiscal_year": fiscal_year, "status": "no filing"}
    r = _get("list.json", {"crtfc_key": key, "corp_code": corp, "bgn_de": f"{fiscal_year}0401",
                           "end_de": f"{landmark(fiscal_year + 1):%Y%m%d}",
                           "pblntf_detail_ty": "A001",
                           "last_reprt_at": "N", "page_count": 100})
    body = {"status": "request failed"} if r is None else r.json()
    if body["status"] not in ("000", "013"):  # 013 = no data; anything else is an error
        return {**out, "status": f"list error {body['status']}"}
    rows = body.get("list", [])
    rows = [x for x in rows if f"({fiscal_year}." in x["report_nm"]]
    for x in sorted(rows, key=lambda x: x["rcept_no"], reverse=True):
        r = _get("fnlttXbrl.xml", {"crtfc_key": key, "rcept_no": x["rcept_no"],
                                   "reprt_code": "11011"})
        out["status"] = "no xbrl"
        if r is None or r.content[:2] != b"PK":
            if r is None or b"<status>014" not in r.content:  # 014 = file does not exist
                return {**out, "status": "xbrl error"}
            continue
        try:
            got = parse_xbrl(r.content)
        except Exception as exc:
            out["status"] = type(exc).__name__
            continue
        if got:
            return {**out, **got, "rcept_no": x["rcept_no"], "status": "ok"}
    return out


def is_late(f: pd.DataFrame) -> pd.Series:
    """Filed after the landmark that follows the fiscal year."""
    return f["rcept_no"].str[:8] > (f["fiscal_year"] + 1).astype(str) + "1231"


def originals(check: int = 20) -> None:
    f = pd.read_parquet(CACHE / "financials.parquet")
    f = f.drop_duplicates(["corp_code", "fiscal_year"])
    late = is_late(f)
    control = f[~late].groupby("fiscal_year").sample(check, random_state=42)
    todo = pd.concat([f[late].assign(control=False), control.assign(control=True)])
    key = _dart_key()
    with ThreadPoolExecutor(WORKERS) as pool:
        df = pd.DataFrame(list(pool.map(
            _original, [(key, c, y) for c, y in zip(todo["corp_code"], todo["fiscal_year"])])))
    df["control"] = todo["control"].to_numpy()
    df.to_parquet(CACHE / "originals.parquet", index=False)
    print(df.groupby(["control", "status"]).size().to_string())


# ── assemble ─────────────────────────────────────────────────────────────────

NAMES = {"자산총계": "assets", "부채총계": "liabilities", "유동자산": "current_assets",
         "유동부채": "current_liabilities", "당기순이익(손실)": "net_income"}


def api_financials() -> pd.DataFrame:
    f = pd.read_parquet(CACHE / "financials.parquet")
    f = f[f["account_nm"].isin(NAMES)].copy()
    f["item"] = f["account_nm"].map(NAMES)
    f["value"] = pd.to_numeric(f["thstrm_amount"].str.replace(",", ""), errors="coerce")
    f["period_end"] = (f["thstrm_dt"].str.findall(r"\d{4}\.\d{2}\.\d{2}").str[-1]
                       .str.replace(".", "-"))
    f = f.dropna(subset=["value"]).sort_values(["corp_code", "fiscal_year", "fs_div", "ord"])
    f = f.drop_duplicates(["corp_code", "fiscal_year", "fs_div", "item"])
    keys = ["corp_code", "stock_code", "fiscal_year", "fs_div"]
    wide = f.pivot(index=keys, columns="item", values="value").reset_index()
    meta = (f[f["item"] == "assets"][[*keys, "rcept_no", "currency", "period_end"]])
    wide = wide.merge(meta, on=keys)
    return wide.sort_values("fs_div").drop_duplicates(
        ["corp_code", "fiscal_year"]).set_index(["corp_code", "fiscal_year"])


# KRX gives "dissolution" both for mergers and for bankruptcies. Hanjin Shipping was
# declared bankrupt by the court in February 2017; the other dissolutions are mergers.
BANKRUPT = {"117930"}


def revenue() -> pd.Series:
    f = pd.read_parquet(CACHE / "financials.parquet")
    f = f[f["account_nm"] == "매출액"]
    v = pd.to_numeric(f["thstrm_amount"].str.replace(",", ""), errors="coerce")
    return v.groupby([f["corp_code"], f["fiscal_year"]]).max()


def classify(reason: str | None) -> str:
    """Distress unless the KRX reason is a merger, buyout or voluntary exit."""
    if not reason:
        return ""
    if "파산" in reason:
        return "distress"
    other = re.search(r"합병|자회사|상장폐지\s?신청|신청에 의한|해산", reason)
    return "other" if other else "distress"


def cause_of(symbol: str, reason: str | None) -> str:
    return "distress" if symbol in BANKRUPT else classify(reason)


def price_features(p: pd.DataFrame) -> pd.Series:
    p = p.sort_values("Date").tail(N_PRICES)
    traded = p[p["Volume"] > 0]
    r = np.log(traded["Close"]).diff().dropna()
    return pd.Series({
        "price_days": len(p),
        "price_volatility": r.std() * np.sqrt(252) if len(r) >= 60 else np.nan,
        "momentum_12m": (p["Close"].iloc[-1] / p["Close"].iloc[0] - 1
                         if len(p) == N_PRICES else np.nan),
        "halt_share": (p["Volume"] == 0).mean(),
        "halted": int((p["Volume"].tail(5) == 0).all()),
    })


def point_in_time_financials() -> pd.DataFrame:
    import FinanceDataReader as fdr

    api = api_financials()
    orig = pd.read_parquet(CACHE / "originals.parquet")
    orig = orig[~orig["control"] & (orig["status"] == "ok")].set_index(["corp_code", "fiscal_year"])
    items = list(NAMES.values())
    late = is_late(api.reset_index()).to_numpy()
    api["fin_source"] = np.where(late, "missing", "api")
    api.loc[late, items] = np.nan
    cols = [*items, "rcept_no", "period_end"]
    api.loc[orig.index, cols] = orig[cols]
    api.loc[orig.index, "fin_source"] = "original filing"

    # Cross rates through USD: direct CNY/KRW quotes do not go back to 2015.
    def usd_rate(cur: str, end: str) -> float:
        start = pd.Timestamp(end) - pd.Timedelta(days=10)
        return float(fdr.DataReader(f"USD/{cur}", start, end)["Close"].dropna().iloc[-1])

    fx = pd.Series(1.0, index=api.index)
    for (cur, end), g in api[api["currency"] != "KRW"].groupby(["currency", "period_end"]):
        fx[g.index] = usd_rate("KRW", end) / (1.0 if cur == "USD" else usd_rate(cur, end))
    # A firm that listed by merging with a SPAC still reports the shell's accounts for the
    # year before the merger: no revenue, under KRW 40bn of assets, near-zero income.
    assets, roa = api["assets"] * fx, api["net_income"] / api["assets"] * 100
    shell = ~(revenue().reindex(api.index) > 0) & (assets < 40e9) & (roa.abs() < 1.5)
    api = api[~shell]
    print(f"SPAC-shell accounts dropped: {int(shell.sum())} firm-years")
    return pd.DataFrame({
        "log_total_assets": np.log(api["assets"] * fx / 1e6 + 1),
        "debt_ratio": api["liabilities"] / api["assets"] * 100,
        "roa": api["net_income"] / api["assets"] * 100,
        "current_ratio": api["current_assets"] / api["current_liabilities"] * 100,
        "fin_source": api["fin_source"], "fin_period_end": api["period_end"],
        "fin_rcept_no": api["rcept_no"], "stock_code": api["stock_code"],
    }).reset_index().set_index(["stock_code", "fiscal_year"])


def cohort(year: int, u: pd.DataFrame, px: pd.DataFrame, fin: pd.DataFrame,
           runs: pd.DataFrame) -> pd.DataFrame:
    """Firms listed on 31 December of `year`, followed for one year."""
    mark, end = landmark(year), landmark(year + 1)
    px = px[(px["Date"] <= mark) & (px["Date"] > mark - pd.Timedelta(days=400))]
    last = px.groupby("Symbol")["Date"].max()
    u = u[u["Symbol"].isin(last[last > mark - pd.Timedelta(days=10)].index)
          & ~(pd.to_datetime(u["DelistingDate"]) <= mark)].copy()
    # A listing date after the landmark plus earlier prices means a later market
    # transfer: now KOSPI -> was KOSDAQ; now KOSDAQ -> was KONEX.
    moved = u["ListingDate"] > mark
    u["market"] = u["Market"].replace("KOSDAQ GLOBAL", "KOSDAQ")
    u.loc[moved, "market"] = u.loc[moved, "market"].map({"KOSPI": "KOSDAQ", "KOSDAQ": "KONEX"})
    u = u[u["market"].isin(["KOSPI", "KOSDAQ"])]

    feats = px[px["Symbol"].isin(u["Symbol"])].groupby("Symbol")[["Date", "Close", "Volume"]]
    d = u.set_index("Symbol").join(feats.apply(price_features))
    d = d.join(fin.xs(year - 1, level="fiscal_year"))
    out = pd.to_datetime(d["DelistingDate"])
    d["event"] = (out <= end).astype(int)
    causes = [cause_of(x, why) for x, why in zip(d.index, d["Reason"])]
    d["cause"] = np.where(d["event"] == 1, causes, "")
    d["event_distress"] = (d["cause"] == "distress").astype(int)
    d["duration_months"] = (out.where(d["event"] == 1, end) - mark).dt.days / 30.44
    start = d["halt_start"]
    d["event_halt"] = ((start > mark) & (start <= end)).astype(int)
    d["halt_duration_months"] = np.where(
        d["event_halt"] == 1, (start - mark).dt.days / 30.44, d["duration_months"])
    first = runs[(runs["start"] > mark) & (runs["start"] <= end)].groupby("Symbol")["start"].min()
    first = first.reindex(d.index)
    d["event_long_halt"] = first.notna().astype(int)
    d["long_halt_duration_months"] = np.where(
        first.notna(), (first - mark).dt.days / 30.44, d["duration_months"])
    d["seasoned"] = d["price_days"] == N_PRICES
    d["has_financials"] = d["debt_ratio"].notna()
    return d.rename_axis("stock_code").reset_index().assign(landmark=year)


def assemble() -> None:
    u = pd.read_parquet(CACHE / "universe.parquet")
    px = pd.read_parquet(CACHE / "prices.parquet")
    corps = pd.read_parquet(RAW_DIR / "dart_corp_codes.parquet")
    names = corps[corps["stock_code"] != ""].drop_duplicates("stock_code").set_index("stock_code")
    dart_name = u["Symbol"].map(names["corp_name"]).fillna("")
    common = u["Symbol"].str.endswith("0") & u["ListingDate"].notna()
    spac = (u["Name"].str.contains(r"스팩(?:\s*\d|$)|스팩\d*호")
            | dart_name.str.contains("기업인수목적")
            | u["Reason"].fillna("").str.contains("상장예비심사|스팩소멸"))
    fund = (u["Name"].str.contains("리츠|맥쿼리인프라|맵스리얼티")
            | dart_name.str.contains("투자회사|부동산투자|투융자"))
    u = u[common & ~spac & ~fund]
    u = u.merge(pd.read_parquet(CACHE / "halts.parquet"), on="Symbol", how="left")
    fin = point_in_time_financials()
    after = pd.read_parquet(CACHE / "followup.parquet")
    runs = long_halts(pd.concat([px, after], ignore_index=True))
    d = pd.concat([cohort(y, u, px, fin, runs) for y in YEARS], ignore_index=True)
    d = d.rename(columns={"Name": "corp_name", "Industry": "industry", "Reason": "krx_reason",
                          "DelistingDate": "delisting_date"})
    d = d.drop(columns=["Market", "ToSymbol", "ToName", "ListingDate"])
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    d.to_parquet(PROC_DIR / "krx_panel.parquet", index=False)
    use = d[d["seasoned"] & d["has_financials"]]
    active = use[use["halted"] == 0].groupby("landmark")
    print(pd.DataFrame({
        "listed": d.groupby("landmark").size(), "usable": use.groupby("landmark").size(),
        "delisted": use.groupby("landmark")["event"].sum(),
        "distress": use.groupby("landmark")["event_distress"].sum(),
        "distress, trading": active["event_distress"].sum(),
        "halt onset, trading": active["event_halt"].sum(),
        "60-day halt, trading": active["event_long_halt"].sum(),
    }).to_string())


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    stages = (universe, prices, financials, originals, halts, followup, assemble)
    {f.__name__: f for f in stages}[sys.argv[1]]()
