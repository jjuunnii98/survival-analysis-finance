"""Point-in-time cohort of KOSPI/KOSDAQ firms listed on 2020-12-31.

Stages (cached under data/raw/cohort2020/; `prices` and `financials` can run in parallel):
    python -m src.data.build_cohort universe
    python -m src.data.build_cohort prices
    python -m src.data.build_cohort financials   # needs DART_API_KEY
    python -m src.data.build_cohort originals    # needs DART_API_KEY; after financials
    python -m src.data.build_cohort assemble     # writes data/processed/krx_cohort2020.parquet

Covariates use only information available on the landmark date: prices up to
2020-12-31 and FY2019 annual reports. Follow-up ends 2023-12-31.
"""
from __future__ import annotations

import io
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.data.build_dataset import PROC_DIR, RAW_DIR, _dart_key

LANDMARK = pd.Timestamp("2020-12-31")
FOLLOWUP_END = pd.Timestamp("2023-12-31")
PRICE_START = "2019-12-01"
FISCAL_YEAR = 2019
CACHE = RAW_DIR / "cohort2020"
WORKERS = 6


def universe() -> None:
    """Candidates: every common share that may have been listed on the landmark date.

    Firms whose recorded listing date is missing or later are kept as candidates,
    because a market transfer can reset that date; prices settle the question.
    """
    import FinanceDataReader as fdr

    now = fdr.StockListing("KRX-DESC").rename(columns={"Code": "Symbol"})
    now = now[["Symbol", "Name", "Market", "Industry", "ListingDate"]]
    gone = fdr.StockListing("KRX-DELISTING")
    gone = gone[(gone["SecuGroup"] == "주권") & (gone["Kind"] == "보통주")]
    gone = gone[pd.to_datetime(gone["DelistingDate"]) > LANDMARK]
    gone = gone[["Symbol", "Name", "Market", "Industry", "ListingDate",
                 "DelistingDate", "Reason", "ToSymbol", "ToName"]]
    df = pd.concat([now, gone], ignore_index=True)
    df["Symbol"] = df["Symbol"].astype(str).str.zfill(6)
    df.to_parquet(CACHE / "universe.parquet", index=False)
    print(f"universe: {len(now)} current + {len(gone)} delisted after landmark")


def _price(symbol: str) -> tuple[str, pd.DataFrame | None, str]:
    import FinanceDataReader as fdr

    err = ""
    for attempt in range(3):
        try:
            p = fdr.DataReader(symbol, PRICE_START, str(LANDMARK.date()))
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


def _fin_batch(args: tuple[str, list[str]]) -> tuple[str, list[dict]]:
    key, codes = args
    for attempt in range(3):
        try:
            r = requests.get(
                "https://opendart.fss.or.kr/api/fnlttMultiAcnt.json",
                params={"crtfc_key": key, "corp_code": ",".join(codes),
                        "bsns_year": FISCAL_YEAR, "reprt_code": "11011"},
                timeout=40)
            r.raise_for_status()
            body = r.json()
            return body["status"], body.get("list", [])
        except Exception as exc:  # never print the message: it contains the key
            err = type(exc).__name__
            time.sleep(2 + attempt)
    return err, []


def financials() -> None:
    uni = pd.read_parquet(CACHE / "universe.parquet")
    corps = pd.read_parquet(RAW_DIR / "dart_corp_codes.parquet")
    corps = corps[corps["stock_code"].isin(uni["Symbol"])]
    codes = sorted(corps["corp_code"].unique())
    key = _dart_key()
    batches = [(key, codes[i:i + 100]) for i in range(0, len(codes), 100)]
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(_fin_batch, batches))
    df = pd.DataFrame([row for _, rows in got for row in rows])
    df = df.merge(corps[["corp_code", "stock_code"]], on="corp_code", suffixes=("_api", ""))
    df.to_parquet(CACHE / "financials.parquet", index=False)
    print(f"financials: {df['corp_code'].nunique()} of {len(codes)} firms; "
          f"batch status {pd.Series([s for s, _ in got]).value_counts().to_dict()}")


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


def _original(args: tuple[str, str]) -> dict:
    key, corp = args
    out = {"corp_code": corp, "status": "no filing"}
    r = _get("list.json", {"crtfc_key": key, "corp_code": corp, "bgn_de": "20190401",
                           "end_de": f"{LANDMARK:%Y%m%d}", "pblntf_detail_ty": "A001",
                           "last_reprt_at": "N", "page_count": 100})
    rows = [] if r is None else r.json().get("list", [])
    rows = [x for x in rows if f"({FISCAL_YEAR}." in x["report_nm"]]
    for x in sorted(rows, key=lambda x: x["rcept_no"], reverse=True):
        r = _get("fnlttXbrl.xml", {"crtfc_key": key, "rcept_no": x["rcept_no"],
                                   "reprt_code": "11011"})
        out["status"] = "no xbrl"
        if r is None or r.content[:2] != b"PK":
            continue
        try:
            got = parse_xbrl(r.content)
        except Exception as exc:
            out["status"] = type(exc).__name__
            continue
        if got:
            return {**out, **got, "rcept_no": x["rcept_no"], "status": "ok"}
    return out


def originals(check: int = 60) -> None:
    f = pd.read_parquet(CACHE / "financials.parquet").drop_duplicates("corp_code")
    late = f["rcept_no"].str[:8] > f"{LANDMARK:%Y%m%d}"
    control = f[~late].sample(check, random_state=42)["corp_code"]
    key = _dart_key()
    todo = [(key, c) for c in [*f[late]["corp_code"], *control]]
    with ThreadPoolExecutor(4) as pool:
        df = pd.DataFrame(list(pool.map(_original, todo)))
    df["control"] = df["corp_code"].isin(control)
    df.to_parquet(CACHE / "originals.parquet", index=False)
    print(df.groupby("control")["status"].value_counts().to_string())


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
    f = f.dropna(subset=["value"]).sort_values(["corp_code", "fs_div", "ord"])
    f = f.drop_duplicates(["corp_code", "fs_div", "item"])
    keys = ["corp_code", "stock_code", "fs_div"]
    wide = f.pivot(index=keys, columns="item", values="value").reset_index()
    meta = (f[f["item"] == "assets"][[*keys, "rcept_no", "currency", "period_end"]])
    wide = wide.merge(meta, on=keys)
    return wide.sort_values("fs_div").drop_duplicates("corp_code").set_index("corp_code")


def classify(reason: str | None) -> str:
    """Distress unless the KRX reason is a merger, buyout or voluntary exit."""
    if not reason:
        return ""
    if "파산" in reason:
        return "distress"
    return "other" if re.search("합병|자회사|상장폐지 신청|해산", reason) else "distress"


def price_features(p: pd.DataFrame) -> pd.Series:
    p = p.sort_values("Date").tail(253)
    traded = p[p["Volume"] > 0]
    r = np.log(traded["Close"]).diff().dropna()
    return pd.Series({
        "price_days": len(p),
        "price_volatility": r.std() * np.sqrt(252) if len(r) >= 60 else np.nan,
        "momentum_12m": p["Close"].iloc[-1] / p["Close"].iloc[0] - 1 if len(p) == 253 else np.nan,
        "halt_share": (p["Volume"] == 0).mean(),
        "halted": int((p["Volume"].tail(5) == 0).all()),
    })


def assemble() -> None:
    import FinanceDataReader as fdr

    u = pd.read_parquet(CACHE / "universe.parquet")
    px = pd.read_parquet(CACHE / "prices.parquet")
    corps = pd.read_parquet(RAW_DIR / "dart_corp_codes.parquet")
    steps = [("candidates", len(u))]
    u = u[u["Symbol"].isin(px["Symbol"])]
    steps.append(("traded in Dec 2020", len(u)))
    u = u[u["Symbol"].str.endswith("0") & u["ListingDate"].notna()]
    steps.append(("common shares", len(u)))
    # A listing date after the landmark plus earlier prices means a later market
    # transfer: now KOSPI -> was KOSDAQ; now KOSDAQ -> was KONEX.
    moved = u["ListingDate"] > LANDMARK
    u["market"] = u["Market"].replace("KOSDAQ GLOBAL", "KOSDAQ")
    u.loc[moved, "market"] = u.loc[moved, "market"].map({"KOSPI": "KOSDAQ", "KOSDAQ": "KONEX"})
    u = u[u["market"] != "KONEX"]
    steps.append(("KOSPI/KOSDAQ on landmark", len(u)))
    names = corps[corps["stock_code"] != ""].drop_duplicates("stock_code").set_index("stock_code")
    u["corp_code"] = u["Symbol"].map(names["corp_code"])
    dart_name = u["Symbol"].map(names["corp_name"]).fillna("")
    spac = (u["Name"].str.contains(r"스팩(?:\s*\d|$)|스팩\d*호")
            | dart_name.str.contains("기업인수목적")
            | u["Reason"].fillna("").str.contains("상장예비심사|스팩소멸"))
    fund = (u["Name"].str.contains("리츠|맥쿼리인프라|맵스리얼티")
            | dart_name.str.contains("투자회사|부동산투자|투융자"))
    u = u[~spac & ~fund]
    steps.append(("excluding SPACs and funds", len(u)))

    api = api_financials()
    orig = pd.read_parquet(CACHE / "originals.parquet")
    orig = orig[~orig["control"]].set_index("corp_code")
    late = api["rcept_no"].str[:8] > f"{LANDMARK:%Y%m%d}"
    items = list(NAMES.values())
    api["source"] = "api"
    api.loc[late, items] = np.nan
    api.loc[late, "source"] = "missing"
    ok = orig[orig["status"] == "ok"]
    idx = api.index.intersection(ok.index)
    api.loc[idx, [*items, "rcept_no", "period_end"]] = ok.loc[idx, [*items, "rcept_no", "period_end"]]
    api.loc[idx, "source"] = "original filing"
    rate = {"KRW": 1.0}
    for cur in set(api["currency"]) - {"KRW"}:
        rate[cur] = float(fdr.DataReader(f"{cur}/KRW", "2019-12-20", "2019-12-31")["Close"].iloc[-1])
    fx = api["currency"].map(rate)
    fin = pd.DataFrame({
        "log_total_assets": np.log(api["assets"] * fx / 1e6 + 1),
        "debt_ratio": api["liabilities"] / api["assets"] * 100,
        "roa": api["net_income"] / api["assets"] * 100,
        "current_ratio": api["current_assets"] / api["current_liabilities"] * 100,
        "fin_source": api["source"], "fin_period_end": api["period_end"],
        "fin_rcept_no": api["rcept_no"], "stock_code": api["stock_code"]})
    fin = fin.set_index("stock_code")

    feats = px[px["Symbol"].isin(u["Symbol"])].groupby("Symbol")[["Date", "Close", "Volume"]]
    d = u.set_index("Symbol").join(feats.apply(price_features)).join(fin)
    out = pd.to_datetime(d["DelistingDate"])
    d["event"] = (out <= FOLLOWUP_END).astype(int)
    d["cause"] = np.where(d["event"] == 1, d["Reason"].map(classify), "")
    d["event_distress"] = (d["cause"] == "distress").astype(int)
    d["duration_months"] = (out.where(d["event"] == 1, FOLLOWUP_END) - LANDMARK).dt.days / 30.44
    d["seasoned"] = d["price_days"] == 253
    d["has_financials"] = d["debt_ratio"].notna()
    d = d.rename(columns={"Name": "corp_name", "Industry": "industry", "Reason": "krx_reason",
                          "DelistingDate": "delisting_date"}).rename_axis("stock_code")
    d = d.drop(columns=["Market", "ToSymbol", "ToName", "ListingDate"]).reset_index()
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    d.to_parquet(PROC_DIR / "krx_cohort2020.parquet", index=False)
    steps += [("12 months of prices", int(d["seasoned"].sum())),
              ("... and FY2019 financials", int((d["seasoned"] & d["has_financials"]).sum()))]
    print("\n".join(f"{n:6,d}  {k}" for k, n in steps))
    print("fx", rate)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    {"universe": universe, "prices": prices, "financials": financials,
     "originals": originals, "assemble": assemble}[sys.argv[1]]()
