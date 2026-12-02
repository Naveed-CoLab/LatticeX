"""Insider trading from the SEC: open-market purchases and sales by a company's own officers and directors.

    python -m src.ingest.insiders              download every quarter since 2006 (resumable), then build the table
    python -m src.ingest.insiders --combine    only rebuild data/clean/insider_trades.parquet from the downloads

Why: officers and directors must report every trade in their company's shares on Form 4 within two business days.
Published research finds that stocks their insiders BUY on the open market tend to beat the market for a few weeks
(Lakonishok & Lee 2001; Cohen, Malloy & Pomorski 2012); sales say much less, since insiders sell for many reasons.

Source: the SEC's "Insider Transactions Data Sets" (Forms 3, 4, 5 as filed, one zip per quarter, January 2006 on;
free, official, allowed for commercial use). https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
Needs SEC_USER_AGENT in .env, like the other SEC downloads. About 80 zips of 5-15 MB each.

Output data/clean/insider_trades.parquet, one row per reported purchase or sale of common shares:
  accession, filed (date the form reached the SEC), trans_date, issuer_cik, symbol (issuer's ticker as filed),
  owner_cik, insider (True = officer or director; False = only a 10% holder or other), code (P buy / S sell),
  shares, price, value (shares x price, US$).
The FILING date is what the features use: a trade becomes public when the form is filed, not when it happened.
The quarterly sets lag by up to three months, so daily use would need the SEC's daily Form 4 feed (not built yet).
"""
import argparse
import io
import zipfile

import pandas as pd

from src.config import path

BASES = ("https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/",
         "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/")
FIRST = pd.Period("2006Q1", "Q")
RAW = "insiders"


def quarters(last: pd.Period | None = None) -> list:
    last = last or (pd.Timestamp.today().to_period("Q") - 1)
    return [f"{q.year}q{q.quarter}" for q in pd.period_range(FIRST, last, freq="Q")]


def _table(z: zipfile.ZipFile, name: str, cols: list) -> pd.DataFrame:
    hit = [n for n in z.namelist() if n.upper().split("/")[-1].startswith(name) and n.lower().endswith((".tsv", ".txt"))]
    if not hit:
        return pd.DataFrame(columns=cols)
    with z.open(hit[0]) as f:
        df = pd.read_csv(f, sep="\t", dtype=str, encoding="utf-8", on_bad_lines="skip", low_memory=False)
    df.columns = [c.upper() for c in df.columns]
    return df.reindex(columns=cols)


def parse_zip(data: bytes) -> pd.DataFrame:
    """One quarterly zip -> purchases and sales of non-derivative shares, one row per transaction."""
    z = zipfile.ZipFile(io.BytesIO(data))
    sub = _table(z, "SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "ISSUERTRADINGSYMBOL", "DOCUMENT_TYPE"])
    own = _table(z, "REPORTINGOWNER", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
    tr = _table(z, "NONDERIV_TRANS", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                      "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    sub = sub[sub["DOCUMENT_TYPE"].astype(str).str.strip().str.upper().isin(["4", "4/A", "5", "5/A"])]
    rel = own.assign(insider=own["RPTOWNER_RELATIONSHIP"].fillna("").str.upper().str.contains("OFFICER|DIRECTOR"))
    rel = rel.groupby("ACCESSION_NUMBER").agg(owner_cik=("RPTOWNERCIK", "first"), insider=("insider", "max")).reset_index()
    m = tr.merge(sub, on="ACCESSION_NUMBER").merge(rel, on="ACCESSION_NUMBER", how="left")
    out = pd.DataFrame({
        "accession": m["ACCESSION_NUMBER"],
        "filed": pd.to_datetime(m["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
        "trans_date": pd.to_datetime(m["TRANS_DATE"], format="%d-%b-%Y", errors="coerce"),
        "issuer_cik": pd.to_numeric(m["ISSUERCIK"], errors="coerce"),
        "symbol": m["ISSUERTRADINGSYMBOL"].fillna("").str.strip().str.upper().str.replace(".", "-", regex=False),
        "owner_cik": pd.to_numeric(m["owner_cik"], errors="coerce"),
        "insider": m["insider"].fillna(False).astype(bool),
        "code": m["TRANS_CODE"],
        "shares": pd.to_numeric(m["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(m["TRANS_PRICEPERSHARE"], errors="coerce"),
    })
    out["value"] = out["shares"] * out["price"]
    return out.dropna(subset=["filed", "issuer_cik", "shares"]).reset_index(drop=True)


def download(qs: list, get=None, refresh_last: bool = True) -> list:
    """Save each quarter's zip under data/raw/insiders/ (skips quarters already saved, except the newest)."""
    from src.ingest.edgar import _get
    get = get or _get
    folder = path("raw") / RAW
    folder.mkdir(parents=True, exist_ok=True)
    done = []
    for i, q in enumerate(qs):
        f = folder / f"{q}_form345.zip"
        if f.exists() and f.stat().st_size > 0 and not (refresh_last and i == len(qs) - 1):
            done.append(f)
            continue
        for base in BASES:
            r = get(base + f"{q}_form345.zip")
            if getattr(r, "status_code", 200) == 200 and r.content[:2] == b"PK":
                f.write_bytes(r.content)
                print(f"  {q}: {len(r.content) / 1e6:.1f} MB", flush=True)
                done.append(f)
                break
        else:
            print(f"  {q}: not published (yet)", flush=True)
    return done


def combine() -> pd.DataFrame:
    files = sorted((path("raw") / RAW).glob("*_form345.zip"))
    if not files:
        raise SystemExit("No downloads in data/raw/insiders. Run: python -m src.ingest.insiders")
    parts = []
    for f in files:
        parts.append(parse_zip(f.read_bytes()))
    t = pd.concat(parts, ignore_index=True)
    # the same trade can appear in a form and in its amendment: keep the earliest filing of it
    key = ["issuer_cik", "owner_cik", "trans_date", "code", "shares", "price"]
    t = t.sort_values("filed").drop_duplicates(key, keep="first").sort_values(["issuer_cik", "filed"]).reset_index(drop=True)
    out = path("clean") / "insider_trades.parquet"
    t.to_parquet(out, index=False)
    buys = t[(t["code"] == "P") & t["insider"]]
    print(f"Saved {len(t):,} purchases and sales ({len(buys):,} open-market purchases by officers or directors), "
          f"{t['issuer_cik'].nunique():,} companies, filed {t['filed'].min():%b %Y} to {t['filed'].max():%b %Y} -> {out}")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--combine", action="store_true", help="only rebuild the table from the saved downloads")
    a = ap.parse_args()
    if not a.combine:
        qs = quarters()
        print(f"Downloading {len(qs)} quarterly insider-trading files from the SEC ({qs[0]} to {qs[-1]})", flush=True)
        download(qs)
    combine()
