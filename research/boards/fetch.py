"""按需读取公开的历史行情与申万行业变更，原始文件保存在仓库外。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
from threading import local
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
HOT = ROOT / "hot_stock_model/data"
STATE = local()


def all_codes():
    return [p+str(i).zfill(3) for p in ("sh600","sh601","sh603","sz000","sz002","sz300")
            for i in range(1000)]


def sample():
    rng = random.Random(2021)
    codes = sorted(p+str(i).zfill(3) for p in ("sh600","sh601","sh603","sz000","sz002","sz300")
                   for i in rng.sample(range(1000),250))
    rng.shuffle(codes)
    return codes


def industries():
    x = pd.read_csv(ROOT/"research/selection/results/candidates.csv")
    x = x[x.高于20 & (x.启动换手<=10) & (x.回踩换手<=3)]
    events = pd.read_csv(HOT/"double_zt_events.csv")
    days = pd.read_csv(HOT/"hs300_benchmark.csv").date.tolist()

    def peers(col, n):
        dates = {d for t in x[col].unique() for d in days[days.index(t)-n:days.index(t)+1]}
        return set(events[events.trigger_date.isin(dates) & (events.gap_days==1)].symbol)
    target, recent, prior = set(x.代码), peers("信号日",2), peers("启动日",3)
    return sorted(target)+sorted(recent-target)+sorted(prior-target-recent)


def fetch(kind, dest, code):
    f = dest/(code+".gz")
    if f.exists():
        return "cached"
    try:
        if kind=="industry":
            import akshare as ak
            d = ak.stock_industry_change_cninfo(symbol=code[2:],start_date="19900101",end_date="20261225")
            if not d.证券代码.astype(str).str.zfill(6).eq(code[2:]).all():
                return "mismatch"
            rows = d[d.分类标准编码.astype(str)=="008003"][["变更日期","行业编码","行业门类"]]
            rows = rows.astype(str).values.tolist()
        else:
            if not hasattr(STATE,"session"):
                STATE.session = requests.Session()
            url = ("https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
                   f"?_var=kline_day&param={code},day,2021-01-01,2023-12-31,900,")
            r = STATE.session.get(url,timeout=15)
            r.raise_for_status()
            rows = json.loads(r.text.split("=",1)[1])["data"][code]["day"]
            if len(rows)<10:
                return "short"
        f.write_bytes(gzip.compress(json.dumps(rows,ensure_ascii=False).encode()))
        return "ok" if rows else "empty"
    except Exception as err:
        return type(err).__name__
    finally:
        time.sleep(.3)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["industry","prices"])
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    codes = industries() if args.kind=="industry" else all_codes()
    counts = Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for i in range(0,len(codes),50):
            batch = list(pool.map(lambda c:fetch(args.kind,args.dest,c),codes[i:i+50]))
            counts.update(batch)
            print(i+len(batch), counts, flush=True)
            if len(batch)==50 and not set(batch).intersection({"ok","cached"}):
                break
