"""Proxy/SSL-safe Kaggle kernel CLI helper for Windows/corporate proxy environments.

Monkey-patches kagglesdk.kaggle_http_client.KaggleHttpClient._init_session at runtime so
REQUESTS_CA_BUNDLE / SSL_CERT_FILE are honored by the underlying requests.Session, and
exposes status/push/log/list subcommands without modifying site-packages.

Usage:
  python scripts/kaggle/kapi.py status <slug>
  python scripts/kaggle/kapi.py push <kernel_dir>
  python scripts/kaggle/kapi.py log <slug> [--out <json_path>]
  python scripts/kaggle/kapi.py list [--n 15]
"""
import argparse
import json
import os
import re
import sys


def _patch_kaggle_ssl():
    from kagglesdk.kaggle_http_client import KaggleHttpClient

    if getattr(KaggleHttpClient, "_e2d_ssl_patched", False):
        return
    orig_init = KaggleHttpClient._init_session

    def _patched_init(self):
        orig_init(self)
        if self._session is not None:
            ca = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
            if ca and os.path.exists(ca):
                self._session.verify = ca
            self._session.trust_env = True

    KaggleHttpClient._init_session = _patched_init
    KaggleHttpClient._e2d_ssl_patched = True


def _creds():
    cfg_path = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(cfg_path):
        d = json.load(open(cfg_path, encoding="utf-8"))
        return d["username"], d["key"]
    u = os.environ.get("KAGGLE_USERNAME")
    k = os.environ.get("KAGGLE_KEY")
    if u and k:
        return u, k
    raise RuntimeError("Missing ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY")


def _api():
    _patch_kaggle_ssl()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def _slug_parts(slug, default_user):
    if "/" in slug:
        return slug.split("/", 1)
    return default_user, slug


def cmd_status(slug):
    import requests

    u, k = _creds()
    owner, kslug = _slug_parts(slug, u)
    r = requests.get(
        "https://www.kaggle.com/api/v1/kernels/status",
        params={"userName": owner, "kernelSlug": kslug},
        auth=(u, k),
        timeout=30,
    )
    r.raise_for_status()
    d = r.json()
    print(json.dumps({"slug": f"{owner}/{kslug}", "status": d.get("status"), "failureMessage": d.get("failureMessage", "")}))


def cmd_push(folder):
    api = _api()
    resp = api.kernels_push(folder)
    ref = getattr(resp, "ref", None) or getattr(resp, "url", None) or str(resp)
    ver = getattr(resp, "version_number", None) or getattr(resp, "versionNumber", None)
    inv = getattr(resp, "invalid_tags", None)
    err = getattr(resp, "error", None)
    print(json.dumps({"pushed": folder, "ref": str(ref), "version": ver, "error": err, "invalid_tags": inv}, default=str))


def cmd_log(slug, out_path=None):
    import requests

    u, k = _creds()
    owner, kslug = _slug_parts(slug, u)
    r = requests.get(
        "https://www.kaggle.com/api/v1/kernels/output",
        params={"userName": owner, "kernelSlug": kslug},
        auth=(u, k),
        timeout=60,
    )
    r.raise_for_status()
    raw = r.json()
    log_txt = raw.get("log", "") or ""
    try:
        chunks = json.loads(log_txt)
        if isinstance(chunks, list):
            log_txt = "".join(x.get("data", "") for x in chunks)
    except Exception:
        pass

    resjson = {}
    for line in log_txt.splitlines():
        if line.startswith("RESJSON "):
            _, name, js = line.split(" ", 2)
            resjson[name] = json.loads(js)
    m = re.search(r"RESULT score=([\d.]+) std=([\d.]+) time_s=(\d+)", log_txt)
    result_line = None
    if m:
        result_line = {"score": float(m[1]), "std": float(m[2]), "time_s": int(m[3])}

    summary = {
        "slug": f"{owner}/{kslug}",
        "log_chars": len(log_txt),
        "result": result_line,
        "resjson_keys": list(resjson.keys()),
        "resjson": resjson,
        "tail": log_txt[-2000:],
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "tail"}, indent=1))


def cmd_list(n):
    import requests

    u, k = _creds()
    r = requests.get(
        "https://www.kaggle.com/api/v1/kernels/list",
        params={"group": "profile", "pageSize": n, "sortBy": "dateRun"},
        auth=(u, k),
        timeout=30,
    )
    r.raise_for_status()
    for item in r.json():
        ref = item.get("ref", "")
        kslug = ref.split("/")[-1]
        st_r = requests.get(
            "https://www.kaggle.com/api/v1/kernels/status",
            params={"userName": u, "kernelSlug": kslug},
            auth=(u, k),
            timeout=20,
        )
        st = st_r.json().get("status", "?") if st_r.ok else f"http_{st_r.status_code}"
        print(f"{ref} | {item.get('lastRunTime', '')} | {st}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("status")
    ps.add_argument("slug")
    pp = sub.add_parser("push")
    pp.add_argument("folder")
    pl = sub.add_parser("log")
    pl.add_argument("slug")
    pl.add_argument("--out", default=None)
    pli = sub.add_parser("list")
    pli.add_argument("--n", type=int, default=15)
    a = p.parse_args()
    if a.cmd == "status":
        cmd_status(a.slug)
    elif a.cmd == "push":
        cmd_push(a.folder)
    elif a.cmd == "log":
        cmd_log(a.slug, a.out)
    elif a.cmd == "list":
        cmd_list(a.n)


if __name__ == "__main__":
    main()
