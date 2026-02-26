#!/usr/bin/env python3
"""Download raw CSV data files from CBS SharePoint shared folder.

Authentication: Microsoft device code flow (CBS work/school account).
Token is cached at ~/.cache/cbs_sharepoint_token.json — login only needed once.

Usage:
    python scripts/download_raw_data.py
"""

import base64
import sys
from datetime import datetime, timezone
from pathlib import Path

import msal
import requests

# SharePoint sharing URL for the raw data folder
SHARE_URL = (
    "https://studentcbs-my.sharepoint.com/:f:/g/personal/maje20bb_student_cbs_dk"
    "/IgCCnAb97vtmS5u1MBXqRyLlAQYRH-P620d8ucZGjGhKaWY?e=Qfwzvd"
)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw_data"
TIMESTAMP_FILE = OUTPUT_DIR / ".last_downloaded"

EXPECTED_FILES = {
    "condominiums_features.csv",
    "sfes_features.csv",
    "sfe_rowhouse_trades.csv",
    "condominium_trades.csv",
    "poi_features.csv",
}

# Microsoft Graph Command Line Tools — public multi-tenant client,
# supports device code flow with delegated Files.Read permissions.
CLIENT_ID = "14d82eec-204b-4c2f-b7e8-296a70dab67e"
AUTHORITY = "https://login.microsoftonline.com/organizations"
SCOPES = ["https://graph.microsoft.com/Files.Read"]
TOKEN_CACHE_PATH = Path.home() / ".cache" / "cbs_sharepoint_token.json"


# ── Authentication ────────────────────────────────────────────────────────────

def _load_cache() -> msal.SerializableTokenCache:
    cache = msal.SerializableTokenCache()
    if TOKEN_CACHE_PATH.exists():
        cache.deserialize(TOKEN_CACHE_PATH.read_text())
    return cache


def _save_cache(cache: msal.SerializableTokenCache) -> None:
    if cache.has_state_changed:
        TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_CACHE_PATH.write_text(cache.serialize())


def get_access_token() -> str:
    cache = _load_cache()
    app = msal.PublicClientApplication(CLIENT_ID, authority=AUTHORITY, token_cache=cache)

    # Try silent refresh first (uses cached token)
    accounts = app.get_accounts()
    result = None
    if accounts:
        result = app.acquire_token_silent(SCOPES, account=accounts[0])

    if not result:
        # Interactive device code flow — user visits a URL and enters a code
        flow = app.initiate_device_flow(scopes=SCOPES)
        if "user_code" not in flow:
            raise RuntimeError(f"Failed to initiate device flow: {flow}")
        print("\n" + flow["message"] + "\n")
        result = app.acquire_token_by_device_flow(flow)

    _save_cache(cache)

    if "access_token" not in result:
        raise RuntimeError(
            f"Authentication failed: {result.get('error_description', result)}"
        )
    return result["access_token"]


# ── Timestamp ────────────────────────────────────────────────────────────────

def read_timestamp() -> datetime:
    """Return the last successful download time, or epoch if never run."""
    if TIMESTAMP_FILE.exists():
        return datetime.fromisoformat(TIMESTAMP_FILE.read_text().strip())
    return datetime.min.replace(tzinfo=timezone.utc)


def write_timestamp() -> None:
    TIMESTAMP_FILE.write_text(datetime.now(timezone.utc).isoformat())


# ── SharePoint / Graph API ────────────────────────────────────────────────────

def encode_share_url(url: str) -> str:
    b64 = base64.b64encode(url.encode()).decode()
    return "u!" + b64.rstrip("=").replace("/", "_").replace("+", "-")


def list_folder(share_url: str, token: str) -> list[dict]:
    encoded = encode_share_url(share_url)
    api_url = f"https://graph.microsoft.com/v1.0/shares/{encoded}/driveItem/children"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    resp = requests.get(api_url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json().get("value", [])


def download_file(download_url: str, dest: Path, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}"}
    with requests.get(download_url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65_536):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:5.1f}%  ({downloaded / 1e6:.1f} MB)", end="", flush=True)
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Authenticating with Microsoft (CBS account)...")
    token = get_access_token()
    print("Authenticated.\n")

    print("Listing SharePoint folder...")
    items = list_folder(SHARE_URL, token)
    csv_items = [i for i in items if i["name"].endswith(".csv")]

    found = {i["name"] for i in csv_items}
    missing = EXPECTED_FILES - found
    if missing:
        print(f"WARNING: expected files not found in folder: {missing}", file=sys.stderr)

    last_run = read_timestamp()
    print(f"Last successful run: {last_run.isoformat() if last_run != datetime.min.replace(tzinfo=timezone.utc) else 'never'}\n")

    for item in csv_items:
        name = item["name"]
        dest = OUTPUT_DIR / name
        modified = datetime.fromisoformat(item["lastModifiedDateTime"])
        if dest.exists() and modified <= last_run:
            print(f"  skip  {name}  (up to date)")
            continue
        reason = "new" if not dest.exists() else "updated on SharePoint"
        print(f"  downloading  {name}  ({reason})")
        url = item.get("@microsoft.graph.downloadUrl")
        if not url:
            print(f"  ERROR: no download URL for {name}", file=sys.stderr)
            continue
        download_file(url, dest, token)
        print(f"  done  {name}")

    write_timestamp()
    print("\nAll files processed.")


if __name__ == "__main__":
    main()
