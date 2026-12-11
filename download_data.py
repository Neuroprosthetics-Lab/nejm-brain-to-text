"""
Run this file to download data from Dryad and unzip the zip files. Downloaded files end
up in this repostitory's data/ directory.

Dryad requires a bearer token for file downloads through its API. Log in to Dryad,
create an API account on your "My account" page (see
https://github.com/datadryad/dryad-app/blob/main/documentation/apis/api_accounts.md),
and set its credentials as environment variables before running this script:

export DRYAD_CLIENT_ID=...
export DRYAD_CLIENT_SECRET=...

(or set DRYAD_TOKEN to a token you already have). Without credentials, download the
files from the Dryad website instead (see the README).

First create the b2txt25 conda environment. Then in a Terminal, at this repository's
top-level directory (nejm-brain-to-text/), run:

conda activate b2txt25
python download_data.py
"""

import sys
import os
import urllib.error
import urllib.parse
import urllib.request
import json
import zipfile


DRYAD_ROOT = "https://datadryad.org"


########################################################################################
#
# Helpers.
#
########################################################################################


def display_progress_bar(block_num, block_size, total_size, message=""):
    """"""
    bytes_downloaded_so_far = block_num * block_size
    MB_downloaded_so_far = bytes_downloaded_so_far / 1e6
    MB_total = total_size / 1e6
    sys.stdout.write(
        f"\r{message}\t\t{MB_downloaded_so_far:.1f} MB / {MB_total:.1f} MB"
    )
    sys.stdout.flush()


def get_dryad_token():
    """Return a Dryad API bearer token from DRYAD_TOKEN, or fetch one with
    DRYAD_CLIENT_ID and DRYAD_CLIENT_SECRET."""
    token = os.environ.get("DRYAD_TOKEN")
    if token:
        return token

    client_id = os.environ.get("DRYAD_CLIENT_ID")
    client_secret = os.environ.get("DRYAD_CLIENT_SECRET")
    if not (client_id and client_secret):
        sys.exit(
            "Dryad requires a bearer token for file downloads. Set DRYAD_CLIENT_ID and "
            "DRYAD_CLIENT_SECRET (or DRYAD_TOKEN) and run again; see the top of "
            "download_data.py. Or download the files from the Dryad website instead."
        )

    body = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "grant_type": "client_credentials",
        }
    ).encode()
    request = urllib.request.Request(
        f"{DRYAD_ROOT}/oauth/token",
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read().decode())["access_token"]
    except urllib.error.HTTPError as e:
        sys.exit(
            f"Dryad rejected the client credentials (HTTP {e.code}). "
            "Check DRYAD_CLIENT_ID and DRYAD_CLIENT_SECRET."
        )


def download_file(url, filepath, token, message=""):
    """Download url to filepath with a progress bar.

    Dryad answers with a redirect to a pre-signed storage URL. The token is added as
    an unredirected header so it is only sent to Dryad: the storage server rejects
    requests that carry it.
    """
    request = urllib.request.Request(url)
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            sys.exit(
                "Dryad refused the download (HTTP 401). The token may be invalid or "
                "expired; check DRYAD_CLIENT_ID and DRYAD_CLIENT_SECRET (or "
                "DRYAD_TOKEN)."
            )
        raise

    block_size = 1024 * 1024
    total_size = int(response.headers.get("Content-Length", -1))
    with response, open(filepath, "wb") as f:
        block_num = 0
        while True:
            block = response.read(block_size)
            if not block:
                break
            f.write(block)
            block_num += 1
            display_progress_bar(block_num, block_size, total_size, message=message)


########################################################################################
#
# Main function.
#
########################################################################################


def main():
    """"""
    DRYAD_DOI = "10.5061/dryad.dncjsxm85"

    ## Make sure the command is being run from the right place and we can see the data/
    ## directory.

    DATA_DIR = "data/"
    data_dirpath = os.path.abspath(DATA_DIR)
    assert os.getcwd().endswith(
        "nejm-brain-to-text"
    ), f"Please run the download command from the nejm-brain-to-text directory (instead of {os.getcwd()})"
    assert os.path.exists(
        data_dirpath
    ), "Cannot find the data directory to download into."

    ## Dryad needs a bearer token for file downloads (fails early if none is set).

    token = get_dryad_token()

    ## Get the list of files from the latest version on Dryad.

    urlified_doi = DRYAD_DOI.replace("/", "%2F")

    versions_url = f"{DRYAD_ROOT}/api/v2/datasets/doi:{urlified_doi}/versions"
    with urllib.request.urlopen(versions_url) as response:
        versions_info = json.loads(response.read().decode())

    files_url_path = versions_info["_embedded"]["stash:versions"][-1]["_links"][
        "stash:files"
    ]["href"]
    files_url = f"{DRYAD_ROOT}{files_url_path}"
    with urllib.request.urlopen(files_url) as response:
        files_info = json.loads(response.read().decode())

    file_infos = files_info["_embedded"]["stash:files"]

    ## Download each file into the data directory (and unzip for certain files).

    for file_info in file_infos:
        filename = file_info["path"]

        if filename == "README.md":
            continue

        download_path = file_info["_links"]["stash:download"]["href"]
        download_url = f"{DRYAD_ROOT}{download_path}"

        download_to_filepath = os.path.join(data_dirpath, filename)

        download_file(
            download_url,
            download_to_filepath,
            token,
            message=f"Downloading {filename}",
        )
        sys.stdout.write("\n")

        # If this file is a zip file, unzip it into the data directory.

        if file_info["mimeType"] == "application/zip":
            print(f"Extracting files from {filename} ...")
            with zipfile.ZipFile(download_to_filepath, "r") as zf:
                zf.extractall(data_dirpath)

    print(f"\nDownload complete. See data files in {data_dirpath}\n")


if __name__ == "__main__":
    main()
