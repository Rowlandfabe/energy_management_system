"""
01_download_data.py - Data preparation, step 1: download the BDG2 dataset.

Downloads three files from the Building Data Genome Project 2
(Miller et al., 2020) into data/raw/:
  - metadata.csv            building details (type, floor area, site)
  - weather.csv             hourly weather for each site
  - electricity_cleaned.csv hourly electricity readings (about 175 MB)

Run it once:  python 01_download_data.py
If a file already exists it is skipped, so you can safely run it again.
"""
import urllib.request

import config


def download(name, url):
    target = config.RAW_DIR / name
    if target.exists():
        print(f"  {name}: already downloaded, skipping")
        return
    print(f"  {name}: downloading... (this can take a few minutes)")
    temp = target.with_suffix(".part")               # download to a temporary name first
    urllib.request.urlretrieve(url, temp)
    temp.rename(target)                              # only rename once the download is complete
    size_mb = target.stat().st_size / 1_000_000
    print(f"  {name}: done ({size_mb:.1f} MB)")


def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading BDG2 files into", config.RAW_DIR)
    for name, url in config.BDG2_FILES.items():
        download(name, url)
    print("All files ready.")


if __name__ == "__main__":
    main()
