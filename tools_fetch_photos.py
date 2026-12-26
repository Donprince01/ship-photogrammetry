"""Download reference photos of Turva from Wikimedia Commons and Flickr.

    python tools_fetch_photos.py <out-dir>

* Commons: every file in Category:Turva_(ship,_2014) except known non-Turva files,
  original resolution, via the MediaWiki API. Saved as commons_<name>.
* Flickr: the listed Merivartiomuseo photos of the 2014 Turva (CC BY 2.0), largest
  size found on the photo page. Saved as flickr_<id>.jpg.
Writes <out-dir>/SOURCES.tsv (file, source page, license, author) for attribution.
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "turva-photogrammetry-reference/1.0 (personal 3D modelling project)"}
CATEGORY = "Category:Turva_(ship,_2014)"
EXCLUDE = re.compile(r"Romantika_Stern|Zuiderdam|Barrot|\.webm$|AIRSHOW", re.I)
FLICKR = ["31926343903", "32360542880", "32360550270", "32360550620", "32360551010"]
FLICKR_USER = "141806384@N07"


def get(url, binary=False, tries=6):
    """GET with a polite retry: on HTTP 429 (rate limit) wait and try again."""
    import urllib.error

    for attempt in range(tries):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 20 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s", flush=True)
            time.sleep(wait)


def commons(out, rows):
    api = "https://commons.wikimedia.org/w/api.php"
    q = {"action": "query", "generator": "categorymembers", "gcmtitle": CATEGORY, "gcmtype": "file",
         "gcmlimit": "200", "prop": "imageinfo", "iiprop": "url|size|extmetadata", "format": "json"}
    data = json.loads(get(api + "?" + urllib.parse.urlencode(q)))
    for page in data.get("query", {}).get("pages", {}).values():
        title = page["title"].replace("File:", "").replace(" ", "_")
        if EXCLUDE.search(title) or not title.lower().endswith((".jpg", ".jpeg", ".png")):
            print("skip", title)
            continue
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        dest = out / ("commons_" + re.sub(r"[^\w.\-]", "_", title))
        if not dest.exists():
            dest.write_bytes(get(info["url"], binary=True))
            time.sleep(5)
        rows.append((dest.name, info["descriptionurl"],
                     meta.get("LicenseShortName", {}).get("value", "?"),
                     re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "?")).strip()))
        print(f"commons {info['width']}x{info['height']} {dest.name}")


def flickr(out, rows):
    for pid in FLICKR:
        page_url = f"https://www.flickr.com/photos/{FLICKR_USER}/{pid}/"
        html = get(page_url + "sizes/o/")
        urls = set(re.findall(r"(?:https:)?//live\.staticflickr\.com/[\w/]+?_[\w]+(?:_[okhbc])?\.jpg", html))
        if not urls:
            html = get(page_url)
            urls = set(re.findall(r"(?:https:)?//live\.staticflickr\.com/[\w/]+?_[\w]+(?:_[okhbc])?\.jpg", html))
        rank = {"_o.": 6, "_k.": 5, "_h.": 4, "_b.": 3, "_c.": 2}
        best = max(urls, key=lambda u: max([v for k, v in rank.items() if k in u] or [1]))
        best = "https:" + best if best.startswith("//") else best
        dest = out / f"flickr_{pid}.jpg"
        if not dest.exists():
            dest.write_bytes(get(best, binary=True))
            time.sleep(5)
        rows.append((dest.name, page_url, "CC BY 2.0", "Merivartiomuseo / Rajavartiolaitos"))
        print(f"flickr {pid} <- {best.rsplit('/', 1)[-1]}")


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    commons(out, rows)
    flickr(out, rows)
    (out / "SOURCES.tsv").write_text("file\tsource\tlicense\tauthor\n" +
                                     "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} photos in {out}")


if __name__ == "__main__":
    main(sys.argv[1])

