"""Download a small legal corpus (legaldesk.com /documents and /affidavits pages) into data/docs.json.
The pages are third-party content, so docs.json is git-ignored. Run:  python scrape_corpus.py [N]"""
import json, os, re, sys, time
import requests, html2text

SITE = "https://legaldesk.com"
PREFERRED = ["documents/rental-agreement", "documents/general-power-of-attorney",
             "documents/non-disclosure-confidentiality-agreement", "documents/job-offer-and-employment-contract",
             "documents/loan-agreement", "documents/partnership-agreement", "documents/will-in-favour-of-family",
             "documents/gift-deed", "documents/consumer-complaint",
             "affidavits/joint-affidavit-for-registration-of-marriage"]
HDR = {"User-Agent": "Mozilla/5.0 (rag-eval-rerank learning project)"}

def main(n):
    h = html2text.HTML2Text(); h.ignore_images = True; h.body_width = 0
    docs = []
    for p in PREFERRED[:n]:
        url = f"{SITE}/{p}"
        r = requests.get(url, timeout=30, headers=HDR); r.raise_for_status()
        docs.append({"title": p.split("/")[-1].replace("-", " ").title(), "url": url, "content": h.handle(r.text)})
        print("got", url, len(docs[-1]["content"])); time.sleep(1)
    os.makedirs("data", exist_ok=True)
    json.dump(docs, open("data/docs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", len(docs), "documents to data/docs.json")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else len(PREFERRED))
