"""
scraper_engine.py
=================
MCA Final Project  ─  Automated Information Extraction and Summarization
                       using BERT & T5
"""

import re
import sys
import time
import logging
import warnings
import urllib.parse
from datetime import datetime, timezone
from typing import Optional

warnings.filterwarnings("ignore")

import requests
import pandas as pd
import feedparser
from googlenewsdecoder import gnewsdecoder
import trafilatura
from bs4 import BeautifulSoup

from keybert import KeyBERT
from transformers import pipeline as hf_pipeline
from textblob import TextBlob
from duckduckgo_search import DDGS
from youtube_comment_downloader import YoutubeCommentDownloader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("scraper_engine")

GNEWS_RSS_TPL = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"
MAX_SUMMARIZER_TOKENS = 500
KW_TOP_N     = 5       
KW_NGRAM_MAX = 3       
YT_MAX_VIDEOS    = 3   
YT_MAX_COMMENTS  = 50  
REDDIT_MAX_POSTS = 5   

DELAY_BETWEEN_ARTICLES = 2.0
DELAY_BETWEEN_SOCIALS  = 1.5

_kw_model: Optional[KeyBERT]    = None
_summarizer                     = None   

def _get_kw_model() -> KeyBERT:
    global _kw_model
    if _kw_model is None:
        log.info("Loading KeyBERT (sentence-transformers) …")
        _kw_model = KeyBERT()
        log.info("KeyBERT ready.")
    return _kw_model

def _get_summarizer():
    global _summarizer
    if _summarizer is None:
        log.info("Loading summarisation pipeline: %s …", SUMMARIZER_MODEL)
        _summarizer = hf_pipeline(
            "summarization",
            model=SUMMARIZER_MODEL,
            tokenizer=SUMMARIZER_MODEL,
            device=-1,          
        )
        log.info("Summarisation pipeline ready.")
    return _summarizer

def extract_article_text(url: str) -> str:
    clean_text = ""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            extracted = trafilatura.extract(
                downloaded, include_comments=False, include_tables=False, no_fallback=False,
            )
            if extracted and len(extracted.strip()) >= 200:
                clean_text = extracted.strip()
    except Exception as exc:
        log.warning("  Trafilatura failed for %s: %s", url, exc)

    if not clean_text:
        try:
            resp = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "figure"]):
                tag.decompose()
            paragraphs = soup.find_all("p")
            raw = " ".join(p.get_text(separator=" ", strip=True) for p in paragraphs)
            raw = re.sub(r"\s+", " ", raw).strip()
            if len(raw) >= 200:
                clean_text = raw
        except Exception as exc:
            log.warning("  BS4 fallback failed for %s: %s", url, exc)

    if clean_text:
        words = clean_text.split()
        if len(words) > MAX_SUMMARIZER_TOKENS:
            clean_text = " ".join(words[:MAX_SUMMARIZER_TOKENS])

    return clean_text

def analyze_intelligence(text_content: str) -> dict:
    result = {
        "topic": "Unknown", "keywords": "", "ai_summary": "",
        "dominant_sentiment": "Neutral", "polarity_score": 0.0,
    }
    if not text_content or len(text_content.strip()) < 50:
        return result

    try:
        kw_model = _get_kw_model()
        raw_keywords = kw_model.extract_keywords(
            text_content, keyphrase_ngram_range=(1, KW_NGRAM_MAX),
            stop_words="english", use_mmr=True, diversity=0.5, top_n=KW_TOP_N,
        )
        if raw_keywords:
            result["topic"] = raw_keywords[0][0]          
            result["keywords"] = ", ".join(kw for kw, _ in raw_keywords)
    except Exception as exc:
        log.warning("  KeyBERT failed: %s", exc)

    try:
        summarizer = _get_summarizer()
        word_count = len(text_content.split())
        max_new = min(150, max(40, word_count // 3))
        min_new = min(40,  max(15, word_count // 6))

        summary_out = summarizer(
            text_content, max_length=max_new, min_length=min_new,
            do_sample=False, truncation=True,
        )
        result["ai_summary"] = summary_out[0]["summary_text"].strip()
    except Exception as exc:
        log.warning("  Abstractive model failed: %s — using Regex fallback.", exc)
        _SENT_RE = re.compile(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s")
        sentences = _SENT_RE.split(text_content.strip())
        sentences = [s.strip() for s in sentences if len(s.strip()) >= 20]
        result["ai_summary"] = " ".join(sentences[:3]) if sentences else text_content[:300]

    # --- Sentiment Analysis with Fatal Keyword Override ---
    try:
        blob = TextBlob(text_content)
        polarity = blob.sentiment.polarity
        
        text_lower = text_content.lower()
        fatal_keywords = [
            "murder", "killed", "dead", "death", "assassinated", 
            "stabbing", "shooting", "homicide", "massacre", "fatal",
            "tragedy", "victim", "corpse", "slain"
        ]
        
        if any(word in text_lower for word in fatal_keywords):
            log.info("  [Sentiment] Fatal keywords detected! Applying negative penalty.")
            polarity = min(polarity - 0.4, -0.15)
            
        result["polarity_score"] = round(polarity, 4)

        if polarity > 0.10: result["dominant_sentiment"] = "Positive"
        elif polarity < -0.10: result["dominant_sentiment"] = "Negative"
        else: result["dominant_sentiment"] = "Neutral"

    except Exception as exc:
        log.warning("  TextBlob sentiment failed: %s", exc)

    return result

def scrape_youtube(original_query: str, topic: str) -> dict:
    combined_query = f"{original_query} {topic}".strip()
    video_urls = []
    
    try:
        with DDGS() as ddgs:
            results = ddgs.videos(keywords=combined_query, region="us-en", safesearch="moderate", max_results=YT_MAX_VIDEOS * 5)
            for r in results:
                url = r.get("content", "")
                if "youtube.com/watch" in url or "youtu.be/" in url:
                    # Prevent duplicates
                    if url not in video_urls:
                        video_urls.append(url)
                if len(video_urls) >= YT_MAX_VIDEOS:
                    break
    except Exception as exc:
        log.warning("  [YouTube] DDGS video search failed: %s", exc)

    total_comments = 0

    for vid_url in video_urls:
        try:
            downloader = YoutubeCommentDownloader()
            count = 0
            for comment in downloader.get_comments_from_url(vid_url):
                if comment: count += 1
                if count >= YT_MAX_COMMENTS: break
            
            total_comments += count
            time.sleep(DELAY_BETWEEN_SOCIALS)
        except Exception as exc:
            continue

    # ALWAYS return the URLs we found, even if comments are disabled
    return {"volume": total_comments, "urls": video_urls[:3]}

def scrape_reddit(original_query: str, topic: str) -> dict:
    combined_query = f"{original_query} {topic}".strip()
    encoded_query = urllib.parse.quote_plus(combined_query)
    
    # Search all time to avoid irrelevant recent results
    url = f"https://www.reddit.com/search.json?q={encoded_query}&sort=relevance&t=all&limit={REDDIT_MAX_POSTS * 3}"
    
    headers = {
        "User-Agent": "python:news-intel-app:v2.0 (by u/rishi_mca_project)",
        "Accept": "application/json"
    }
    
    try:
        resp = requests.get(url, headers=headers, timeout=12)
        resp.raise_for_status()
        children = resp.json().get("data", {}).get("children", [])
        
        total_score = 0
        post_urls = []
        
        # Strict Bouncer Filter: words longer than 3 letters
        significant_words = [w.lower() for w in combined_query.split() if len(w) > 3]
        
        for post in children:
            post_data = post.get("data", {})
            title = post_data.get("title", "").lower()
            
            # Reject if the title doesn't contain at least one significant search word
            if significant_words and not any(word in title for word in significant_words):
                continue
                
            score = int(post_data.get("score", 0))
            num_comments = int(post_data.get("num_comments", 0))
            combined = score + num_comments
            total_score += combined
            
            permalink = post_data.get("permalink", "")
            if permalink:
                full_url = f"https://www.reddit.com{permalink}"
                # Prevent duplicates
                if full_url not in post_urls:
                    post_urls.append(full_url)
            
            if len(post_urls) >= REDDIT_MAX_POSTS:
                break

        log.info("  [Reddit] Successfully extracted %d highly relevant links.", len(post_urls))
        return {"score": max(0, total_score), "urls": post_urls[:3]}
    except Exception as exc:
        log.warning("  [Reddit] Scraping blocked or failed: %s", exc)
        return {"score": 0, "urls": []}

def _fetch_google_news_articles(query: str, max_articles: int = 5) -> list[dict]:
    encoded_query = urllib.parse.quote_plus(query)
    rss_url = GNEWS_RSS_TPL.format(query=encoded_query)
    try:
        feed = feedparser.parse(rss_url)
        articles = []
        for entry in feed.entries[:max_articles]:
            title = entry.get("title", "").strip()
            raw_url = entry.get("link", "").strip()
            if title and raw_url:
                real_url = raw_url
                try:
                    decoded = gnewsdecoder(raw_url)
                    if decoded.get("status"): real_url = decoded["decoded_url"]
                except Exception:
                    pass
                articles.append({"title": title, "url": real_url})
        return articles
    except Exception as exc:
        return []

def run_full_pipeline(query: str, max_articles: int = 5) -> pd.DataFrame:
    COLUMNS = [
        "Title", "URL", "Topic", "Keywords", "AI_Summary", 
        "Dominant_Sentiment", "Polarity_Score", "YouTube_Comments", 
        "Reddit_Score", "Total_Social_Volume", "YouTube_Links", 
        "Reddit_Links", "Scraped_At",
    ]
    empty_df = pd.DataFrame(columns=COLUMNS)
    article_stubs = _fetch_google_news_articles(query, max_articles=max_articles)
    if not article_stubs: return empty_df

    rows = []
    scraped_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for idx, stub in enumerate(article_stubs, start=1):
        url = stub["url"]
        article_text = extract_article_text(url)
        if not article_text: continue

        intelligence = analyze_intelligence(article_text)
        topic = intelligence["topic"]
        
        search_topic = topic

        # --- THE FIX: PREVENT DUPLICATED SEARCH WORDS ---
        if topic == "Unknown" or not topic.strip():
            log.info("  [Fallback] Topic was Unknown. Using original query for social search.")
            search_topic = ""  # Leave blank so we don't search "Query Query"
            intelligence["topic"] = f"Fallback: {query}" 
            
            # Generate fallback keywords so the UI section doesn't stay empty
            if not intelligence.get("keywords") or not intelligence["keywords"].strip():
                intelligence["keywords"] = ", ".join([word for word in query.split() if len(word) > 2])

        yt_data = scrape_youtube(query, search_topic)
        yt_comments = yt_data["volume"]
        yt_links = ", ".join(yt_data["urls"])

        reddit_data = scrape_reddit(query, search_topic)
        reddit_score = reddit_data["score"]
        reddit_links = ", ".join(reddit_data["urls"])

        rows.append({
            "Title": stub["title"], "URL": url,
            "Topic": intelligence["topic"], "Keywords": intelligence["keywords"],
            "AI_Summary": intelligence["ai_summary"],
            "Dominant_Sentiment": intelligence["dominant_sentiment"],
            "Polarity_Score": intelligence["polarity_score"],
            "YouTube_Comments": yt_comments,
            "Reddit_Score": reddit_score,
            "Total_Social_Volume": yt_comments + reddit_score,
            "YouTube_Links": yt_links,
            "Reddit_Links": reddit_links,
            "Scraped_At": scraped_at,
        })
        time.sleep(DELAY_BETWEEN_ARTICLES)

    if not rows: return empty_df

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["Polarity_Score"] = df["Polarity_Score"].astype(float)
    df["YouTube_Comments"] = df["YouTube_Comments"].astype(int)
    df["Reddit_Score"] = df["Reddit_Score"].astype(int)
    df["Total_Social_Volume"] = df["Total_Social_Volume"].astype(int)
    return df

def predict_impact(df: pd.DataFrame) -> pd.DataFrame:
    import joblib
    from pathlib import Path
    import numpy as np

    try:
        model = joblib.load("ensemble_impact_model.pkl")
        encoder = joblib.load("encoder.pkl")
        scaler = joblib.load("scaler.pkl")

        sentiments = df["Dominant_Sentiment"].tolist()
        volumes = df["Total_Social_Volume"].values.reshape(-1, 1)

        sent_encoded = encoder.transform(sentiments).reshape(-1, 1)
        volume_scaled = scaler.transform(volumes)

        X = np.hstack([sent_encoded, volume_scaled])
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        label_map = {1: "High Impact", 0: "Low Impact"}
        df["Impact_Prediction"] = [label_map[p] for p in predictions]
        df["Impact_Probability"] = [round(float(prob[pred]), 4) for pred, prob in zip(predictions, probabilities)]
    except Exception:
        df["Impact_Prediction"] = "N/A"
        df["Impact_Probability"] = 0.0
    return df

if __name__ == "__main__":
    df = run_full_pipeline("artificial intelligence regulation 2024", 2)
    df = predict_impact(df)
    print(df.to_string())