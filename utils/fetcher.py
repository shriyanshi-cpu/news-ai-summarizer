"""
fetcher.py
-----------
Fetches and extracts the main text of a news article from a URL using
newspaper3k (boilerplate removal, ad-stripping, main-content extraction).
"""

from newspaper import Article


def fetch_article_from_url(url: str) -> dict:
    """
    Returns {"title": str, "text": str, "authors": list, "publish_date": str}
    Raises an exception if the article cannot be downloaded/parsed.
    """
    article = Article(url)
    article.download()
    article.parse()

    return {
        "title": article.title or "",
        "text": article.text or "",
        "authors": article.authors or [],
        "publish_date": str(article.publish_date) if article.publish_date else "",
    }
