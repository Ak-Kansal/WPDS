import re
import tldextract
import urllib.parse as up
from difflib import SequenceMatcher

BRANDS = [
    "google","facebook","microsoft","amazon","apple","paypal","netflix",
    "icici","sbi","hdfc","flipkart","amazonpay","phonepe","paytm"
]

def _count(s, chars): 
    return sum(s.count(c) for c in chars)

def brand_similarity(domain):
    d = domain.split('.')[0]
    try:
        return max(SequenceMatcher(None, d, b).ratio() for b in BRANDS)
    except ValueError:
        return 0.0

def url_features(url: str) -> dict:
    # ensure scheme for parsing
    u = url.strip()
    if not re.match(r'^\w+://', u):
        u = 'http://' + u
    p = up.urlparse(u)
    host = p.hostname or ''
    ext = tldextract.extract(host)
    domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else host
    subdomains = [s for s in (ext.subdomain.split('.') if ext.subdomain else []) if s]
    path = p.path or '/'
    query = p.query or ''

    feats = {}
    feats['url_len'] = len(u)
    feats['host_len'] = len(host)
    feats['path_len'] = len(path)
    feats['num_dots'] = u.count('.')
    feats['num_hyphens'] = u.count('-')
    feats['num_digits'] = sum(ch.isdigit() for ch in u)
    feats['num_params'] = query.count('&') + (1 if query else 0)
    feats['num_subdomains'] = len(subdomains)
    feats['has_ip_host'] = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host) else 0
    feats['has_at'] = 1 if '@' in u else 0
    feats['has_punycode'] = 1 if 'xn--' in host else 0
    feats['pct_encoded'] = _count(u, '%') / max(1, len(u))
    feats['brand_similarity'] = brand_similarity(domain)
    return feats
