import html
import re


def clean(s):
    return " ".join(re.sub("<[^>]*>", " ", html.unescape(s)).lower().split())


def label(r):
    return "negative" if r <= 2 else "neutral" if r == 3 else "positive"
