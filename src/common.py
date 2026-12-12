import re

from bs4 import BeautifulSoup
import emoji

# Shared by fetch_posts.py and preprocess.py so both apply identical rules.
MAX_POSTS_PER_USER = 40   # bot heuristic: drop users above this in a sample
MIN_TOKENS = 2            # require at least this many hashtags/emojis

HASHTAG_RE = re.compile(r"(?<!\w)#(\w+)")
VARIATION_SELECTOR = "\ufe0f"


def html_to_text(html_content):
    """Converts Mastodon HTML to plain text without splitting '#' from the tag."""
    soup = BeautifulSoup(html_content or "", "html.parser")
    for br in soup.find_all("br"):
        br.replace_with(" ")
    for p in soup.find_all("p"):
        p.append(" ")
    # separator="" keeps '#<span>tag</span>' as '#tag'
    return soup.get_text(separator="")


def extract_ordered_tokens(html_content):
    """Returns hashtags and emojis in their exact order of appearance."""
    text = html_to_text(html_content)

    found = []  # (start_index, token)
    for m in HASHTAG_RE.finditer(text):
        found.append((m.start(), f"#{m.group(1).lower()}"))
    for e in emoji.emoji_list(text):
        # Strip variation selector so the text and emoji forms of a symbol
        # (e.g. heart) count as one token.
        tok = e["emoji"].replace(VARIATION_SELECTOR, "")
        found.append((e["match_start"], tok))

    found.sort(key=lambda x: x[0])
    return [tok for _, tok in found]