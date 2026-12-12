import requests

candidates = [
    "https://fosstodon.org",
    "https://mastodon.art",
    "https://gamepad.club",
    "https://sakurajima.moe",  # or wandering.shop / urusai.social
]

for url in candidates:
  try:
    r = requests.get(
        f"{url}/api/v1/timelines/public",
        params={"local": "true", "limit": 5},
        timeout=10,
    )
    print(f"{url}: HTTP {r.status_code} | Returned {len(r.json())} posts")
  except Exception as e:
    print(f"{url}: FAILED ({e})")



for domain in ["sakurajima.moe", "gensokyo.social", "dice.camp", "wandering.shop"]:
    r = requests.get(f"https://{domain}/api/v1/instance", timeout=10).json()
    stats = r.get("stats", {})
    print(f"{domain}: {stats.get('status_count')} total posts | {stats.get('user_count')} users")