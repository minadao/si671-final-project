"""Write a shareable copy of the processed sequences.

Replaces post_id and account_id with salted SHA-256 prefixes. The salt is random and thrown away,
so the hashes cannot be traced back to Mastodon accounts, but posts by the same account still share
one id (the account-grouped cross-validation in 04_classify.py needs that).

Run from the repository root:  python src/06_anonymize.py
"""
import hashlib
import json
import secrets

SRC = "data/processed/sequences.json"
DST = "data/processed/sequences_public.json"


def main():
    with open(SRC, "r", encoding="utf-8") as f:
        records = json.load(f)
    salt = secrets.token_hex(16)

    def h(x):
        return hashlib.sha256((salt + str(x)).encode()).hexdigest()[:12]

    out = [
        {"post_id": h(r["post_id"]), "community": r["community"],
         "account_id": h(r["account_id"]), "sequence": r["sequence"]}
        for r in records
    ]
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"Wrote {len(out)} records to {DST}")


if __name__ == "__main__":
    main()
