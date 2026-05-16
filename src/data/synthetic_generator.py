"""Synthetic transaction data generator for portfolio demonstration."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

MERCHANT_TEMPLATES = [
    ("Amazon Marketplace", "online retail purchase {item}"),
    ("Shopify Store", "e-commerce order {item}"),
    ("Apple App Store", "digital subscription renewal"),
    ("Steam Gaming", "video game purchase {item}"),
    ("Uber Technologies", "ride share payment"),
    ("DoorDash Inc", "food delivery order"),
    ("Netflix Streaming", "monthly subscription"),
    ("Airbnb Rentals", "short-term lodging booking"),
    ("Southwest Airlines", "flight booking {item}"),
    ("Best Buy Electronics", "consumer electronics {item}"),
    ("Walmart Supercenter", "retail grocery purchase"),
    ("Target Corporation", "department store {item}"),
    ("Etsy Handmade", "artisan product {item}"),
    ("eBay Marketplace", "auction item {item}"),
    ("Chewy Pet Supplies", "pet food subscription"),
    ("Home Depot", "home improvement {item}"),
    ("Instacart Delivery", "grocery delivery service"),
    ("Spotify Premium", "music streaming subscription"),
    ("LinkedIn Premium", "professional networking subscription"),
    ("Zoom Communications", "video conferencing license"),
]

ITEMS = [
    "electronics", "clothing", "books", "software license", "accessories",
    "appliances", "furniture", "outdoor gear", "sporting equipment", "toys",
]

NETWORKS = ["visa", "mastercard", "amex", "discover"]
CURRENCIES = ["USD", "CAD", "GBP", "EUR"]
ACTIONS = ["direct", "fallback_a", "fallback_b", "retry_with_delay"]

ACTION_BASE_PROBS = {
    "direct": 0.85,
    "fallback_a": 0.78,
    "fallback_b": 0.72,
    "retry_with_delay": 0.68,
}

FRAUD_DESCRIPTIONS = [
    "bulk wire transfer initiated from unrecognized device location overseas",
    "multiple gift card purchases in rapid succession from single account",
    "high-value jewelry purchase at unusual hour with new card on file",
    "international transfer to flagged jurisdiction with mismatched billing",
    "account takeover attempt with multiple failed authentication retries",
    "micro-transaction testing pattern before large unauthorized charge",
    "duplicate transaction submission with slight amount variation",
    "stolen card number used for subscription service before cancellation",
    "unusual merchant category for cardholder spending profile deviation",
    "card-not-present transaction in high-fraud geographic region",
    "velocity abuse: fifty transactions in ten minutes from single IP",
    "crypto exchange purchase following account credential reset",
    "prepaid reload card purchase inconsistent with account history",
    "cross-border ecommerce with mismatched shipping and billing country",
    "luxury goods purchase at 3am with device fingerprint anomaly",
    "money mule transfer pattern: small deposits then large withdrawal",
    "refund fraud: item returned after resale then chargeback initiated",
    "triangulation fraud: legitimate customer order fulfilled with stolen card",
    "social engineering scam: wire transfer under false pretenses",
    "synthetic identity: credit file built with mixed real and fake data",
    "card skimming: cloned magnetic stripe used at gas station pump",
    "phishing victim: credentials harvested via fake bank login page",
    "account farming: dormant accounts reactivated for fraudulent transfers",
    "first-party fraud: customer disputes legitimate charge for refund",
    "bust-out fraud: maxing out credit lines then abandoning account",
    "false merchant: shell company processing fraudulent transactions",
    "cashback abuse: exploiting loyalty program for unauthorized redemption",
    "device emulator: bot mimicking human behavior for fraudulent checkout",
    "bin attack: systematic testing of card number combinations",
    "chargeback fraud: goods received but transaction disputed",
    "coupon stacking abuse with stolen payment credentials",
    "high-risk merchant category with no prior spend history",
    "unusual cross-border purchase during travel advisory alert",
    "recurring billing fraud on dormant account without authorization",
    "peer-to-peer payment to unverified recipient in restricted region",
]


class TransactionDataGenerator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self._merchant_ids = {t[0]: f"merch_{i:04d}" for i, t in enumerate(MERCHANT_TEMPLATES)}

    def _merchant_sample(self) -> tuple[str, str, str]:
        idx = self.rng.integers(len(MERCHANT_TEMPLATES))
        name, desc_tmpl = MERCHANT_TEMPLATES[idx]
        item = self.rng.choice(ITEMS)
        description = desc_tmpl.format(item=item)
        merchant_id = self._merchant_ids[name]
        return merchant_id, name, description

    def _approval_prob(
        self,
        amount: float,
        hour: int,
        retry_count: int,
        prior_rate: float,
        action: str,
        network: str,
    ) -> float:
        base = ACTION_BASE_PROBS[action]
        logit = (
            np.log(base / (1 - base))
            - 0.3 * np.log1p(amount / 500)
            + 0.4 * prior_rate
            - 0.15 * retry_count
            - 0.1 * int(hour < 6 or hour > 22)
            + 0.05 * int(network == "visa")
            + self.rng.normal(0, 0.2)
        )
        return float(1 / (1 + np.exp(-logit)))

    def generate(self, n_samples: int = 500_000) -> pd.DataFrame:
        rows = []
        issuers = [f"issuer_{i:03d}" for i in range(50)]

        for _ in range(n_samples):
            merchant_id, merchant_name, description = self._merchant_sample()
            amount = float(np.round(self.rng.lognormal(mean=4.0, sigma=1.2), 2))
            currency = str(self.rng.choice(CURRENCIES, p=[0.75, 0.10, 0.08, 0.07]))
            network = str(self.rng.choice(NETWORKS, p=[0.45, 0.35, 0.12, 0.08]))
            issuer_id = str(self.rng.choice(issuers))
            hour = int(self.rng.integers(0, 24))
            dow = int(self.rng.integers(0, 7))
            retry_count = int(self.rng.choice([0, 1, 2, 3], p=[0.70, 0.18, 0.08, 0.04]))
            prior_rate = float(np.clip(self.rng.beta(8, 2), 0, 1))
            action = str(self.rng.choice(ACTIONS))
            ts = pd.Timestamp("2024-01-01") + pd.Timedelta(
                seconds=int(self.rng.integers(0, 365 * 24 * 3600))
            )

            prob = self._approval_prob(amount, hour, retry_count, prior_rate, action, network)
            approved = int(self.rng.random() < prob)

            rows.append(
                {
                    "transaction_id": str(uuid.uuid4()),
                    "timestamp": ts,
                    "merchant_id": merchant_id,
                    "merchant_name": merchant_name,
                    "description": description,
                    "amount": amount,
                    "currency": currency,
                    "network": network,
                    "issuer_id": issuer_id,
                    "hour_of_day": hour,
                    "day_of_week": dow,
                    "retry_count": retry_count,
                    "prior_approval_rate": prior_rate,
                    "action": action,
                    "approved": approved,
                }
            )

        return pd.DataFrame(rows)

    def generate_fraud_corpus(self, n_patterns: int = 500) -> List[str]:
        """Return list of fraud description strings for the FraudPatternIndex."""
        base = list(FRAUD_DESCRIPTIONS)
        augmented: List[str] = list(base)

        prefixes = [
            "suspicious: ", "flagged activity: ", "alert — ", "high risk: ",
            "review required: ", "blocked pattern: ", "",
        ]
        suffixes = [
            " (automated detection)", " — rule triggered", " [manual review]",
            " [velocity check]", "",
        ]

        while len(augmented) < n_patterns:
            template = base[self.rng.integers(len(base))]
            prefix = str(self.rng.choice(prefixes))
            suffix = str(self.rng.choice(suffixes))
            augmented.append(f"{prefix}{template}{suffix}")

        return augmented[:n_patterns]


def save_fraud_corpus(corpus: List[str], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(corpus, f, indent=2)


def load_fraud_corpus(path: str) -> List[str]:
    with open(path) as f:
        return json.load(f)
