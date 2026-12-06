"""Product playbook for the bundled dataset's themes.

Theme names, the customer problem in plain words, candidate solutions, success
metrics and a default effort estimate (person-months) used by RICE. Themes found
in an uploaded file fall back to the generic entry.
"""

PLAYBOOK = {
    "Deferred & promotional interest surprises": {
        "problem": "Cardholders on 'no interest if paid in full' promotions are hit with large back-dated interest charges they did not see coming, or cannot tell how their payments are applied to promotional balances.",
        "solutions": [
            "Promo countdown tracker in app and statement showing days left and the exact payoff amount needed",
            "Proactive alerts at 60, 30 and 7 days before a promotional period ends",
            "Payment allocation preview that shows which balance each payment pays down",
        ],
        "metrics": ["Deferred-interest complaints per 10K promo accounts", "% of promo balances paid off before expiry", "Promo-related call volume"],
        "effort": 2.5,
    },
    "Late fees on small or on-time payments": {
        "problem": "Customers are charged late fees for payments they believe were on time, for tiny balances, or for a first-ever miss, and must call repeatedly to get them reversed.",
        "solutions": [
            "Self-serve, one-tap late-fee waiver for first-time or low-risk customers",
            "Due-date reminders 3 days and 1 day before the payment is due",
            "Automatic waiver when the balance owed is below a small threshold",
        ],
        "metrics": ["Late-fee complaint rate", "Late-fee reversal calls per month", "On-time payment rate"],
        "effort": 1.5,
    },
    "Annual fee refunds & downgrades": {
        "problem": "Customers who close or want to downgrade a card after the annual fee posts cannot get a refund or a no-fee product without long, inconsistent calls with agents.",
        "solutions": [
            "Annual fee reminder 30 days before it posts, with keep, downgrade and close options",
            "In-app product downgrade path that keeps the account history",
            "Automatic pro-rated refund when an account closes within the refund window",
        ],
        "metrics": ["Annual-fee complaints per 10K accounts", "Downgrade vs close ratio", "Refund handling time"],
        "effort": 1.5,
    },
    "Paper statement fees": {
        "problem": "Customers are charged a fee for paper statements, often without clear notice, and older or less digital customers feel penalised for how they receive bills.",
        "solutions": [
            "Clear fee disclosure on the statement and at enrollment, with a one-click paperless switch",
            "Fee exemption for customers 65+ and accessibility needs",
            "Paperless nudge campaign that explains the fee before it starts",
        ],
        "metrics": ["Paper-fee complaints per month", "Paperless adoption rate", "Fee reversal requests"],
        "effort": 1.0,
    },
    "Fee stacking & unexplained charges": {
        "problem": "Customers see fees and interest piling on top of each other, sometimes after they believed the account was paid off or closed, and cannot tell what each charge is for.",
        "solutions": [
            "Plain-language 'why was I charged' explainer next to every fee and interest line",
            "Stop new fees from accruing once a closure or payoff request is confirmed",
            "Final-balance confirmation statement at payoff and closure",
        ],
        "metrics": ["Unexplained-charge complaints", "Fee disputes per 10K accounts", "Charges reversed after dispute"],
        "effort": 2.0,
    },
    "Formal disputes: rate hikes & closure requests": {
        "problem": "Customers file formal, often legal-style letters about rate increases and closure requests that they believe were handled without proper notice, creating regulatory exposure.",
        "solutions": [
            "Route regulatory-language complaints straight to a compliance escalation queue",
            "Rewrite rate-change notices in plain language with the reason and the opt-out path",
            "Self-serve closure request with a tracked confirmation and timeline",
        ],
        "metrics": ["Regulator-escalated complaints", "Time to resolve formal disputes", "Rate-change notice complaints"],
        "effort": 3.0,
    },
    "High interest & payment posting issues": {
        "problem": "Customers paying the minimum see little progress because most of the payment goes to interest, and payments made by autopay or bank transfer post late or not at all.",
        "solutions": [
            "Payoff planner that shows how long the balance takes at minimum vs a higher payment",
            "Autopay health checks with alerts when a payment fails or posts late",
            "Automatic interest and fee reversal when a posting delay is on the issuer's side",
        ],
        "metrics": ["Payment-posting complaints", "Autopay failure rate", "Customers paying above minimum"],
        "effort": 3.0,
    },
}

GENERIC = {
    "problem": "Customers repeatedly raise this issue in complaints, which signals a gap in the product experience or in how it is explained.",
    "solutions": [
        "Interview 5–8 affected customers to confirm the root cause",
        "Add clear in-product explanations at the moment the issue occurs",
        "Create a self-serve fix so customers do not need to call",
    ],
    "metrics": ["Complaints in this theme per month", "Related support contacts", "Customer satisfaction for this journey"],
    "effort": 2.0,
}


def entry(theme: str) -> dict:
    return PLAYBOOK.get(theme, GENERIC)
