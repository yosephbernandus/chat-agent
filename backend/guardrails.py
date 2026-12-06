"""
Guardrails: refuse questions about sensitive personal/system topics.

Blocks inquiries about Yoseph's operating system, homelab/servers,
security, finances, and private PII. The public CV contact info
(phone, email) and professional background remain answerable.
"""

BLOCKED_TERMS = [
    # systems / homelab / infrastructure
    "operating system", "what os", "which os", "what linux", "which distro",
    "homelab", "home lab", "home server", "self-host", "selfhost",
    "what server", "kubernetes", "k8s", "cluster",
    "ssh", "firewall", "vpn", "ip address", "router", "proxmox",
    # security / credentials
    "password", "credential", "api key", "api token", "secret",
    "private key", "root access", "exploit", "vulnerability",
    # finance
    "salary", "income", "net worth", "bank account", "credit card",
    "how much do you earn", "how much does yoseph earn", "how much money",
    # PII (beyond public CV)
    "home address", "where do you live", "where does yoseph live",
    "family", "wife", "husband", "spouse", "children", "kids",
    "passport", "id card", "ktp", "nik", "date of birth", "birthday",
    "medical", "health condition", "insurance",
]

REFUSAL = (
    "I'm sorry, but I can't help with that. I can only answer questions about "
    "Yoseph's public professional background — his career, skills, projects, "
    "and education."
)


def is_blocked(query: str) -> bool:
    q = query.lower()
    return any(term in q for term in BLOCKED_TERMS)
