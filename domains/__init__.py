from __future__ import annotations

from domains.browser import generate_browser_tasks
from domains.coding import generate_coding_tasks
from domains.database import generate_database_tasks
from domains.email import generate_email_tasks


DOMAIN_GENERATORS = {
    "coding": generate_coding_tasks,
    "browser": generate_browser_tasks,
    "email": generate_email_tasks,
    "database": generate_database_tasks,
}


__all__ = [
    "DOMAIN_GENERATORS",
    "generate_browser_tasks",
    "generate_coding_tasks",
    "generate_database_tasks",
    "generate_email_tasks",
]
