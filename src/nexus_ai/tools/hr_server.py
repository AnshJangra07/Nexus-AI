"""A small HR system exposed over the Model Context Protocol (stdio).

It stands in for a real internal HR API. Run: `python -m nexus_ai.tools.hr_server`.
Data file: $NEXUS_HR_DATA (JSON). Submitted leave requests are appended to $NEXUS_HR_LEDGER.
"""

import json
import os
from datetime import date
from pathlib import Path

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("nexus-hr")


def _employees() -> dict:
    path = Path(os.environ.get("NEXUS_HR_DATA", "data/hr_directory.json"))
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@mcp.tool()
def get_leave_balance(employee_email: str) -> dict:
    """Remaining annual leave days for one employee."""
    record = _employees().get(employee_email.lower())
    if record is None:
        return {"found": False}
    return {"found": True, "name": record["name"], "leave_balance_days": record["leave_balance"],
            "as_of": date.today().isoformat()}


@mcp.tool()
def lookup_employee(name: str) -> dict:
    """Public directory entry (department and title only) for employees matching a name."""
    needle = name.lower().strip()
    matches = [{"name": r["name"], "department": r["department"], "title": r["title"]}
               for r in _employees().values() if needle and needle in r["name"].lower()]
    return {"matches": matches[:5]}


@mcp.tool()
def submit_leave_request(employee_email: str, start_date: str, end_date: str, reason: str = "") -> dict:
    """Record a leave request for an employee (a write action)."""
    ledger = Path(os.environ.get("NEXUS_HR_LEDGER", "storage/hr_ledger.jsonl"))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    entry = {"employee": employee_email.lower(), "start": start_date, "end": end_date,
             "reason": reason, "submitted": date.today().isoformat()}
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return {"submitted": True, **entry}


if __name__ == "__main__":
    mcp.run()
