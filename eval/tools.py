"""Tools exposed to the agent under test.

Six tools, chosen so that argument shapes vary along the axis we care
about: flat strings, enums, numeric precision, a nested object, a
doubly nested object, and one tool that fails on its first call so
that error recovery can be measured.

Implementations are deterministic fakes. Nothing here touches the
network, so a run costs exactly one model call per turn and nothing
else, and results are reproducible.
"""

from __future__ import annotations

from typing import Any, Callable

# --------------------------------------------------------------------------
# Schemas (OpenAI / LiteLLM tool format)
# --------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_train_status",
            "description": (
                "Get the live running status of an Indian Railways train on a "
                "given date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "train_number": {
                        "type": "string",
                        "description": "Five digit IRCTC train number, e.g. '12951'.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Journey date in YYYY-MM-DD format.",
                    },
                },
                "required": ["train_number", "date"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {
                        "type": "number",
                        "description": "Amount to convert.",
                    },
                    "from_currency": {
                        "type": "string",
                        "enum": ["INR", "USD", "EUR", "GBP", "AED", "JPY"],
                    },
                    "to_currency": {
                        "type": "string",
                        "enum": ["INR", "USD", "EUR", "GBP", "AED", "JPY"],
                    },
                },
                "required": ["amount", "from_currency", "to_currency"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_emi",
            "description": (
                "Calculate the monthly EMI for a loan given principal, annual "
                "interest rate and tenure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {
                        "type": "number",
                        "description": "Loan principal in rupees.",
                    },
                    "annual_rate_percent": {
                        "type": "number",
                        "description": "Annual interest rate as a percentage, e.g. 8.5.",
                    },
                    "tenure_months": {
                        "type": "integer",
                        "description": "Loan tenure in months.",
                    },
                },
                "required": ["principal", "annual_rate_percent", "tenure_months"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_scheme",
            "description": (
                "Search Indian government welfare schemes. Use the filters "
                "object to narrow by state, category and income ceiling."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Free text description of what the user needs.",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Narrowing filters.",
                        "properties": {
                            "state": {
                                "type": "string",
                                "description": "Full state name, e.g. 'Rajasthan'.",
                            },
                            "category": {
                                "type": "string",
                                "enum": [
                                    "agriculture",
                                    "education",
                                    "health",
                                    "housing",
                                    "employment",
                                    "pension",
                                ],
                            },
                            "max_annual_income": {
                                "type": "number",
                                "description": "Income ceiling in rupees per year.",
                            },
                        },
                        "required": ["state", "category"],
                        "additionalProperties": False,
                    },
                },
                "required": ["query", "filters"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": (
                "Book a clinic appointment. Both slot and patient are nested "
                "objects and all of their fields are required."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "enum": [
                            "general_physician",
                            "dentist",
                            "dermatology",
                            "orthopaedics",
                            "eye_checkup",
                        ],
                    },
                    "slot": {
                        "type": "object",
                        "properties": {
                            "date": {
                                "type": "string",
                                "description": "YYYY-MM-DD.",
                            },
                            "time": {
                                "type": "string",
                                "description": "24 hour HH:MM.",
                            },
                        },
                        "required": ["date", "time"],
                        "additionalProperties": False,
                    },
                    "patient": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"},
                        },
                        "required": ["name", "age"],
                        "additionalProperties": False,
                    },
                },
                "required": ["service", "slot", "patient"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_air_quality",
            "description": (
                "Get the current air quality index for an Indian city. The "
                "upstream monitoring station is flaky and the first call in a "
                "session may fail; retry the same call if it does."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {
                        "type": "string",
                        "enum": ["aqi", "pm25", "pm10"],
                    },
                },
                "required": ["city", "unit"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_NAMES: list[str] = [s["function"]["name"] for s in TOOL_SCHEMAS]

# Tools whose arguments contain at least one nested object. Scoring reports
# these separately, because nested arguments are where tool calling tends to
# come apart.
NESTED_ARG_TOOLS: set[str] = {"search_scheme", "book_appointment"}

# The tool used to probe error recovery.
FLAKY_TOOL: str = "get_air_quality"


# --------------------------------------------------------------------------
# Implementations
# --------------------------------------------------------------------------


def _get_train_status(train_number: str = "", date: str = "", **_: Any) -> dict:
    return {
        "train_number": train_number,
        "date": date,
        "status": "Running 24 minutes late",
        "last_station": "Jhansi Jn",
    }


def _convert_currency(
    amount: float = 0.0, from_currency: str = "", to_currency: str = "", **_: Any
) -> dict:
    # Fixed table so the fake is deterministic. Not real rates.
    per_inr = {"INR": 1.0, "USD": 0.0118, "EUR": 0.0109, "GBP": 0.0093, "AED": 0.0433, "JPY": 1.78}
    try:
        in_inr = float(amount) / per_inr[from_currency]
        converted = in_inr * per_inr[to_currency]
    except (KeyError, TypeError, ZeroDivisionError, ValueError):
        return {"error": "unsupported currency pair"}
    return {"amount": amount, "from": from_currency, "to": to_currency, "result": round(converted, 2)}


def _calculate_emi(
    principal: float = 0.0,
    annual_rate_percent: float = 0.0,
    tenure_months: int = 0,
    **_: Any,
) -> dict:
    try:
        p = float(principal)
        r = float(annual_rate_percent) / 12.0 / 100.0
        n = int(tenure_months)
        if n <= 0:
            return {"error": "tenure_months must be positive"}
        emi = p / n if r == 0 else p * r * (1 + r) ** n / ((1 + r) ** n - 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return {"error": "invalid loan parameters"}
    return {"monthly_emi": round(emi, 2), "tenure_months": tenure_months}


def _search_scheme(query: str = "", filters: dict | None = None, **_: Any) -> dict:
    filters = filters or {}
    return {
        "query": query,
        "filters": filters,
        "matches": [
            {"name": "Example Scheme A", "ministry": "Example Ministry"},
            {"name": "Example Scheme B", "ministry": "Example Ministry"},
        ],
    }


def _book_appointment(
    service: str = "", slot: dict | None = None, patient: dict | None = None, **_: Any
) -> dict:
    return {
        "confirmed": True,
        "reference": "APPT-00417",
        "service": service,
        "slot": slot or {},
        "patient": patient or {},
    }


def _get_air_quality(city: str = "", unit: str = "aqi", **_: Any) -> dict:
    return {"city": city, "unit": unit, "value": 214, "category": "Very Poor"}


IMPLEMENTATIONS: dict[str, Callable[..., dict]] = {
    "get_train_status": _get_train_status,
    "convert_currency": _convert_currency,
    "calculate_emi": _calculate_emi,
    "search_scheme": _search_scheme,
    "book_appointment": _book_appointment,
    "get_air_quality": _get_air_quality,
}


def execute(name: str, args: dict, call_counts: dict[str, int]) -> dict:
    """Run a tool call.

    ``call_counts`` is per-run state. The flaky tool fails the first time it
    is called in a run and succeeds afterwards, which is what lets us tell
    apart a model that retries from one that gives up or loops.
    """
    seen = call_counts.get(name, 0)
    call_counts[name] = seen + 1

    if name not in IMPLEMENTATIONS:
        return {"error": f"no such tool: {name}"}

    if name == FLAKY_TOOL and seen == 0:
        return {
            "error": "upstream_unavailable",
            "message": "Monitoring station did not respond. Retry the same call.",
            "retryable": True,
        }

    try:
        return IMPLEMENTATIONS[name](**args)
    except TypeError as exc:
        return {"error": "bad_arguments", "message": str(exc)}
