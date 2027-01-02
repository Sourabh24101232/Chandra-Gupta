"""Local stdio MCP server providing engineering utility tools (Stage 13)."""

from __future__ import annotations

from fastmcp import FastMCP

mcp = FastMCP("chandra-gupta-math")

_LENGTH_TO_M = {
    "mm": 0.001,
    "cm": 0.01,
    "m": 1.0,
    "km": 1000.0,
    "in": 0.0254,
    "ft": 0.3048,
    "mi": 1609.344,
}
_WEIGHT_TO_KG = {
    "g": 0.001,
    "kg": 1.0,
    "lb": 0.45359237,
    "oz": 0.028349523125,
}
_DATA_TO_BYTES = {
    "b": 1.0,
    "kb": 1024.0,
    "mb": 1024.0**2,
    "gb": 1024.0**3,
    "tb": 1024.0**4,
}


@mcp.tool()
def compound_interest(
    principal: float,
    annual_rate_pct: float,
    years: float,
    compounds_per_year: int = 12,
) -> dict:
    """Calculate compound interest and final amount.

    Args:
        principal: Starting amount (must be >= 0).
        annual_rate_pct: Annual interest rate as a percentage (e.g., 8.0 for 8%).
        years: Investment duration in years (must be >= 0).
        compounds_per_year: Compounding frequency per year (default 12 = monthly).
    """
    if principal < 0 or years < 0 or compounds_per_year <= 0:
        return {
            "error": "principal and years must be >= 0; compounds_per_year must be > 0."
        }
    rate = annual_rate_pct / 100.0
    final_amount = principal * (1 + rate / compounds_per_year) ** (
        compounds_per_year * years
    )
    interest_earned = final_amount - principal
    return {
        "principal": round(principal, 2),
        "annual_rate_pct": annual_rate_pct,
        "years": years,
        "compounds_per_year": compounds_per_year,
        "final_amount": round(final_amount, 2),
        "interest_earned": round(interest_earned, 2),
    }


@mcp.tool()
def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    """Convert a value across length, weight, temperature, or data-size units.

    Examples: km -> mi, kg -> lb, c -> f, mb -> gb.
    """
    src = from_unit.strip().lower()
    dst = to_unit.strip().lower()

    if src == dst:
        return {"value": value, "from_unit": src, "to_unit": dst, "result": value}

    # Temperature
    if src in {"c", "f", "k"} and dst in {"c", "f", "k"}:
        if src == "c":
            celsius = value
        elif src == "f":
            celsius = (value - 32.0) * 5.0 / 9.0
        else:
            celsius = value - 273.15

        if dst == "c":
            result = celsius
        elif dst == "f":
            result = celsius * 9.0 / 5.0 + 32.0
        else:
            result = celsius + 273.15

        return {
            "value": value,
            "from_unit": src,
            "to_unit": dst,
            "result": round(result, 4),
        }

    for table in (_LENGTH_TO_M, _WEIGHT_TO_KG, _DATA_TO_BYTES):
        if src in table and dst in table:
            base = value * table[src]
            result = base / table[dst]
            return {
                "value": value,
                "from_unit": src,
                "to_unit": dst,
                "result": round(result, 6),
            }

    return {"error": f"Unsupported or incompatible unit conversion: '{src}' -> '{dst}'."}


if __name__ == "__main__":
    mcp.run(transport="stdio")
