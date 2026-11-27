"""Local stdio MCP fixture. Run with the mcp extra installed."""

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

server = FastMCP("orders")


class Order(BaseModel):
    order_id: str
    amount_cents: int
    currency: str


@server.tool()
def lookup_order(order_id: str) -> Order:
    """Look up one demonstration order."""
    if order_id != "demo-42":
        raise ValueError("Order not found")
    return Order(order_id=order_id, amount_cents=1250, currency="CNY")


if __name__ == "__main__":
    server.run(transport="stdio")
