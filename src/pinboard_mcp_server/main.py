"""Main entry point for the Pinboard MCP Server."""

import os
import sys
from datetime import datetime
from typing import Any

from fastmcp import FastMCP  # type: ignore

from pinboard_mcp_server.client import PinboardClient

# Initialize FastMCP server
mcp: FastMCP = FastMCP("Pinboard MCP Server")

# Global client - will be initialized in main()
client: PinboardClient


@mcp.tool
async def search_bookmarks(
    query: str, limit: int = 20, offset: int = 0
) -> dict[str, Any]:
    """Search bookmarks by query string across titles, notes, and tags (recent focus).

    Args:
        query: Search query to match against bookmark titles, notes, and tags
        limit: Maximum number of results to return (1-100, default 20)
        offset: Number of matching results to skip, for pagination (default 0)

    Note: Searches recent bookmarks first, expands automatically if needed.
    For comprehensive historical search, use search_bookmarks_extended.
    """
    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100")
    if offset < 0:
        raise ValueError("Offset must be non-negative")

    bookmarks = await client.search_bookmarks(query=query, limit=limit, offset=offset)

    return {
        "bookmarks": [bookmark.model_dump() for bookmark in bookmarks],
        "total": len(bookmarks),
        "query": query,
        "offset": offset,
    }


@mcp.tool
async def search_bookmarks_extended(
    query: str, days_back: int = 365, limit: int = 100, offset: int = 0
) -> dict[str, Any]:
    """Extended search for comprehensive historical results across titles, notes, and tags.

    Args:
        query: Search query to match against bookmark titles, notes, and tags
        days_back: How many days back to search (1-730, default 365 = 1 year)
        limit: Maximum number of results to return (1-200, default 100)
        offset: Number of matching results to skip, for pagination (default 0)

    Note: Provides comprehensive results while being mindful of server load.
    Use tag-based searches for most efficient access to historical bookmarks.
    """
    if not 1 <= days_back <= 730:
        raise ValueError("Days back must be between 1 and 730 (2 years max)")
    if not 1 <= limit <= 200:
        raise ValueError("Limit must be between 1 and 200")
    if offset < 0:
        raise ValueError("Offset must be non-negative")

    bookmarks = await client.search_bookmarks_extended(
        query=query, days_back=days_back, limit=limit, offset=offset
    )

    return {
        "bookmarks": [bookmark.model_dump() for bookmark in bookmarks],
        "total": len(bookmarks),
        "query": query,
        "days_back": days_back,
        "offset": offset,
    }


@mcp.tool
async def list_recent_bookmarks(
    days: int = 7, limit: int = 20, offset: int = 0
) -> dict[str, Any]:
    """List bookmarks saved in the last N days.

    Args:
        days: Number of days to look back (1-30, default 7)
        limit: Maximum number of results to return (1-100, default 20)
        offset: Number of matching results to skip, for pagination (default 0)
    """
    if not 1 <= days <= 30:
        raise ValueError("Days must be between 1 and 30")
    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100")
    if offset < 0:
        raise ValueError("Offset must be non-negative")

    bookmarks = await client.get_recent_bookmarks(days=days, limit=limit, offset=offset)

    return {
        "bookmarks": [bookmark.model_dump() for bookmark in bookmarks],
        "total": len(bookmarks),
        "days": days,
        "offset": offset,
    }


@mcp.tool
async def list_bookmarks_by_tags(
    tags: list[str],
    from_date: str | None = None,
    to_date: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """List ALL bookmarks filtered by tags and optional date range.

    Args:
        tags: List of tags to filter by (1-3 tags)
        from_date: Start date in ISO format (YYYY-MM-DD), optional
        to_date: End date in ISO format (YYYY-MM-DD), optional
        limit: Maximum number of results to return (1-200, default 100)
        offset: Number of matching results to skip, for pagination (default 0)

    Note: Gets ALL bookmarks with specified tags, regardless of age.
    Very efficient for tag-based searches. Provides generous data for analysis.
    For single-tag queries, pagination is handled server-side by Pinboard, so
    e.g. offset=100 with limit=100 reliably returns the next 100 results even
    when there are thousands of matching bookmarks.
    """
    if not 1 <= len(tags) <= 3:
        raise ValueError("Must provide 1-3 tags")
    if not 1 <= limit <= 200:
        raise ValueError("Limit must be between 1 and 200")
    if offset < 0:
        raise ValueError("Offset must be non-negative")

    from_dt = None
    to_dt = None

    if from_date:
        try:
            from_dt = datetime.fromisoformat(from_date)
        except ValueError:
            raise ValueError("from_date must be in ISO format (YYYY-MM-DD)")

    if to_date:
        try:
            to_dt = datetime.fromisoformat(to_date)
        except ValueError:
            raise ValueError("to_date must be in ISO format (YYYY-MM-DD)")

    bookmarks = await client.get_bookmarks_by_tags(
        tags=tags, from_date=from_dt, to_date=to_dt, limit=limit, offset=offset
    )

    return {
        "bookmarks": [bookmark.model_dump() for bookmark in bookmarks],
        "total": len(bookmarks),
        "tags": tags,
        "from_date": from_date,
        "to_date": to_date,
        "offset": offset,
    }


@mcp.tool
async def list_untagged_bookmarks(offset: int = 0, limit: int = 100) -> dict[str, Any]:
    """Scan bookmarks (across your FULL history) for ones with no tags.

    Unlike list_recent_bookmarks/search_bookmarks_extended, this isn't bounded by
    a days-back window or an in-memory cache - it calls Pinboard's posts/all with
    start/results directly, so offset can walk your entire bookmark history.

    Args:
        offset: Position to start scanning from, in most-recent-first order
            (default 0). This is an index into ALL bookmarks, not into untagged
            ones - advance by the response's `scanned` value (not by how many
            bookmarks come back) to continue scanning without gaps.
        limit: How many bookmarks to scan in this call (1-500, default 100).
            The untagged bookmarks returned will usually be fewer than this,
            since it's the filtered subset of what was scanned.

    Returns bookmarks (the untagged ones found), scanned (total bookmarks checked
    in this page - add to offset for the next call), and has_more (false once
    scanned < limit, meaning you've reached the end of your bookmarks).
    """
    if offset < 0:
        raise ValueError("Offset must be non-negative")
    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500")

    bookmarks, scanned = await client.get_untagged_bookmarks(offset=offset, limit=limit)

    return {
        "bookmarks": [bookmark.model_dump() for bookmark in bookmarks],
        "total": len(bookmarks),
        "scanned": scanned,
        "offset": offset,
        "has_more": scanned == limit,
    }


@mcp.tool
async def list_tags() -> list[dict[str, Any]]:
    """List all tags with their usage counts."""
    tags = await client.get_all_tags()

    return [tag.model_dump() for tag in tags]


def main() -> None:
    """Main entry point."""
    global client

    try:
        # Check for help flag first
        if "--help" in sys.argv or "-h" in sys.argv:
            from pinboard_mcp_server import __version__

            print(f"Pinboard MCP Server v{__version__}")
            print("Read-only access to Pinboard.in bookmarks for LLMs via MCP")
            print()
            print("Usage: pinboard-mcp-server")
            print()
            print("Environment Variables:")
            print("  PINBOARD_TOKEN    Your Pinboard API token (username:token)")
            print()
            print("Get your token at: https://pinboard.in/settings/password")
            return

        # Get Pinboard API token
        token = os.getenv("PINBOARD_TOKEN")
        if not token:
            print(
                "Error: PINBOARD_TOKEN environment variable is required",
                file=sys.stderr,
            )
            print(
                "Get your token at: https://pinboard.in/settings/password",
                file=sys.stderr,
            )
            sys.exit(1)

        # Initialize Pinboard client
        client = PinboardClient(token)

        # Run the server
        mcp.run()
    except KeyboardInterrupt:
        print("\nServer stopped", file=sys.stderr)
    except Exception as e:
        print(f"Error starting server: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
