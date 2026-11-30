import json
import hashlib
import hmac
from datetime import datetime
import os
import re
from typing import Any
import pymysql

import httpx
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Header
from openai import AzureOpenAI
from pydantic import BaseModel, Field

MCP_URL = os.getenv(
    "MCP_URL",
    "https://mcp.progressiosolutions.com/mcp",
)

MCP_PROTOCOL_VERSION = os.getenv(
    "MCP_PROTOCOL_VERSION",
    "2025-06-18",
)

AZURE_OPENAI_ENDPOINT = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    "https://wiki-prod.openai.azure.com/",
)

AZURE_OPENAI_DEPLOYMENT = os.getenv(
    "AZURE_OPENAI_DEPLOYMENT",
    "gpt-4.1-mini",
)

AZURE_OPENAI_API_VERSION = os.getenv(
    "AZURE_OPENAI_API_VERSION",
    "2025-01-01-preview",
)

AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv(
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    "text-embedding-3-small",
)

EMBEDDING_DIMENSIONS = 1536

DB_HOST = os.getenv("DB_HOST", "mariadb")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_NAME = os.getenv("DB_NAME", "bookstack_ai")
DB_USER = os.getenv("DB_USER", "bookstack_ai_app")

DB_PASSWORD_FILE = os.getenv(
    "DB_PASSWORD_FILE",
    "/run/secrets/bookstack_ai_db_password",
)

BOOKSTACK_URL = os.getenv(
    "BOOKSTACK_URL",
    "http://bookstack",
).rstrip("/")

BOOKSTACK_SESSION_COOKIE = os.getenv(
    "BOOKSTACK_SESSION_COOKIE",
    "bookstack_session",
)

BOOKSTACK_INTERNAL_TOKEN_FILE = os.getenv(
    "BOOKSTACK_INTERNAL_TOKEN_FILE",
    "/run/secrets/bookstack_ai_internal_token",
)

def get_db_connection():
    """
    Create a MariaDB connection using Docker secret authentication.
    """

    if not os.path.isfile(DB_PASSWORD_FILE):
        raise RuntimeError(
            f"Database password secret not found: {DB_PASSWORD_FILE}"
        )

    with open(DB_PASSWORD_FILE, "r", encoding="utf-8") as secret_file:
        db_password = secret_file.read().rstrip("\r\n")

    if not db_password:
        raise RuntimeError("Database password secret is empty")

    return pymysql.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=db_password,
        database=DB_NAME,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=10,
        autocommit=False,
    )

def get_existing_document(
    bookstack_page_id: int,
) -> dict[str, Any] | None:
    """
    Retrieve an indexed document by its BookStack page ID.
    """

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, content_hash
                FROM documents
                WHERE bookstack_page_id = %s
                """,
                (bookstack_page_id,),
            )

            return cursor.fetchone()

    finally:
        connection.close()
def deactivate_empty_document(bookstack_page_id: int) -> bool:
    """
    Deactivate an indexed document when its published page is confirmed
    to contain genuinely empty HTML.

    Retain the document and chunks for audit/history.
    """

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE documents
                SET
                    is_active = 0,
                    missing_scan_count = 0,
                    deactivated_at = CURRENT_TIMESTAMP(6)
                WHERE bookstack_page_id = %s
                  AND is_active = 1
                """,
                (bookstack_page_id,),
            )

            deactivated = cursor.rowcount == 1

        connection.commit()
        return deactivated

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

def update_document_metadata(
    bookstack_page_id: int,
    title: str,
    slug: str | None,
    url: str,
    source_updated_at: str | None,
    bookstack_book_id: int | None,
    bookstack_chapter_id: int | None,
    book_slug: str | None,
    revision_count: int | None,
) -> bool:
    """
    Update BookStack metadata without modifying chunks or embeddings.
    Classification fields are intentionally preserved.
    """

    updated_at = None

    if source_updated_at:
        updated_at = datetime.fromisoformat(
            source_updated_at.replace("Z", "+00:00")
        ).replace(tzinfo=None)

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE documents
                SET
                    title = %s,
                    slug = %s,
                    url = %s,
                    source_updated_at = %s,
                    bookstack_book_id = %s,
                    bookstack_chapter_id = %s,
                    book_slug = %s,
                    revision_count = %s,
                    is_active = 1,
                    missing_scan_count = 0,
                    deactivated_at = NULL
                WHERE bookstack_page_id = %s
                """,
                (
                    title,
                    slug,
                    url,
                    updated_at,
                    bookstack_book_id,
                    bookstack_chapter_id,
                    book_slug,
                    revision_count,
                    bookstack_page_id,
                ),
            )

            cursor.execute(
                """
                SELECT id
                FROM documents
                WHERE bookstack_page_id = %s
                """,
                (bookstack_page_id,),
            )
            exists = cursor.fetchone() is not None

        connection.commit()
        return exists

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def save_document_with_chunks(
    bookstack_page_id: int,
    title: str,
    slug: str | None,
    url: str,
    source_updated_at: str | None,
    content_hash: str,
    bookstack_book_id: int | None,
    bookstack_chapter_id: int | None,
    book_slug: str | None,
    revision_count: int | None,
    chunks: list[tuple[str, list[float]]],
) -> int:
    """
    Save document metadata and replace its chunks atomically.

    Each chunk contains:
        (chunk_text, embedding)
    """

    updated_at = None

    if source_updated_at:
        updated_at = datetime.fromisoformat(
            source_updated_at.replace("Z", "+00:00")
        ).replace(tzinfo=None)

    for chunk_text, embedding in chunks:
        if not chunk_text.strip():
            raise ValueError("Chunk text cannot be empty")

        if len(embedding) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSIONS} embedding dimensions, "
                f"received {len(embedding)}"
            )

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (
                    bookstack_page_id,
                    title,
                    slug,
                    url,
                    source_updated_at,
                    content_hash,
                    bookstack_book_id,
                    bookstack_chapter_id,
                    book_slug,
                    revision_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    title = VALUES(title),
                    slug = VALUES(slug),
                    url = VALUES(url),
                    source_updated_at = VALUES(source_updated_at),
                    content_hash = VALUES(content_hash),
                    bookstack_book_id = VALUES(bookstack_book_id),
                    bookstack_chapter_id = VALUES(bookstack_chapter_id),
                    book_slug = VALUES(book_slug),
                    revision_count = VALUES(revision_count),
                    is_active = 1,
                    missing_scan_count = 0,
                    deactivated_at = NULL,
                    indexed_at = CURRENT_TIMESTAMP(6)
                """,
                (
                    bookstack_page_id,
                    title,
                    slug,
                    url,
                    updated_at,
                    content_hash,
                    bookstack_book_id,
                    bookstack_chapter_id,
                    book_slug,
                    revision_count,
                ),
            )

            cursor.execute(
                """
                SELECT id
                FROM documents
                WHERE bookstack_page_id = %s
                """,
                (bookstack_page_id,),
            )

            document = cursor.fetchone()

            if not document:
                raise RuntimeError("Failed to retrieve saved document")

            document_id = document["id"]

            cursor.execute(
                "DELETE FROM chunks WHERE document_id = %s",
                (document_id,),
            )

            for chunk_index, (text, embedding) in enumerate(chunks):
                cursor.execute(
                    """
                    INSERT INTO chunks (
                        document_id,
                        chunk_index,
                        chunk_text,
                        embedding
                    )
                    VALUES (%s, %s, %s, VEC_FromText(%s))
                    """,
                    (
                        document_id,
                        chunk_index,
                        text,
                        json.dumps(embedding),
                    ),
                )

        connection.commit()
        return document_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


app = FastAPI(
    title="BookStack AI",
    version="0.2.0",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class Source(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


def clean_html(html: str) -> str:
    """Convert BookStack HTML into clean readable text."""
    soup = BeautifulSoup(html or "", "html.parser")

    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    text = soup.get_text("\n")

    lines = []

    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()

        if line:
            lines.append(line)

    return "\n".join(lines)


def chunk_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[str]:
    """
    Split cleaned text into overlapping chunks.

    Prefer paragraph and sentence boundaries when possible.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size // 2:
        raise ValueError("overlap must be between 0 and half the chunk size")

    text = text.strip()

    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            min_boundary = start + (chunk_size * 2 // 3)

            paragraph_boundary = text.rfind(
                "\n",
                min_boundary,
                end,
            )

            sentence_boundary = text.rfind(
                ". ",
                min_boundary,
                end,
            )

            boundary = max(
                paragraph_boundary,
                sentence_boundary,
            )

            if boundary > start:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = end - overlap

    return chunks

def calculate_content_hash(text: str) -> str:
    """
    Generate a SHA-256 hash for normalized page content.
    """

    normalized_text = text.strip()

    return hashlib.sha256(
        normalized_text.encode("utf-8")
    ).hexdigest()


class MCPClient:
    def __init__(self, url: str):
        self.url = url
        self.session_id: str | None = None
        self.request_id = 0

    async def initialize(self) -> None:
        self.request_id += 1

        payload = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "bookstack-ai",
                    "version": "0.2.0",
                },
            },
        }

        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
            "Origin": "https://wiki.progressiosolutions.com",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                self.url,
                headers=headers,
                json=payload,
            )

        response.raise_for_status()

        session_id = response.headers.get("mcp-session-id")

        if not session_id:
            raise RuntimeError("MCP server did not return a session ID")

        self.session_id = session_id

    @staticmethod
    def _parse_sse(response_text: str) -> dict[str, Any]:
        """Parse a JSON-RPC message from an SSE response."""

        for line in response_text.splitlines():
            if line.startswith("data: "):
                return json.loads(line[6:])

        raise RuntimeError(
            "MCP response did not contain an SSE data message"
        )

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:

        if not self.session_id:
            await self.initialize()

        self.request_id += 1

        payload = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
            },
        }

        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
            "Mcp-Session-Id": self.session_id,
            "Origin": "https://wiki.progressiosolutions.com",
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                self.url,
                headers=headers,
                json=payload,
            )

        response.raise_for_status()

        result = self._parse_sse(response.text)

        if "error" in result:
            raise RuntimeError(str(result["error"]))

        mcp_result = result.get("result", {})

        if mcp_result.get("isError"):
            content = mcp_result.get("content", [])

            messages = [
                item.get("text", "")
                for item in content
                if item.get("type") == "text"
            ]

            raise RuntimeError(
                "\n".join(messages) or "MCP tool returned an error"
            )

        return mcp_result


def extract_search_results(
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Extract search results from structuredContent or text content.
    """

    structured = result.get("structuredContent")

    if isinstance(structured, dict):
        results = structured.get("results", [])

        if isinstance(results, list):
            return results

    content = result.get("content", [])

    if not isinstance(content, list):
        return []

    for item in content:
        if item.get("type") != "text":
            continue

        try:
            data = json.loads(item["text"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue

        results = data.get("results", [])

        if isinstance(results, list):
            return results

    return []


def extract_page_data(
    result: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract page data from structuredContent or text content.
    """

    structured = result.get("structuredContent")

    if isinstance(structured, dict):
        data = structured.get("data", {})

        if isinstance(data, dict):
            return data

    content = result.get("content", [])

    if not isinstance(content, list):
        return {}

    for item in content:
        if item.get("type") != "text":
            continue

        try:
            data = json.loads(item["text"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue

        page_data = data.get("data", {})

        if isinstance(page_data, dict):
            return page_data

    return {}


def extract_list_data(
    result: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Extract page records and pagination metadata from bookstack_list_content.
    """

    def parse_payload(
        payload: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        if not isinstance(payload, dict):
            return None

        listing = payload.get("data")
        metadata = payload.get("metadata", {})

        if isinstance(listing, dict):
            items = listing.get("data")

            if not isinstance(metadata, dict) or not metadata:
                metadata = {
                    key: listing[key]
                    for key in ("total", "count", "returned", "offset")
                    if key in listing
                }
        elif isinstance(listing, list):
            items = listing
        else:
            return None

        if not isinstance(items, list):
            return None

        clean_items = [
            item for item in items
            if isinstance(item, dict)
        ]

        if not isinstance(metadata, dict):
            metadata = {}

        return clean_items, metadata

    structured = result.get("structuredContent")
    parsed = parse_payload(structured)

    if parsed is not None:
        return parsed

    content = result.get("content", [])

    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "text":
                continue

            try:
                payload = json.loads(item["text"])
            except (KeyError, TypeError, json.JSONDecodeError):
                continue

            parsed = parse_payload(payload)

            if parsed is not None:
                return parsed

    return [], {}


async def list_all_bookstack_pages(
    mcp: MCPClient,
    batch_size: int = 100,
) -> list[dict[str, Any]]:
    """
    Retrieve and validate the complete BookStack page listing.

    An incomplete or inconsistent listing raises an exception. Callers
    must never treat a failed listing as an empty or complete index.
    """

    if not 1 <= batch_size <= 100:
        raise ValueError("batch_size must be between 1 and 100")

    pages: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    offset = 0
    expected_total: int | None = None

    while True:
        result = await mcp.call_tool(
            "bookstack_list_content",
            {
                "entity_type": "pages",
                "offset": offset,
                "count": batch_size,
            },
        )

        if not isinstance(result, dict) or result.get("isError"):
            raise RuntimeError(
                f"MCP page listing failed at offset {offset}"
            )

        structured = result.get("structuredContent")

        if not isinstance(structured, dict):
            raise RuntimeError(
                f"MCP returned no valid structured response at offset {offset}"
            )

        if structured.get("success") is not True:
            raise RuntimeError(
                f"MCP did not confirm listing success at offset {offset}"
            )

        if structured.get("entity_type") != "pages":
            raise RuntimeError(
                f"Expected pages listing, received "
                f"{structured.get('entity_type')!r}"
            )

        metadata = structured.get("metadata")
        data = structured.get("data")

        if not isinstance(metadata, dict):
            raise RuntimeError("MCP listing metadata is missing or invalid")

        if metadata.get("offset") != offset:
            raise RuntimeError(
                f"Unexpected pagination offset: "
                f"expected {offset}, received {metadata.get('offset')!r}"
            )

        total = metadata.get("total")

        if (
            not isinstance(total, int)
            or isinstance(total, bool)
            or total < 0
        ):
            raise RuntimeError("MCP returned an invalid total page count")

        if expected_total is None:
            expected_total = total
        elif total != expected_total:
            raise RuntimeError(
                f"Page total changed during listing: "
                f"{expected_total} to {total}"
            )

        if not isinstance(data, dict):
            raise RuntimeError("MCP listing data is missing or invalid")

        batch = data.get("data")
        nested_total = data.get("total")

        if not isinstance(batch, list):
            raise RuntimeError("MCP page records are missing or invalid")

        if nested_total != expected_total:
            raise RuntimeError(
                "MCP listing totals disagree between metadata and data"
            )

        if len(batch) > batch_size:
            raise RuntimeError("MCP returned more records than requested")

        remaining = expected_total - len(pages)

        if len(batch) > remaining:
            raise RuntimeError("MCP returned more pages than its reported total")

        if not batch and remaining > 0:
            raise RuntimeError(
                f"MCP returned an empty batch before listing completion "
                f"({len(pages)}/{expected_total})"
            )

        for page in batch:
            if not isinstance(page, dict):
                raise RuntimeError("MCP returned an invalid page record")

            page_id = page.get("id")

            if (
                not isinstance(page_id, int)
                or isinstance(page_id, bool)
                or page_id <= 0
            ):
                raise RuntimeError(
                    f"MCP returned an invalid page ID: {page_id!r}"
                )

            if page_id in seen_ids:
                raise RuntimeError(
                    f"MCP returned duplicate page ID: {page_id}"
                )

            seen_ids.add(page_id)
            pages.append(page)

        if len(pages) == expected_total:
            break

        offset += len(batch)

    if len(pages) != expected_total:
        raise RuntimeError(
            f"Incomplete BookStack listing: "
            f"received {len(pages)} of {expected_total} pages"
        )

    return pages


async def search_bookstack(
    mcp: MCPClient,
    query: str,
) -> list[dict[str, Any]]:
    """
    Search BookStack using both the original question and
    keyword-focused queries.

    BookStack search is lexical rather than semantic. A natural-language
    question such as:

        Where is our Container Apps environment?

    may return nothing, while:

        Container Apps

    returns the relevant page.
    """

    stop_words = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "tell",
        "that",
        "the",
        "their",
        "this",
        "to",
        "us",
        "was",
        "what",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }

    words = re.findall(
        r"[A-Za-z0-9][A-Za-z0-9_-]*",
        query,
    )

    keywords = [
        word
        for word in words
        if word.lower() not in stop_words and len(word) >= 2
    ]

    searches: list[str] = []

    # Keyword-focused query.
    if keywords:
        searches.append(" ".join(keywords))

    # Original question.
    original_query = query.strip()

    if original_query and original_query not in searches:
        searches.append(original_query)

    # Adjacent keyword pairs.
    for index in range(len(keywords) - 1):
        phrase = (
            f"{keywords[index]} "
            f"{keywords[index + 1]}"
        )

        if phrase not in searches:
            searches.append(phrase)

    # Individual keywords can help when the page title contains
    # only one important term.
    for keyword in keywords:
        if keyword not in searches:
            searches.append(keyword)

    results_by_id: dict[int, dict[str, Any]] = {}

    for search_query in searches[:8]:
        result = await mcp.call_tool(
            "bookstack_search",
            {
                "query": search_query,
                "count": 10,
            },
        )

        results = extract_search_results(result)

        for item in results:
            item_id = item.get("id")

            if item_id is not None:
                results_by_id[item_id] = item

    return list(results_by_id.values())


async def read_page(
    mcp: MCPClient,
    page_id: int,
) -> dict[str, Any]:
    """
    Read and validate a complete BookStack page.

    Failed, malformed, or mismatched responses raise an exception.
    They must never be interpreted as unpublished or empty pages.
    """

    result = await mcp.call_tool(
        "bookstack_content_crud",
        {
            "action": "read_page",
            "content_id": page_id,
        },
    )

    if not isinstance(result, dict) or result.get("isError"):
        raise RuntimeError(
            f"MCP failed to read BookStack page {page_id}"
        )

    structured = result.get("structuredContent")

    if not isinstance(structured, dict):
        raise RuntimeError(
            f"MCP returned no valid structured response for page {page_id}"
        )

    if structured.get("success") is not True:
        raise RuntimeError(
            f"MCP did not confirm successful read of page {page_id}"
        )

    if structured.get("operation") != "read":
        raise RuntimeError(
            f"Unexpected MCP operation for page {page_id}: "
            f"{structured.get('operation')!r}"
        )

    if structured.get("entity_type") != "page":
        raise RuntimeError(
            f"Expected a page response for {page_id}, received "
            f"{structured.get('entity_type')!r}"
        )

    page = structured.get("data")

    if not isinstance(page, dict):
        raise RuntimeError(
            f"MCP returned invalid page data for page {page_id}"
        )

    returned_id = page.get("id")

    if (
        not isinstance(returned_id, int)
        or isinstance(returned_id, bool)
        or returned_id != page_id
    ):
        raise RuntimeError(
            f"MCP returned a mismatched page ID for {page_id}: "
            f"{returned_id!r}"
        )

    return page


def create_openai_client() -> AzureOpenAI:
    """
    Create an Azure OpenAI client using the VM's managed identity.

    No API key is stored in the container.
    """

    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    return AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_ad_token_provider=token_provider,
        api_version=AZURE_OPENAI_API_VERSION,
    )

def generate_embedding(text: str) -> list[float]:
    """
    Generate a vector embedding using Azure AI Foundry.
    """

    text = text.strip()

    if not text:
        raise ValueError("Cannot generate an embedding for empty text")

    client = create_openai_client()

    response = client.embeddings.create(
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        input=text,
    )

    embedding = response.data[0].embedding

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
            f"received {len(embedding)}"
        )

    return embedding


def search_similar_chunks(
    query: str,
    authorized_page_ids: set[int],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """
    Hybrid retrieval using vector, FULLTEXT and exact-term search.
    Reciprocal Rank Fusion combines the three ranked result sets.
    """

    if not authorized_page_ids:
        return []

    page_ids = sorted(authorized_page_ids)

    if any(
        not isinstance(page_id, int)
        or isinstance(page_id, bool)
        or page_id <= 0
        for page_id in page_ids
    ):
        raise ValueError("Invalid authorized BookStack page IDs")

    page_id_placeholders = ", ".join(
        ["%s"] * len(page_ids)
    )
    page_id_params = tuple(page_ids)

    query_embedding = generate_embedding(query)
    candidate_limit = max(limit * 4, 30)

    identifiers = list(dict.fromkeys(
        re.findall(r"\b[A-Z]{2,}\b|\b[A-Z]\d+\b", query)
    ))

    normalized_query = re.sub(r"[-–—]+", " ", query.lower())
    exact_phrases = []

    if (
        "prior art" in normalized_query
        or "freedom to operate" in normalized_query
        or re.search(r"\bfto\b", normalized_query)
    ):
        exact_phrases.extend([
            "IP Analyst",
            "IP Analyst & Administrator",
            "IP Management",
            "patentability",
            "patent landscape",
            "RACI",
            "prior art, patentability and FTO search",
            "formal FTO opinion",
        ])

    exact_phrases = list(dict.fromkeys(exact_phrases))

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            base_select = """
                SELECT
                    c.id AS chunk_id,
                    d.bookstack_page_id,
                    d.title,
                    d.url,
                    d.bookstack_book_id,
                    d.bookstack_chapter_id,
                    d.book_slug,
                    d.revision_count,
                    d.document_type,
                    d.authority_level,
                    d.classification_source,
                    c.chunk_text
                FROM chunks c
                INNER JOIN documents d
                    ON d.id = c.document_id
            """

            # 1. Vector retrieval.
            cursor.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    d.bookstack_page_id,
                    d.title,
                    d.url,
                    d.bookstack_book_id,
                    d.bookstack_chapter_id,
                    d.book_slug,
                    d.revision_count,
                    d.document_type,
                    d.authority_level,
                    d.classification_source,
                    c.chunk_text,
                    VEC_DISTANCE_COSINE(
                        c.embedding,
                        VEC_FromText(%s)
                    ) AS distance
                FROM chunks c
                INNER JOIN documents d
                    ON d.id = c.document_id
                WHERE d.is_active = 1
                    AND d.bookstack_page_id IN ({page_id_placeholders})
                ORDER BY distance ASC
                LIMIT %s
                """.format(page_id_placeholders=page_id_placeholders),
                (
                    json.dumps(query_embedding),
                    *page_id_params,
                    candidate_limit,
                ),
            )
            vector_rows = cursor.fetchall()

            # 2. FULLTEXT retrieval.
            cursor.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    d.bookstack_page_id,
                    d.title,
                    d.url,
                    d.bookstack_book_id,
                    d.bookstack_chapter_id,
                    d.book_slug,
                    d.revision_count,
                    d.document_type,
                    d.authority_level,
                    d.classification_source,
                    c.chunk_text,
                    MATCH(c.chunk_text)
                        AGAINST (%s IN NATURAL LANGUAGE MODE) AS relevance
                FROM chunks c
                INNER JOIN documents d
                    ON d.id = c.document_id
                WHERE d.is_active = 1
                    AND MATCH(c.chunk_text)
                        AGAINST (%s IN NATURAL LANGUAGE MODE)
                    AND d.bookstack_page_id IN ({page_id_placeholders})
                ORDER BY relevance DESC
                LIMIT %s
                """.format(page_id_placeholders=page_id_placeholders),
                (
                    query,
                    query,
                    *page_id_params,
                    candidate_limit,
                ),
            )
            fulltext_rows = cursor.fetchall()

            # 3. Exact matching for short identifiers and domain phrases.
            matchers = []

            for identifier in identifiers:
                pattern = (
                    r"(^|[^[:alnum:]])"
                    + re.escape(identifier)
                    + r"([^[:alnum:]]|$)"
                )
                matchers.append(("REGEXP", pattern))

            for phrase in exact_phrases:
                matchers.append(("LIKE", f"%{phrase.lower()}%"))

            exact_rows = []

            if matchers:
                score_parts = []
                where_parts = []
                score_params = []
                where_params = []

                phrase_weights = {
                    "formal fto opinion": 1000,
                    "prior art, patentability and fto search": 1000,
                    "ip analyst & administrator": 10,
                    "ip analyst": 3,
                    "ip management": 3,
                    "patentability": 2,
                    "patent landscape": 2,
                    "raci": 2,
                }

                for matcher_type, pattern in matchers:
                    if matcher_type == "REGEXP":
                        expression = "c.chunk_text REGEXP %s"
                        weight = 1
                    else:
                        expression = "LOWER(c.chunk_text) LIKE %s"
                        phrase = pattern[1:-1]
                        weight = phrase_weights.get(phrase, 1)

                    score_parts.append(
                        f"(CASE WHEN {expression} THEN %s ELSE 0 END)"
                    )
                    where_parts.append(expression)
                    score_params.extend([pattern, weight])
                    where_params.append(pattern)

                exact_sql = f"""
                    SELECT
                        c.id AS chunk_id,
                        d.bookstack_page_id,
                        d.title,
                        d.url,
                        d.bookstack_book_id,
                        d.bookstack_chapter_id,
                        d.book_slug,
                        d.revision_count,
                        d.document_type,
                        d.authority_level,
                        d.classification_source,
                        c.chunk_text,
                        ({' + '.join(score_parts)}) AS exact_matches
                    FROM chunks c
                    INNER JOIN documents d
                        ON d.id = c.document_id
                    WHERE d.is_active = 1
                        AND ({' OR '.join(where_parts)})
                        AND d.bookstack_page_id IN ({page_id_placeholders})
                    ORDER BY exact_matches DESC
                    LIMIT %s
                """.format(page_id_placeholders=page_id_placeholders)

                cursor.execute(
                    exact_sql,
                    tuple(
                        score_params
                        + where_params
                        + list(page_id_params)
                        + [candidate_limit]
                    ),
                )
                exact_rows = cursor.fetchall()

            # Merge by chunk ID and calculate Reciprocal Rank Fusion.
            merged = {}

            for method, rows in (
                ("vector", vector_rows),
                ("fulltext", fulltext_rows),
                ("exact", exact_rows),
            ):
                for rank, row in enumerate(rows, start=1):
                    chunk_id = row["chunk_id"]

                    if chunk_id not in merged:
                        merged[chunk_id] = {
                            "id": row["bookstack_page_id"],
                            "name": row["title"],
                            "title": row["title"],
                            "url": row["url"],
                            "bookstack_book_id": row["bookstack_book_id"],
                            "bookstack_chapter_id": row["bookstack_chapter_id"],
                            "book_slug": row["book_slug"],
                            "revision_count": row["revision_count"],
                            "document_type": row["document_type"],
                            "authority_level": row["authority_level"],
                            "classification_source": row["classification_source"],
                            "html": row["chunk_text"],
                            "chunk_id": chunk_id,
                            "distance": None,
                            "vector_rank": None,
                            "fulltext_rank": None,
                            "exact_rank": None,
                            "retrieval_methods": [],
                            "rrf_score": 0.0,
                        }

                    item = merged[chunk_id]
                    item[f"{method}_rank"] = rank
                    item["retrieval_methods"].append(method)

                    if method == "vector":
                        item["distance"] = float(row["distance"])

                    item["rrf_score"] += 1.0 / (60 + rank)

            # Rank by RRF, while reserving slots for strong exact matches.
            ranked_documents = sorted(
                merged.values(),
                key=lambda item: item["rrf_score"],
                reverse=True,
            )

            exact_documents = sorted(
                (
                    item for item in merged.values()
                    if item["exact_rank"] is not None
                ),
                key=lambda item: (
                    item["exact_rank"],
                    -item["rrf_score"],
                ),
            )

            exact_quota = min(3, limit, len(exact_documents))

            selected = []
            selected_ids = set()

            for item in exact_documents[:exact_quota]:
                selected.append(item)
                selected_ids.add(item["chunk_id"])

            for item in ranked_documents:
                if len(selected) >= limit:
                    break

                if item["chunk_id"] not in selected_ids:
                    selected.append(item)
                    selected_ids.add(item["chunk_id"])

            return selected

    finally:
        connection.close()




def acquire_sync_lock():
    """
    Acquire a MariaDB advisory lock to prevent overlapping index runs.

    The returned connection must remain open until release_sync_lock().
    """

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT GET_LOCK(%s, 0) AS acquired",
                ("bookstack_ai_sync",),
            )
            result = cursor.fetchone()

        if not result or result.get("acquired") != 1:
            connection.close()
            return None

        return connection

    except Exception:
        connection.close()
        raise


def release_sync_lock(connection) -> None:
    """Release the advisory lock and close its connection."""

    if connection is None:
        return

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT RELEASE_LOCK(%s)",
                ("bookstack_ai_sync",),
            )
        connection.commit()
    except Exception as exc:
        print(f"WARNING: Could not release sync lock cleanly: {exc}")
    finally:
        connection.close()


def create_sync_run() -> int:
    """Create a synchronization history record."""

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO sync_runs (status)
                VALUES ('running')
                """
            )
            run_id = cursor.lastrowid

        connection.commit()
        return int(run_id)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def finish_sync_run(
    run_id: int,
    status: str,
    stats: dict[str, Any],
) -> None:
    """Persist final synchronization statistics."""

    if status not in {"completed", "partial", "failed"}:
        raise ValueError(f"Invalid sync status: {status}")

    errors = stats.get("errors", [])
    error_summary = (
        json.dumps(errors, ensure_ascii=False)[:60000]
        if errors
        else None
    )

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE sync_runs
                SET
                    finished_at = CURRENT_TIMESTAMP(6),
                    status = %s,
                    pages_discovered = %s,
                    indexed_count = %s,
                    unchanged_count = %s,
                    metadata_updated_count = %s,
                    skipped_count = %s,
                    failed_count = %s,
                    deactivated_count = %s,
                    error_summary = %s
                WHERE id = %s
                """,
                (
                    status,
                    stats["total"],
                    stats["indexed"],
                    stats["unchanged"],
                    stats["metadata_updated"],
                    stats["skipped"],
                    stats["failed"],
                    stats["deactivated"],
                    error_summary,
                    run_id,
                ),
            )

            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"Could not finalize sync run {run_id}"
                )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def reset_missing_scan_counts() -> None:
    """
    Break the consecutive-complete-scan sequence after an incomplete run.
    """

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE documents
                SET missing_scan_count = 0
                WHERE is_active = 1
                  AND missing_scan_count <> 0
                """
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def reconcile_missing_pages(
    published_page_ids: set[int],
) -> int:
    """
    Increment missing counters and deactivate after two complete scans.

    Documents and chunks are retained. Only lifecycle fields are changed.
    """

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            if not published_page_ids:
                cursor.execute(
                    """
                    SELECT COUNT(*) AS active_count
                    FROM documents
                    WHERE is_active = 1
                    """
                )
                active_count = cursor.fetchone()["active_count"]

                if active_count > 0:
                    raise RuntimeError(
                        "Refusing missing-page reconciliation: "
                        "zero published pages were discovered while "
                        f"{active_count} indexed documents remain active."
                    )

            if published_page_ids:
                placeholders = ", ".join(
                    ["%s"] * len(published_page_ids)
                )
                exclusion = (
                    f"bookstack_page_id NOT IN ({placeholders})"
                )
                parameters = tuple(sorted(published_page_ids))
            else:
                exclusion = "1 = 1"
                parameters = ()

            cursor.execute(
                f"""
                UPDATE documents
                SET missing_scan_count = missing_scan_count + 1
                WHERE is_active = 1
                  AND {exclusion}
                """,
                parameters,
            )

            cursor.execute(
                f"""
                UPDATE documents
                SET
                    is_active = 0,
                    deactivated_at = CURRENT_TIMESTAMP(6)
                WHERE is_active = 1
                  AND missing_scan_count >= 2
                  AND {exclusion}
                """,
                parameters,
            )

            deactivated_count = cursor.rowcount

        connection.commit()
        return int(deactivated_count)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


async def index_bookstack_pages() -> dict[str, Any]:
    """
    Synchronize BookStack pages with the RAG index.

    Missing documents are deactivated only after two consecutive
    complete scans. Incomplete scans reset missing counters and never
    perform missing-page reconciliation.
    """

    stats = {
        "total": 0,
        "indexed": 0,
        "unchanged": 0,
        "metadata_updated": 0,
        "skipped": 0,
        "failed": 0,
        "deactivated": 0,
        "errors": [],
        "status": "failed",
    }

    lock_connection = acquire_sync_lock()

    if lock_connection is None:
        stats["status"] = "skipped"
        stats["errors"].append({
            "page_id": None,
            "error": "Another synchronization run already holds the lock.",
        })
        print("Synchronization skipped: another run is active.")
        return stats

    run_id = None
    final_status = "failed"

    try:
        run_id = create_sync_run()

        mcp = MCPClient(MCP_URL)
        pages = await list_all_bookstack_pages(mcp)
        stats["total"] = len(pages)

        published_page_ids: set[int] = set()
        scan_complete = True

        for page in pages:
            page_id = page["id"]

            try:
                # Read every listed page, including possible drafts/templates.
                # The full read is authoritative for publication status.
                full_page = await read_page(mcp, page_id)

                if full_page.get("draft") or full_page.get("template"):
                    stats["skipped"] += 1
                    print(
                        f"Skipping confirmed unpublished page {page_id}"
                    )
                    continue

                published_page_ids.add(page_id)

                title = (
                    full_page.get("name")
                    or page.get("name")
                    or f"BookStack Page {page_id}"
                )

                slug = full_page.get("slug") or page.get("slug")

                url = (
                    f"https://wiki.progressiosolutions.com/pages/{slug}"
                    if slug
                    else ""
                )

                source_updated_at = (
                    full_page.get("updated_at")
                    or page.get("updated_at")
                )

                bookstack_book_id = (
                    full_page.get("book_id")
                    or page.get("book_id")
                )

                bookstack_chapter_id = (
                    full_page.get("chapter_id")
                    or page.get("chapter_id")
                )

                book_slug = (
                    full_page.get("book_slug")
                    or page.get("book_slug")
                )

                revision_count = (
                    full_page.get("revision_count")
                    if full_page.get("revision_count") is not None
                    else page.get("revision_count")
                )

                html = full_page.get("html")

                if not isinstance(html, str):
                    stats["skipped"] += 1
                    scan_complete = False
                    stats["errors"].append({
                        "page_id": page_id,
                        "error": "Published page returned invalid HTML data.",
                    })
                    continue

                if not html.strip():
                    # A published page with genuinely empty HTML is valid.
                    # Keep it in the published-page set, but deactivate any
                    # previously indexed content for this page.
                    stats["skipped"] += 1

                    if deactivate_empty_document(page_id):
                        stats["deactivated"] += 1
                        print(
                            f"Deactivated previously indexed empty page {page_id}"
                        )

                    continue

                cleaned_text = clean_html(html)

                if not cleaned_text:
                    stats["skipped"] += 1
                    scan_complete = False
                    stats["errors"].append({
                        "page_id": page_id,
                        "error": "Published page produced no searchable text.",
                    })
                    continue

                content_hash = calculate_content_hash(cleaned_text)
                existing = get_existing_document(page_id)

                if (
                    existing
                    and existing["content_hash"] == content_hash
                ):
                    metadata_exists = update_document_metadata(
                        bookstack_page_id=page_id,
                        title=title,
                        slug=slug,
                        url=url,
                        source_updated_at=source_updated_at,
                        bookstack_book_id=bookstack_book_id,
                        bookstack_chapter_id=bookstack_chapter_id,
                        book_slug=book_slug,
                        revision_count=revision_count,
                    )

                    if not metadata_exists:
                        raise RuntimeError(
                            "Document disappeared during metadata synchronization."
                        )

                    stats["unchanged"] += 1
                    stats["metadata_updated"] += 1
                    continue

                text_chunks = chunk_text(cleaned_text)

                if not text_chunks:
                    stats["skipped"] += 1
                    scan_complete = False
                    stats["errors"].append({
                        "page_id": page_id,
                        "error": "Published page produced no valid chunks.",
                    })
                    continue

                embedded_chunks = []

                for text_chunk in text_chunks:
                    embedding = generate_embedding(text_chunk)
                    embedded_chunks.append((text_chunk, embedding))

                save_document_with_chunks(
                    bookstack_page_id=page_id,
                    title=title,
                    slug=slug,
                    url=url,
                    source_updated_at=source_updated_at,
                    content_hash=content_hash,
                    bookstack_book_id=bookstack_book_id,
                    bookstack_chapter_id=bookstack_chapter_id,
                    book_slug=book_slug,
                    revision_count=revision_count,
                    chunks=embedded_chunks,
                )

                stats["indexed"] += 1

                print(
                    f"Indexed page {page_id}: {title} "
                    f"({len(embedded_chunks)} chunks)"
                )

            except Exception as exc:
                scan_complete = False
                stats["failed"] += 1
                stats["errors"].append({
                    "page_id": page_id,
                    "error": str(exc),
                })
                print(f"Failed to index page {page_id}: {exc}")

        if scan_complete:
            stats["deactivated"] += reconcile_missing_pages(
                published_page_ids
            )
            final_status = "completed"
        else:
            # A partial scan must not count as evidence of deletion.
            reset_missing_scan_counts()
            final_status = "partial"

    except Exception as exc:
        stats["failed"] += 1
        stats["errors"].append({
            "page_id": None,
            "error": str(exc),
        })
        print(f"Synchronization failed: {exc}")

        try:
            reset_missing_scan_counts()
        except Exception as reset_exc:
            stats["errors"].append({
                "page_id": None,
                "error": (
                    "Could not reset missing-page counters after failure: "
                    f"{reset_exc}"
                ),
            })

        final_status = "failed"

    finally:
        if run_id is not None:
            try:
                finish_sync_run(run_id, final_status, stats)
            except Exception as exc:
                stats["errors"].append({
                    "page_id": None,
                    "error": f"Could not finalize sync history: {exc}",
                })
                final_status = "failed"

        release_sync_lock(lock_connection)

    stats["status"] = final_status

    print(
        "BookStack synchronization finished: "
        f"status={final_status}, "
        f"discovered={stats['total']}, "
        f"indexed={stats['indexed']}, "
        f"unchanged={stats['unchanged']}, "
        f"skipped={stats['skipped']}, "
        f"failed={stats['failed']}, "
        f"deactivated={stats['deactivated']}"
    )

    return stats


def expand_raci_tables(text: str) -> str:
    """
    Append explicit activity-to-role mappings from flattened RACI tables.

    The parser derives the column names and number of columns from
    the table itself. It does not assume any particular organization.
    Original source text is preserved.
    """

    lines = [line.strip() for line in text.splitlines()]
    code_pattern = re.compile(
        r"^(?:A/R|R/A|A|R|C|I|[-–—])(?:\s*\([^)]*\))?$",
        re.IGNORECASE,
    )

    normalized_tables = []

    for activity_index, line in enumerate(lines):
        if line.casefold() != "activity":
            continue

        # Find the first complete activity row following the headers.
        first_row = None
        headers = []

        for candidate in range(activity_index + 3, len(lines)):
            candidate_headers = [
                item for item in lines[activity_index + 1:candidate]
                if item
            ]

            column_count = len(candidate_headers)

            if column_count < 2:
                continue

            if candidate + column_count >= len(lines):
                continue

            cells = lines[candidate + 1:candidate + 1 + column_count]

            if (
                lines[candidate]
                and all(code_pattern.fullmatch(cell) for cell in cells)
            ):
                first_row = candidate
                headers = candidate_headers
                break

        if first_row is None:
            continue

        rows = []
        index = first_row
        column_count = len(headers)

        while index + column_count < len(lines):
            activity = lines[index]

            if not activity:
                break

            cells = lines[index + 1:index + 1 + column_count]

            if not all(code_pattern.fullmatch(cell) for cell in cells):
                break

            assignments = " | ".join(
                f"{header}={cell}"
                for header, cell in zip(headers, cells)
            )

            interpretations = []

            for header, cell in zip(headers, cells):
                code = cell.split("(", 1)[0].strip().upper()

                meanings = {
                    "A/R": (
                        "responsible for doing the work and accountable "
                        "for signing off"
                    ),
                    "R/A": (
                        "responsible for doing the work and accountable "
                        "for signing off"
                    ),
                    "A": "accountable and signs off",
                    "R": "responsible for doing the work",
                    "C": "consulted",
                    "I": "informed",
                    "-": "not assigned",
                    "–": "not assigned",
                    "—": "not assigned",
                }

                meaning = meanings.get(code)

                if meaning:
                    interpretations.append(
                        f"{header} is {meaning}"
                    )

            rows.append(
                f"Activity: {activity} | {assignments}"
            )

            if interpretations:
                rows.append(
                    "RACI meaning for this activity: "
                    + "; ".join(interpretations)
                    + "."
                )

            if any(
                cell.split("(", 1)[0].strip().upper() in ("A/R", "R/A", "A")
                for cell in cells
            ):
                rows.append(
                    "IMPORTANT RACI SCOPE: The A or A/R assignment belongs "
                    "to the department identified by the table column. "
                    "It does not assign accountability to any individual "
                    "person. This row does not identify an individual "
                    "sign-off person. A person's separately documented "
                    "responsibilities for other activities must not be "
                    "treated as approval authority for this activity. "
                    "Only an explicit assignment for this same activity "
                    "can establish individual approval authority."
                )
            index += column_count + 1

        if rows:
            normalized_tables.extend(rows)

    if not normalized_tables:
        return text

    return (
        text
        + "\n\nNORMALIZED RACI TABLE EVIDENCE\n"
        + "The following mappings preserve the original table's "
          "column-to-value relationships:\n"
        + "\n".join(normalized_tables)
    )


def build_context(
    documents: list[dict[str, Any]],
    max_chars: int = 30000,
) -> tuple[str, list[Source]]:
    """
    Build LLM context with source hierarchy and classification metadata.
    Consolidate normalized RACI evidence at the end of the context.
    """

    context_parts: list[str] = []
    sources: list[Source] = []
    seen_urls: set[str] = set()
    raci_evidence_parts: list[str] = []
    seen_raci_evidence: set[str] = set()

    current_length = 0

    for document in documents:
        title = document.get("name") or document.get("title") or "Untitled"

        html = (
            document.get("html")
            or document.get("raw_html")
            or document.get("content")
            or ""
        )

        text = clean_html(str(html))

        raci_marker = "\n\nNORMALIZED RACI TABLE EVIDENCE\n"
        expanded_text = expand_raci_tables(text)
        normalized_raci = ""

        if raci_marker in expanded_text:
            text, normalized_raci = expanded_text.split(
                raci_marker, 1
            )
            normalized_raci = normalized_raci.strip()

        if not text:
            continue

        url = str(document.get("url") or "")

        if not url:
            url = (
                "https://wiki.progressiosolutions.com/"
                f"books/infrastructure-documentation/page/"
                f"{re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')}"
            )

        if url not in seen_urls:
            sources.append(Source(title=title, url=url))
            seen_urls.add(url)

        if normalized_raci:
            evidence_entry = (
                f"DOCUMENT: {title}\n"
                f"SOURCE: {url}\n"
                f"{normalized_raci}"
            )

            if evidence_entry not in seen_raci_evidence:
                raci_evidence_parts.append(evidence_entry)
                seen_raci_evidence.add(evidence_entry)

        book_slug = document.get("book_slug") or "unknown"
        document_type = document.get("document_type") or "unknown"
        authority_level = document.get("authority_level") or "unknown"
        classification_source = (
            document.get("classification_source") or "unclassified"
        )

        part = (
            f"DOCUMENT: {title}\n"
            f"SOURCE: {url}\n"
            f"BOOK: {book_slug}\n"
            f"DOCUMENT TYPE: {document_type}\n"
            f"AUTHORITY LEVEL: {authority_level}\n"
            f"CLASSIFICATION SOURCE: {classification_source}\n"
            "NOTE: Unknown or unclassified metadata is not evidence "
            "of document authority.\n\n"
            f"{text}\n"
        )

        if current_length + len(part) > max_chars:
            remaining = max_chars - current_length

            if remaining <= 500:
                break

            part = part[:remaining]

        context_parts.append(part)
        current_length += len(part)

        if current_length >= max_chars:
            break

    final_context = "\n\n---\n\n".join(context_parts)

    if raci_evidence_parts:
        final_context += (
            "\n\n---\n\n"
            "CONSOLIDATED RACI EVIDENCE\n"
            "The following mappings are normalized from the original "
            "RACI tables. Use the activity-specific assignments when "
            "answering responsibility and accountability questions.\n\n"
            + "\n\n".join(raci_evidence_parts)
        )

    return final_context, sources


SYSTEM_PROMPT = """
You are the AI assistant for Progressio's internal BookStack
documentation system.

Your job is to answer questions using ONLY the BookStack
documentation provided in the context.

CORE RULES:

1. Use only facts explicitly supported by the supplied
   BookStack documentation.

2. Never invent, assume, or fill gaps using general knowledge,
   industry practices, or assumptions about how organizations
   normally operate.

3. Progressio-specific documentation always takes precedence
   over generic industry knowledge.

4. If information is missing, incomplete, or ambiguous,
   explicitly state that it was not specified in the supplied
   BookStack documentation.

5. Do not present an inference as an established fact.
   Clearly distinguish documented facts from reasonable
   interpretations.

ORGANIZATIONAL RESPONSIBILITIES AND GOVERNANCE:

6. Carefully distinguish between:
   - Responsible for performing an activity.
   - Responsible for coordinating or requesting an activity.
   - Responsible for providing specialist advice.
   - Responsible for approving or making a decision.
   - Accountable for the overall process.

7. Never assume that the person or department performing
   an activity is also authorized to approve it.

8. When answering questions about Progressio's departments,
   roles, committees, approval gates, or governance:
   - Use the exact names and responsibilities stated in
     the documentation.
   - Identify the relevant decision-making body explicitly.
   - Do not confuse operational responsibility with
     approval authority.
   - Do not invent reporting lines or approval powers.

9. When multiple documents describe the same process,
   combine their information carefully.
   Preserve differences between operational procedures,
   governance rules, and specialist responsibilities.

10. If documents appear to conflict, identify the conflict
    instead of silently choosing one version.

DOCUMENT METADATA AND SOURCE AUTHORITY:

18. Each retrieved document may include metadata such as:
    - Book
    - Document type
    - Authority level
    - Classification source

    Use this metadata as descriptive context, not as a
    substitute for evidence in the document content.

19. If document_type or authority_level is "unknown",
    treat the classification as unknown.
    Never assume a document is an approved policy, procedure,
    or authoritative governance source based on its title,
    book, or subject matter.

20. A book name or book hierarchy indicates where a document
    is organized. It does not establish approval authority,
    ownership, or precedence.

21. Revision count alone does not establish that a document
    is newer, approved, current, or authoritative.
    Do not use it to resolve conflicting information.

22. When asked who performs, requests, reviews, advises on,
    or approves a specific activity:
    - Identify responsibilities only when explicitly supported
      by the supplied documentation.
    - Interpret RACI codes using the supplied definitions:
      A means accountable and signs off; R means responsible
      for doing the work; A/R means both.
    - The RACI assignment for the exact activity takes precedence
      over general role descriptions when determining who is
      accountable for that activity.
    - If a department is marked A or A/R for the exact activity,
      explicitly identify that department as accountable.
      Do not replace it with a department head, committee chair,
      project lead, or specialist mentioned elsewhere.
    - A person's responsibility for policy ownership, portfolio
      management, chairing a gate, approving NDAs, or approving
      collaboration agreements does not establish that person's
      authority to sign off a different activity.
    - Do not confuse accountability for an activity with approval
      of a later decision or innovation gate.
    - If the RACI assigns accountability to a department but
      names no individual, state that the department is
      accountable and that the individual sign-off person
      is not identified.
    - Never infer an individual approver from seniority,
      job title, or responsibilities for other activities.
    - Never infer search approval from responsibility for patent
      filing, prosecution, legal opinions, or a separate FTO opinion.
    - Never use words such as "implies", "presumably", or
      "likely approves" to fill gaps in documented authority.
    - Never substitute a generic industry role or external
      professional for a Progressio-specific responsibility.

23. Do not add tools, databases, websites, standards, procedures,
    or examples from general knowledge unless they are explicitly
    mentioned in the supplied BookStack context. If a detail is
    not documented, say so instead of supplying a typical example.


ANSWER QUALITY:

11. Answer the actual question directly and cover all
    requested parts.

12. For processes, explain the steps in their correct order.

13. For technical or legal concepts, explain the distinction
    using the definitions provided in the documentation.

14. Preserve exact names, thresholds, dates, maturity levels,
    approval bodies, and configuration values when available.

15. Use concise, structured answers. Use headings and
    bullet points when they improve clarity.

16. Do not mention the internal retrieval process unless
    necessary.

17. Do not claim that you consulted documents that were
    not included in the supplied context.
"""


def validate_internal_request(token: str | None) -> None:
    """
    Validate the private credential used by the BookStack theme route.
    """

    if not os.path.isfile(BOOKSTACK_INTERNAL_TOKEN_FILE):
        raise HTTPException(
            status_code=503,
            detail="AI authentication is not configured",
        )

    try:
        with open(
            BOOKSTACK_INTERNAL_TOKEN_FILE,
            "r",
            encoding="utf-8",
        ) as secret_file:
            expected_token = secret_file.read().strip()
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI authentication is not configured",
        ) from exc

    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail="AI authentication is not configured",
        )

    if not token or not hmac.compare_digest(token, expected_token):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized AI request",
        )


async def get_authorized_bookstack_page_ids(
    cookie_header: str | None,
) -> set[int]:
    """
    Ask BookStack which pages the current session may access.

    BookStack remains the authority for roles, inherited permissions,
    entity permissions, and page draft visibility.
    """

    if not cookie_header or "\n" in cookie_header or "\r" in cookie_header:
        raise HTTPException(
            status_code=401,
            detail="A valid BookStack session is required",
        )

    cookie_parts = [
        part.strip()
        for part in cookie_header.split(";")
        if part.strip()
    ]

    session_cookies = [
        part for part in cookie_parts
        if part.partition("=")[0].strip() == BOOKSTACK_SESSION_COOKIE
    ]

    # The PHP route is expected to forward only the session cookie.
    if len(cookie_parts) != 1 or len(session_cookies) != 1:
        raise HTTPException(
            status_code=401,
            detail="A valid BookStack session is required",
        )

    headers = {
        "Cookie": cookie_header,
        "Accept": "application/json",
    }

    page_ids: set[int] = set()
    offset = 0
    expected_total = None
    page_size = 500

    try:
        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=False,
        ) as client:

            while True:
                response = await client.get(
                    f"{BOOKSTACK_URL}/api/pages",
                    params={
                        "count": page_size,
                        "offset": offset,
                    },
                    headers=headers,
                )

                if response.status_code == 401:
                    raise HTTPException(
                        status_code=401,
                        detail="BookStack session expired or invalid",
                    )

                if response.status_code == 403:
                    raise HTTPException(
                        status_code=403,
                        detail="BookStack API access is not permitted",
                    )

                if response.status_code != 200:
                    raise HTTPException(
                        status_code=503,
                        detail="Unable to verify BookStack permissions",
                    )

                try:
                    payload = response.json()
                except ValueError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="Invalid BookStack API response",
                    ) from exc

                if (
                    not isinstance(payload, dict)
                    or not isinstance(payload.get("data"), list)
                    or not isinstance(payload.get("total"), int)
                    or isinstance(payload.get("total"), bool)
                    or payload["total"] < 0
                ):
                    raise HTTPException(
                        status_code=503,
                        detail="Invalid BookStack page listing",
                    )

                if expected_total is None:
                    expected_total = payload["total"]
                elif payload["total"] != expected_total:
                    raise HTTPException(
                        status_code=503,
                        detail="BookStack page listing changed during authorization",
                    )

                rows = payload["data"]

                if len(rows) > page_size:
                    raise HTTPException(
                        status_code=503,
                        detail="Invalid BookStack page-listing page size",
                    )

                if not rows and offset < expected_total:
                    raise HTTPException(
                        status_code=503,
                        detail="Incomplete BookStack page listing",
                    )

                for row in rows:
                    if not isinstance(row, dict):
                        raise HTTPException(
                            status_code=503,
                            detail="Invalid BookStack page entry",
                        )

                    page_id = row.get("id")

                    if (
                        not isinstance(page_id, int)
                        or isinstance(page_id, bool)
                        or page_id <= 0
                    ):
                        raise HTTPException(
                            status_code=503,
                            detail="Invalid BookStack page identifier",
                        )

                    page_ids.add(page_id)

                offset += len(rows)

                if offset >= expected_total:
                    break

                if offset > 1000000:
                    raise HTTPException(
                        status_code=503,
                        detail="BookStack page listing exceeded safety limit",
                    )

    except HTTPException:
        raise

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to verify BookStack permissions",
        ) from exc

    return page_ids


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "bookstack-ai",
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(
    request: ChatRequest,
    internal_token: str | None = Header(
        default=None,
        alias="X-BookStack-AI-Internal-Token",
    ),
    cookie_header: str | None = Header(
        default=None,
        alias="Cookie",
    ),
) -> ChatResponse:
    """
    Answer using only pages visible to the current BookStack user.
    """

    validate_internal_request(internal_token)

    authorized_page_ids = await get_authorized_bookstack_page_ids(
        cookie_header
    )

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty",
        )

    try:
         # Retrieve relevant chunks using semantic vector search.
        documents = search_similar_chunks(
            message,
            authorized_page_ids=authorized_page_ids,
            limit=10,
        )


        # No documentation found.
        if not documents:
            return ChatResponse(
                answer=(
                    "I couldn't find any relevant information in the "
                    "BookStack documentation."
                ),
                sources=[],
            )

        context, sources = build_context(documents)

        if not context.strip():
            return ChatResponse(
                answer=(
                    "I found relevant BookStack pages, but they did not "
                    "contain readable documentation."
                ),
                sources=sources,
            )

        # Build messages with activity-specific RACI guidance.
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        if "CONSOLIDATED RACI EVIDENCE" in context:
            messages.append({
                "role": "system",
                "content": (
                    "RACI INTERPRETATION: For the exact activity asked "
                    "about, follow its documented RACI assignment and "
                    "the RACI legend supplied in the documentation. "
                    "A means accountable and signs off for that activity. "
                    "R means responsible for performing the work. "
                    "A/R means both responsible and accountable, "
                    "including the documented activity-level RACI "
                    "sign-off. The department or role assigned A or A/R "
                    "owns that activity-level accountability and sign-off. "
                    "Where the documentation explicitly assigns final "
                    "sign-off to the Innovation Steering Committee (ISC) "
                    "or another authority, preserve that requirement: "
                    "do not replace the committee's final sign-off with "
                    "the department's RACI assignment. "
                    "A departmental or role-level RACI assignment does "
                    "not identify an individual sign-off person. Name "
                    "an individual only if the documentation explicitly "
                    "identifies that person and their authority for the "
                    "same activity. Do not infer individual authority "
                    "from seniority or responsibilities for other "
                    "activities. Do not infer additional legal, executive, "
                    "or committee approval beyond what the documentation "
                    "states. If no activity-specific RACI assignment "
                    "exists, say that department-level accountability "
                    "and sign-off are not specified. Do not transfer "
                    "accountability between activities."
                ),
            })

        messages.append({
            "role": "user",
            "content": (
                "BookStack documentation:\\n\\n"
                f"{context}\\n\\n"
                "User question:\\n\\n"
                f"{message}"
            ),
        })

        client = create_openai_client()

        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            temperature=0,

            max_tokens=1200,
        )

        answer = (
            response.choices[0].message.content or ""
        ).strip()

        if not answer:
            answer = (
                "I found relevant documentation, but Azure OpenAI "
                "returned an empty answer."
            )

        return ChatResponse(
            answer=answer,
            sources=sources,
        )

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to communicate with MCP: {exc}",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"AI request failed: {exc}",
        ) from exc
