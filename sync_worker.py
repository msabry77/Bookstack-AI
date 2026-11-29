import asyncio
import logging
import os
import signal
from datetime import datetime, timezone

from app import index_bookstack_pages


logging.basicConfig(
    level=os.getenv("SYNC_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger("bookstack-ai-sync")


def get_sync_interval() -> int:
    """Read and validate the interval between completed sync runs."""

    try:
        interval = int(os.getenv("SYNC_INTERVAL_SECONDS", "600"))
    except ValueError as exc:
        raise RuntimeError(
            "SYNC_INTERVAL_SECONDS must be an integer"
        ) from exc

    if interval < 60:
        raise RuntimeError(
            "SYNC_INTERVAL_SECONDS must be at least 60 seconds"
        )

    return interval


async def run_worker() -> None:
    interval = get_sync_interval()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            logger.warning(
                "Signal handlers are unavailable for %s",
                sig.name,
            )

    logger.info(
        "BookStack AI synchronization worker started. "
        "Interval: %s seconds.",
        interval,
    )

    while not stop_event.is_set():
        started_at = datetime.now(timezone.utc)

        logger.info(
            "Starting synchronization at %s",
            started_at.isoformat(),
        )

        try:
            stats = await index_bookstack_pages()

            logger.info(
                "Synchronization result: status=%s, "
                "discovered=%s, indexed=%s, unchanged=%s, "
                "metadata_updated=%s, skipped=%s, failed=%s, "
                "deactivated=%s",
                stats.get("status"),
                stats.get("total"),
                stats.get("indexed"),
                stats.get("unchanged"),
                stats.get("metadata_updated"),
                stats.get("skipped"),
                stats.get("failed"),
                stats.get("deactivated"),
            )

        except Exception:
            logger.exception("Unexpected synchronization worker error")

        if stop_event.is_set():
            break

        logger.info(
            "Next synchronization in %s seconds.",
            interval,
        )

        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval,
            )
        except asyncio.TimeoutError:
            pass

    logger.info("BookStack AI synchronization worker stopped.")


if __name__ == "__main__":
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        logger.info("Worker interrupted.")
