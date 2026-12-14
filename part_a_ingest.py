import os
import json
import time
from pathlib import Path

import requests
# MockTicketAPI is defined in cell Jkz2WcCwvT6c and is already in the global namespace


def fetch_all(api, per_page=50, sleep=time.sleep):
    """
    Fetch all tickets from the API.

    Returns:
        rows: list of all fetched ticket records
        stats: dictionary containing ingestion statistics
    """

    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    rows = []

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False
    }

    page = 1

    while True:
        failures = 0

        while True:
            try:
                stats["api_calls"] += 1

                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

                status = response.status_code

                # Authentication or bad request errors
                if status in (400, 401):
                    raise RuntimeError(
                        f"API request failed with status code {status}"
                    )

                # Rate limit handling
                if status == 429:
                    stats["rate_limited_429"] += 1
                    failures += 1

                    if failures >= 5:
                        raise RuntimeError(
                            f"Maximum retries reached on page {page}"
                        )

                    retry_after = response.headers.get("Retry-After")

                    if retry_after is not None:
                        wait_seconds = float(retry_after)
                    else:
                        wait_seconds = 2 ** (failures - 1)

                    sleep(wait_seconds)
                    stats["simulated_wait_seconds"] += wait_seconds

                    continue

                # Other unsuccessful responses
                if not response.ok:
                    raise RuntimeError(
                        f"Unexpected API status code {status}"
                    )

                data = response.json()

                # Stop when an empty page is received
                if not data:
                    break

                rows.extend(data)
                stats["pages_with_data"] += 1

                # Successfully fetched this page
                break

            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Maximum retries reached on page {page}"
                    )

                wait_seconds = 2 ** (failures - 1)

                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds

                # Retry the same page
                continue

        # Empty page means all records have been fetched
        if not data:
            break

        page += 1

    # Count records before removing duplicates
    stats["raw_rows_fetched"] = len(rows)

    # Remove duplicate ticket IDs, keeping the first occurrence
    unique_rows = []
    seen_ticket_ids = set()

    for ticket in rows:
        ticket_id = ticket.get("ticket_id")

        if ticket_id not in seen_ticket_ids:
            seen_ticket_ids.add(ticket_id)
            unique_rows.append(ticket)

    stats["unique_tickets"] = len(unique_rows)

    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )

    return unique_rows, stats


def check_authentication_failure():
    """
    Test a fresh API without an Authorization header.
    The API should return 401 without retrying.
    """

    api = MockTicketAPI()

    try:
        response = api.get(
            page=1,
            per_page=50,
            headers={}
        )

        if response.status_code in (400, 401):
            raise RuntimeError(
                f"API request failed with status code {response.status_code}"
            )

    except RuntimeError as error:
        message = str(error)

        if "401" in message:
            return 401, False

        raise

    return None, False


def main():
    # Create output folder if it does not exist
    Path("outputs").mkdir(parents=True, exist_ok=True)

    # Create API instance
    api = MockTicketAPI()

    # Fetch all tickets without actually waiting
    tickets, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    # Check authentication failure separately
    auth_status, auth_retried = check_authentication_failure()

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    # Save the ingestion report
    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stats, file, indent=4)

    print("Ticket ingestion completed successfully.")
    print("Unique tickets:", len(tickets))
    print("Report saved to outputs/ingest_report.json")


if __name__ == "__main__":
    main()
