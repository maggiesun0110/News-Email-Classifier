import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from gmail_client import fetch_email, get_gmail_service


def preview(service, model, limit, threshold, processed_ids=None):
    processed_ids = set() if processed_ids is None else processed_ids
    emails = []
    page_token = None
    while len(emails) < limit:
        print(f"Requesting inbox messages ({len(emails)}/{limit})...", flush=True)
        response = service.users().messages().list(
            userId="me", labelIds=["INBOX"],
            maxResults=100, pageToken=page_token
        ).execute()
        for message in response.get("messages", []):
            if message["id"] in processed_ids:
                continue
            print(f"Reading email {len(emails) + 1}/{limit}...", flush=True)
            emails.append(fetch_email(service, message["id"]))
            if len(emails) >= limit:
                break
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    if not emails:
        return pd.DataFrame()
    results = pd.DataFrame(emails)
    features = results[["sender", "subject", "snippet"]].fillna("")
    positive_index = list(model.classes_).index(1)
    results["probability_1"] = model.predict_proba(features)[:, positive_index]
    results["suggestion"] = results["probability_1"].ge(threshold).map(
        {True: "FILTER", False: "KEEP"}
    )
    return results


def apply_review_label(service, results, archive=False):
    flagged_ids = results.loc[results["suggestion"] == "FILTER", "message_id"].drop_duplicates().tolist()
    if not flagged_ids:
        print("No messages flagged; no labels changed.")
        return 0
    labels = service.users().labels().list(userId="me").execute().get("labels", [])
    label_id = next((label["id"] for label in labels if label["name"] == "AI/Review"), None)
    if label_id is None:
        label_id = service.users().labels().create(
            userId="me",
            body={"name": "AI/Review", "labelListVisibility": "labelShow", "messageListVisibility": "show"}
        ).execute()["id"]
    applied = 0
    for message_id in flagged_ids:
        body = {"addLabelIds": [label_id]}
        if archive:
            body["removeLabelIds"] = ["INBOX"]
        service.users().messages().modify(
            userId="me", id=message_id, body=body
        ).execute()
        applied += 1
        action = "Archived under AI/Review" if archive else "Applied AI/Review"
        print(f"{action}: {applied}/{len(flagged_ids)}", flush=True)
    return applied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--apply-label", action="store_true", help="Apply AI/Review to predicted positives; keep messages in the inbox")
    parser.add_argument("--archive", action="store_true", help="Archive predicted positives under AI/Review")
    parser.add_argument("--new-only", action="store_true", help="Skip message IDs already processed by archive mode")
    parser.add_argument("--non-interactive", action="store_true", help="Fail if browser authorization is required")
    args = parser.parse_args()
    if args.limit < 1 or not 0 < args.threshold < 1:
        parser.error("Use a positive limit and a threshold between 0 and 1")
    project_dir = Path(__file__).resolve().parent
    model_path = project_dir / "artifacts" / "news_classifier.joblib"
    if not model_path.exists():
        parser.error("Train the classifier first to create artifacts/news_classifier.joblib")
    state_path = project_dir / "artifacts" / "processed_messages.json"
    processed_ids = set()
    if args.new_only and state_path.exists():
        saved_ids = json.loads(state_path.read_text())
        if not isinstance(saved_ids, list) or not all(isinstance(mid, str) for mid in saved_ids):
            raise ValueError("Invalid processed-message state")
        processed_ids = set(saved_ids)
    print(datetime.now(timezone.utc).isoformat(), flush=True)
    print("Loading classifier...", flush=True)
    model = joblib.load(model_path)
    print("Connecting to Gmail...", flush=True)
    service = get_gmail_service(modify=args.apply_label or args.archive, allow_interactive=not args.non_interactive)
    results = preview(service, model, args.limit, args.threshold, processed_ids)
    if results.empty:
        print("No unprocessed inbox messages found." if args.new_only else "No inbox messages found.")
        return
    print(results[["suggestion", "probability_1", "sender", "subject"]].to_string(index=False))
    output_path = project_dir / "artifacts" / "inbox_preview.csv"
    results.to_csv(output_path, index=False)
    print("Saved preview:", output_path)
    if args.apply_label or args.archive:
        applied = apply_review_label(service, results, archive=args.archive)
        print(f"Finished: {applied} messages {'archived under' if args.archive else 'labeled'} AI/Review.")
    if args.archive:
        if state_path.exists():
            processed_ids.update(json.loads(state_path.read_text()))
        processed_ids.update(results["message_id"])
        temporary_path = state_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(sorted(processed_ids)))
        temporary_path.replace(state_path)
        audit_path = project_dir / "artifacts" / "archive_history.csv"
        results["processed_at"] = datetime.now(timezone.utc).isoformat()
        results.to_csv(audit_path, mode="a", header=not audit_path.exists(), index=False)


if __name__ == "__main__":
    main()
