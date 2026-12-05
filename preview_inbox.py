import argparse
from pathlib import Path

import joblib
import pandas as pd

from gmail_client import fetch_email, get_gmail_service


def preview(service, model, limit, threshold):
    emails = []
    page_token = None
    while len(emails) < limit:
        response = service.users().messages().list(
            userId="me", labelIds=["INBOX"],
            maxResults=min(100, limit - len(emails)), pageToken=page_token
        ).execute()
        for message in response.get("messages", []):
            emails.append(fetch_email(service, message["id"]))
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.limit < 1 or not 0 < args.threshold < 1:
        parser.error("Use a positive limit and a threshold between 0 and 1")
    project_dir = Path(__file__).resolve().parent
    model_path = project_dir / "artifacts" / "news_classifier.joblib"
    if not model_path.exists():
        parser.error("Train the classifier first to create artifacts/news_classifier.joblib")
    model = joblib.load(model_path)
    results = preview(get_gmail_service(), model, args.limit, args.threshold)
    if results.empty:
        print("No inbox messages found.")
        return
    print(results[["suggestion", "probability_1", "sender", "subject"]].to_string(index=False))
    output_path = project_dir / "artifacts" / "inbox_preview.csv"
    results.to_csv(output_path, index=False)
    print("Saved preview:", output_path)


if __name__ == "__main__":
    main()
