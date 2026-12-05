#installed app flow does the signing in and granting local app permission
#build creates client object to call Gmail
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from pathlib import Path
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
import httplib2
import google_auth_httplib2

def get_gmail_service(modify=False, allow_interactive=True):
    project_dir = Path(__file__).resolve().parent
    creds = None

    #the what access do you want screen
    SCOPES = ["https://www.googleapis.com/auth/gmail.modify" if modify else "https://www.googleapis.com/auth/gmail.readonly"]
    token_path = project_dir / ("token_modify.json" if modify else "token.json")

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path))
        if not creds.has_scopes(SCOPES):
            creds = None

    #refresh or auth if needed
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            print("Refreshing Gmail authorization...", flush=True)
            try:
                creds.refresh(Request())
            except RefreshError:
                creds = None
        if not creds or not creds.valid:
            if not allow_interactive:
                raise RuntimeError("Gmail authorization expired. Run preview_inbox.py --limit 1 --apply-label interactively to sign in again.")
            print("Opening browser for Gmail authorization...", flush=True)
            flow = InstalledAppFlow.from_client_secrets_file(str(project_dir / "credentials.json"), SCOPES)
            creds = flow.run_local_server(port=0, timeout_seconds=120)

        #save newly auth or refresehed
        with open(token_path, "w") as token_file:
            token_file.write(creds.to_json())

    http = google_auth_httplib2.AuthorizedHttp(creds, http=httplib2.Http(timeout=30))
    service = build("gmail", "v1", http=http, cache_discovery=False)
    return service

def fetch_email(service, message_id):

    email_data = service.users().messages().get(
        userId="me",
        id=message_id,
        format="metadata",
        metadataHeaders=["From", "Subject"]
    ).execute()

    headers = email_data.get("payload", {}).get("headers", [])

    sender = ""
    subject = ""

    for header in headers:
        if header["name"].lower() == "from":
            sender = header["value"]
        elif header["name"].lower() == "subject":
            subject = header["value"]

    snippet = email_data.get("snippet", "")

    email = {
        "message_id": message_id,
        "thread_id": email_data["threadId"],
        "sender": sender,
        "subject": subject,
        "snippet": snippet
    }

    return email

if __name__ == "__main__":
    service = get_gmail_service()

    #me is the account i authorized
    #labelIds limits search to inbox messages
    #maxresults requests at most one
    #.execute sends req
    response = service.users().messages().list(
        userId="me",
        labelIds=["INBOX"],
        maxResults=1
    ).execute()

    messages = response.get("messages", [])

    if messages:
        message_id = messages[0]["id"]
        email = fetch_email(service, message_id)
        print(email)



