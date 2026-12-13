"""Run once on your own computer to mint YOUTUBE_REFRESH_TOKEN.

    pip install google-auth-oauthlib
    python get_refresh_token.py client_secret.json
"""
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.force-ssl"]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python get_refresh_token.py client_secret.json")
    flow = InstalledAppFlow.from_client_secrets_file(sys.argv[1], SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    print("\nYOUTUBE_CLIENT_ID     =", creds.client_id)
    print("YOUTUBE_CLIENT_SECRET =", creds.client_secret)
    print("YOUTUBE_REFRESH_TOKEN =", creds.refresh_token)
    print("\nStore these as GitHub repository secrets. Never commit them.")
