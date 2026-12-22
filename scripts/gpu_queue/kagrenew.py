# Kaggle's tool renews its access token 30 minutes too late; renew when under 40 minutes are left
from datetime import datetime, timedelta, timezone
from kagglesdk.kaggle_client import KaggleClient
from kagglesdk.kaggle_creds import KaggleCredentials
with KaggleClient() as c:
    k = KaggleCredentials.load(client=c)
    if k and k._access_token_expiration < datetime.now(timezone.utc) + timedelta(minutes=40): k.refresh_access_token(); print("renewed")
