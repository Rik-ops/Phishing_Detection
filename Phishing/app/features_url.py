# app/features_url.py
import re
import numpy as np
from urllib.parse import urlparse

FEATURE_COLUMNS = [
    'having_IPhaving_IP_Address', 'URLURL_Length', 'Shortining_Service',
    'having_At_Symbol', 'double_slash_redirecting', 'Prefix_Suffix',
    'having_Sub_Domain', 'SSLfinal_State', 'Domain_registeration_length',
    'Favicon', 'port', 'HTTPS_token', 'Request_URL', 'URL_of_Anchor',
    'Links_in_tags', 'SFH', 'Submitting_to_email', 'Abnormal_URL',
    'Redirect', 'on_mouseover', 'RightClick', 'popUpWidnow', 'Iframe',
    'age_of_domain', 'DNSRecord', 'web_traffic', 'Page_Rank',
    'Google_Index', 'Links_pointing_to_page', 'Statistical_report'
]

def extract_url_features(url: str):
    features = {}

    # 1. Having IP address
    features['having_IPhaving_IP_Address'] = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', url) else -1

    # 2. URL Length
    features['URLURL_Length'] = 1 if len(url) < 54 else (0 if len(url) <= 75 else -1)

    # 3. Shortening Service
    features['Shortining_Service'] = -1 if re.search(r'bit\.ly|tinyurl|goo\.gl|t\.co', url) else 1

    # 4. @ Symbol
    features['having_At_Symbol'] = -1 if '@' in url else 1

    # 5. Double Slash Redirecting
    features['double_slash_redirecting'] = -1 if url.count('//') > 1 else 1

    # 6. Prefix-Suffix in Domain
    features['Prefix_Suffix'] = -1 if '-' in urlparse(url).netloc else 1

    # 7. Subdomain
    features['having_Sub_Domain'] = -1 if urlparse(url).netloc.count('.') > 2 else 1

    # SSL final state (very basic check)
    features['SSLfinal_State'] = 1 if url.startswith('https') else -1

    # Fill other features with neutral defaults
    for col in FEATURE_COLUMNS:
        if col not in features:
            features[col] = 0

    return np.array([features[col] for col in FEATURE_COLUMNS]).reshape(1, -1)
