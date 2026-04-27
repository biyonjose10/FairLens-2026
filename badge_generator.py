import re
from datetime import datetime


def generate_certified_badge(fairness_score: int, domain: str, sensitive_col: str) -> bytes:
    short_domain = re.split(r'[/&]', domain)[0].strip()
    if len(short_domain) > 12:
        short_domain = short_domain[:11] + "..."
    date_str = datetime.now().strftime("%Y-%m-%d")

    svg = f"""<svg width="420" height="210" viewBox="0 0 420 210" xmlns="http://www.w3.org/2000/svg">
  <rect width="420" height="210" rx="16" ry="16" fill="#f0fdf4"/>
  <rect width="420" height="64" rx="16" ry="16" fill="#15803d"/>
  <rect y="48" width="420" height="16" fill="#15803d"/>
  <rect width="420" height="210" rx="16" ry="16" fill="none" stroke="#86efac" stroke-width="2"/>
  <circle cx="65" cy="64" r="30" fill="white"/>
  <circle cx="65" cy="64" r="27" fill="none" stroke="#15803d" stroke-width="2.5"/>
  <path d="M53 64 L61 73 L78 54" fill="none" stroke="#15803d" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="258" y="30" font-size="16" font-weight="bold" text-anchor="middle" fill="white" font-family="Helvetica, Arial, sans-serif">FairLens</text>
  <text x="258" y="51" font-size="9" text-anchor="middle" letter-spacing="2" fill="#bbf7d0" font-family="Helvetica, Arial, sans-serif">AI BIAS AUDIT PLATFORM</text>
  <text x="258" y="96" font-size="21" font-weight="bold" text-anchor="middle" letter-spacing="1" fill="#15803d" font-family="Helvetica, Arial, sans-serif">CERTIFIED FAIR</text>
  <line x1="115" y1="109" x2="408" y2="109" stroke="#86efac" stroke-width="1.5"/>
  <text x="200" y="155" font-size="50" font-weight="bold" text-anchor="middle" fill="#15803d" font-family="Helvetica, Arial, sans-serif">{fairness_score}</text>
  <text x="200" y="173" font-size="10" text-anchor="middle" fill="#9ca3af" font-family="Helvetica, Arial, sans-serif">out of 100  Fairness Score</text>
  <line x1="282" y1="117" x2="282" y2="180" stroke="#d1fae5" stroke-width="1.5"/>
  <text x="347" y="138" font-size="9" text-anchor="middle" letter-spacing="1" fill="#9ca3af" font-family="Helvetica, Arial, sans-serif">DOMAIN</text>
  <text x="347" y="157" font-size="14" font-weight="bold" text-anchor="middle" fill="#374151" font-family="Helvetica, Arial, sans-serif">{short_domain}</text>
  <text x="347" y="175" font-size="9" text-anchor="middle" fill="#9ca3af" font-family="Helvetica, Arial, sans-serif">{date_str}</text>
  <rect y="193" width="420" height="17" rx="4" ry="4" fill="#dcfce7"/>
  <text x="210" y="205" font-size="8" text-anchor="middle" fill="#6b7280" font-family="Helvetica, Arial, sans-serif">Powered by scikit-learn + Gemini AI  Google Solution Challenge 2026</text>
</svg>"""
    return svg.encode("utf-8")
