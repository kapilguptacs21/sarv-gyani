"""Sarv Gyani: multilingual financial decision assistant.

The HTTP layer intentionally uses only the Python standard library. Sarvam AI
is called on the server, and all numeric financial metrics are calculated here
before the model is asked to explain the result.
"""

from __future__ import annotations

import json
import io
import os
import re
import ssl
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import certifi
from pydantic import BaseModel, Field, ValidationError


ROOT = Path(__file__).parent
PORT = int(os.getenv("PORT", "8000"))


def load_local_env() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


LANGUAGES = {
    "English": {
        "native": "English",
        "mentor": "Aarav",
        "greeting": "Let’s make your next money decision with clarity.",
    },
    "Hindi": {
        "native": "हिन्दी",
        "mentor": "Meera",
        "greeting": "चलिए, आपके अगले वित्तीय फैसले को समझदारी से देखते हैं।",
    },
    "Bengali": {
        "native": "বাংলা",
        "mentor": "Ananya",
        "greeting": "চলুন, আপনার পরের আর্থিক সিদ্ধান্তটি পরিষ্কারভাবে বুঝে নিই।",
    },
    "Tamil": {
        "native": "தமிழ்",
        "mentor": "Kavin",
        "greeting": "உங்கள் அடுத்த நிதி முடிவை தெளிவாகப் புரிந்துகொள்வோம்.",
    },
    "Telugu": {
        "native": "తెలుగు",
        "mentor": "Vihan",
        "greeting": "మీ తదుపరి ఆర్థిక నిర్ణయాన్ని స్పష్టంగా పరిశీలిద్దాం.",
    },
    "Kannada": {
        "native": "ಕನ್ನಡ",
        "mentor": "Nayana",
        "greeting": "ನಿಮ್ಮ ಮುಂದಿನ ಹಣಕಾಸಿನ ನಿರ್ಧಾರವನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ನೋಡೋಣ.",
    },
    "Malayalam": {
        "native": "മലയാളം",
        "mentor": "Ishan",
        "greeting": "നിങ്ങളുടെ അടുത്ത സാമ്പത്തിക തീരുമാനം വ്യക്തമായി മനസ്സിലാക്കാം.",
    },
}


QUESTION_COPY = {
    "English": [
        ("age", "Age and life stage", "Tell us about your age, family situation, and dependents."),
        ("income", "Monthly income", "What is your monthly take-home income and how stable is it?"),
        ("expenses", "Monthly expenses", "Estimate your regular household and lifestyle expenses."),
        ("assets", "Savings and assets", "List your savings and major assets. Use 0 when not applicable."),
        ("liabilities", "Existing liabilities", "Tell us about outstanding loans, cards, and EMI obligations."),
        ("emergency", "Emergency fund and protection", "How prepared are you for an unexpected financial shock?"),
        ("goals", "Financial goals", "What are your short-, medium-, and long-term goals?"),
        ("risk", "Experience and risk appetite", "Help us understand your investing experience and comfort with risk."),
        ("flexibility", "Flexibility and uncertainty", "What might change your financial position in the next 12–24 months?"),
        ("decision", "The decision on your mind", "What important financial decision are you currently trying to make?"),
    ],
    "Hindi": [
        ("age", "उम्र और जीवन-स्थिति", "अपनी उम्र, परिवार और आश्रितों के बारे में बताइए।"),
        ("income", "मासिक आय", "आपकी मासिक आय कितनी है और वह कितनी स्थिर है?"),
        ("expenses", "मासिक खर्च", "अपने नियमित घरेलू और जीवनशैली के खर्चों का अनुमान दें।"),
        ("assets", "बचत और संपत्ति", "अपनी बचत और प्रमुख संपत्तियां लिखें। लागू न हो तो 0 लिखें।"),
        ("liabilities", "मौजूदा देनदारियां", "लोन, क्रेडिट कार्ड और EMI के बारे में बताइए।"),
        ("emergency", "आपातकालीन निधि और सुरक्षा", "अचानक वित्तीय संकट के लिए आप कितने तैयार हैं?"),
        ("goals", "वित्तीय लक्ष्य", "अपने छोटे, मध्यम और लंबे समय के लक्ष्यों के बारे में बताइए।"),
        ("risk", "अनुभव और जोखिम", "निवेश के अनुभव और जोखिम लेने की सहजता के बारे में बताइए।"),
        ("flexibility", "लचीलापन और अनिश्चितता", "अगले 12–24 महीनों में आपकी वित्तीय स्थिति में क्या बदल सकता है?"),
        ("decision", "आपके मन का फैसला", "आप इस समय कौन सा महत्वपूर्ण वित्तीय निर्णय लेना चाहते हैं?"),
    ],
}


def question_copy(language: str) -> list[tuple[str, str, str]]:
    return QUESTION_COPY.get(language, QUESTION_COPY["English"])


def number(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
    try:
        return max(0.0, float(cleaned or 0))
    except ValueError:
        return 0.0


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    value = abs(round(value))
    s = str(value)
    if len(s) <= 3:
        return f"{sign}₹{s}"
    last = s[-3:]
    rest = s[:-3]
    groups: list[str] = []
    while rest:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    return f"{sign}₹{','.join(groups + [last])}"


def calculate_profile(answers: dict[str, Any]) -> dict[str, Any]:
    # The browser form intentionally submits a flat object so it can preserve
    # answers while moving one question at a time.
    income = number(answers.get("monthly_income"))
    additional = number(answers.get("additional_income"))
    expenses = sum(number(answers.get(key)) for key in (
        "household", "housing", "education", "lifestyle", "medical", "other"
    ))
    emis = sum(number(answers.get(key)) for key in (
        "home_emi", "car_emi", "personal_emi", "credit_card_emi", "other_emi"
    ))
    monthly_savings = income + additional - expenses - emis
    liquid_assets = sum(number(answers.get(key)) for key in (
        "savings", "fd", "mutual_funds", "stocks", "gold"
    ))
    total_assets = liquid_assets + number(answers.get("real_estate")) + number(answers.get("retirement"))
    total_debt = sum(number(answers.get(key)) for key in (
        "home_balance", "car_balance", "personal_balance", "credit_card_balance", "other_balance"
    ))
    emergency_fund = number(answers.get("emergency_savings"))
    emergency_months = emergency_fund / expenses if expenses else 0
    reaction = str(answers.get("loss_reaction", "")).lower()
    comfort = str(answers.get("market_comfort", "")).lower()
    if any(word in reaction + comfort for word in ("panic", "avoid", "low", "नहीं", "कम")):
        risk_tolerance = "Conservative"
    elif any(word in reaction + comfort for word in ("high", "comfortable", "aggressive", "उच्च")):
        risk_tolerance = "Aggressive"
    else:
        risk_tolerance = "Moderate"
    capacity = "Strong" if monthly_savings > 0 and emergency_months >= 6 and (income == 0 or emis / income < 0.35) else "Limited"
    risk_profile = risk_tolerance if capacity == "Strong" else ("Moderate" if risk_tolerance == "Aggressive" else risk_tolerance)
    return {
        "monthly_income": round(income + additional),
        "monthly_expenses": round(expenses),
        "monthly_emi": round(emis),
        "monthly_savings": round(monthly_savings),
        "savings_ratio": round((monthly_savings / (income + additional) * 100) if income + additional else 0, 1),
        "debt_to_income_ratio": round((emis / (income + additional) * 100) if income + additional else 0, 1),
        "emergency_fund": round(emergency_fund),
        "emergency_fund_months": round(emergency_months, 1),
        "liquid_assets": round(liquid_assets),
        "estimated_net_worth": round(total_assets - total_debt),
        "risk_tolerance": risk_tolerance,
        "risk_capacity": capacity,
        "risk_profile": risk_profile,
    }


class Scenario(BaseModel):
    type: Literal["BEST_CASE", "AVERAGE_CASE", "WORST_CASE"]
    description: str
    financial_impact: str
    monthly_cash_flow_impact: str
    assumptions: list[str] = Field(min_length=1)
    risks: list[str] = Field(min_length=1)


class Analysis(BaseModel):
    language: str
    personality: str
    financial_profile: dict[str, Any]
    decision: str
    scenarios: list[Scenario] = Field(min_length=3, max_length=3)
    final_insight: str


def parse_model_json(response: dict[str, Any]) -> dict[str, Any]:
    content = response["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(str(item) for item in content)
    text = str(content).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


def analyze_with_sarvam(language: str, answers: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets["SARVAM_API_KEY"]
        except Exception:
            api_key = None
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not configured")
    mentor = LANGUAGES[language]["mentor"]
    prompt = {
        "language": language,
        "personality": mentor,
        "financial_profile": profile,
        "answers": answers,
    }
    system = f"""You are {mentor}, an original fictional Indian financial mentor. Respond in {language}.
Analyze the user's SAME financial decision and return ONLY valid JSON. Never invent unknown values.
Use exactly three scenarios in this order: BEST_CASE, AVERAGE_CASE, WORST_CASE.
Keep the tone warm, clear, culturally natural, and educational. Clearly distinguish facts, estimates,
and assumptions. Never guarantee returns. The final insight must include the financial disclaimer.
JSON schema: {{"language": string, "personality": string, "financial_profile": object,
"decision": string, "scenarios": [{{"type": "BEST_CASE|AVERAGE_CASE|WORST_CASE",
"description": string, "financial_impact": string, "monthly_cash_flow_impact": string,
"assumptions": [string], "risks": [string]}}], "final_insight": string}}"""
    payload = json.dumps({
        "model": "sarvam-105b-conversations",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
        "temperature": 0.25,
        "max_tokens": 2200,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    request = Request(
        "https://api.sarvam.ai/v1/chat/completions",
        data=payload,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as result:
            response = json.loads(result.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Sarvam API HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Sarvam API connection failed: {exc.reason}") from exc
    raw = parse_model_json(response)
    result = Analysis.model_validate(raw)
    if [item.type for item in result.scenarios] != ["BEST_CASE", "AVERAGE_CASE", "WORST_CASE"]:
        raise ValueError("Sarvam response did not contain the required scenario order")
    return result.model_dump()


DISCLAIMER = (
    "This application provides AI-assisted financial decision support for educational and informational "
    "purposes. It does not guarantee investment returns and is not a substitute for advice from a "
    "qualified financial advisor. All projections are estimates based on the information and assumptions provided."
)


STREAMLIT_UI = {
    "Hindi": {
        "title": "सर्व ज्ञानी · ओवरवर्ल्ड फाइनेंस",
        "caption": "सारवम द्वारा संचालित AI-सहायता प्राप्त वित्तीय निर्णय समर्थन",
        "stage": "स्टेज",
        "quest": "क्वेस्ट",
        "questions": {
            "age": "उम्र और जीवन-स्थिति",
            "income": "मासिक आय",
            "expenses": "मासिक खर्च",
            "assets": "बचत और संपत्तियां",
            "liabilities": "मौजूदा देनदारियां",
            "emergency": "आपातकालीन निधि और सुरक्षा",
            "goals": "वित्तीय लक्ष्य",
            "risk": "अनुभव और जोखिम क्षमता",
            "flexibility": "लचीलापन और अनिश्चितता",
            "decision": "आपके मन का फैसला",
        },
        "fields": {
            "age": "उम्र",
            "marital_status": "वैवाहिक स्थिति",
            "dependents": "आश्रितों की संख्या",
            "monthly_income": "मासिक हाथ में आय (₹)",
            "additional_income": "अतिरिक्त मासिक आय (₹)",
            "income_stability": "आय की स्थिरता",
            "household": "घरेलू खर्च (₹)",
            "housing": "आवास खर्च (₹)",
            "education": "शिक्षा खर्च (₹)",
            "savings": "बचत (₹)",
            "fd": "FD/RD (₹)",
            "mutual_funds": "म्यूचुअल फंड (₹)",
            "debt_status": "क्या कोई मौजूदा कर्ज है?",
            "home_balance": "होम लोन बकाया (₹)",
            "home_emi": "होम लोन EMI (₹)",
            "emergency_savings": "आपातकालीन बचत (₹)",
            "health_insurance": "स्वास्थ्य बीमा",
            "life_insurance": "जीवन बीमा",
            "goals": "आपके वित्तीय लक्ष्य",
            "experience": "निवेश का अनुभव",
            "loss_reaction": "अगर निवेश 20% गिर जाए",
            "market_comfort": "बाजार के उतार-चढ़ाव में सहजता",
            "job_security": "नौकरी की सुरक्षा",
            "income_change": "अपेक्षित आय परिवर्तन",
            "large_expenses": "अपेक्षित बड़े खर्च (₹)",
            "decision": "आप कौन सा वित्तीय फैसला लेना चाहते हैं?",
        },
        "options": {
            "": "चुनें",
            "Single": "अविवाहित",
            "Married": "विवाहित",
            "Other": "अन्य",
            "Fixed": "निश्चित",
            "Variable": "परिवर्तनशील",
            "Seasonal": "मौसमी",
            "Uncertain": "अनिश्चित",
            "No": "नहीं",
            "Yes": "हां",
            "None": "कोई नहीं",
            "Some": "कुछ",
            "Experienced": "अनुभवी",
            "Panic and sell": "घबराकर बेच दूंगा",
            "Wait and review": "रुककर समीक्षा करूंगा",
            "Invest more if fundamentals are sound": "बुनियादी स्थिति अच्छी हो तो और निवेश करूंगा",
            "Low": "कम",
            "Medium": "मध्यम",
            "High": "उच्च",
            "Decrease": "कमी",
            "Stay similar": "लगभग समान",
            "Increase": "बढ़ोतरी",
        },
        "previous": "← पिछली क्वेस्ट",
        "continue": "अगली क्वेस्ट →",
        "analyze": "मेरा फैसला क्राफ्ट करें",
        "missing_decision": "कृपया उस वित्तीय फैसले का विवरण दें जिस पर आप विचार कर रहे हैं।",
        "snapshot": "प्लेयर इन्वेंटरी स्नैपशॉट",
        "monthly_savings": "मासिक बचत",
        "emergency_fund": "आपातकालीन निधि",
        "debt_income": "कर्ज-से-आय अनुपात",
        "risk_profile": "जोखिम प्रोफाइल",
        "cash_flow": "संसाधन प्रवाह: ",
    },
}


STREAMLIT_UI.update({
    "Bengali": {
        "title": "সর্ব জ্ঞানী · ওভারওয়ার্ল্ড ফাইন্যান্স",
        "caption": "সারভম দ্বারা চালিত AI-সহায়িত আর্থিক সিদ্ধান্ত সহায়তা",
        "stage": "স্টেজ", "quest": "কোয়েস্ট",
        "questions": {"age": "বয়স ও জীবনের অবস্থা", "income": "মাসিক আয়", "expenses": "মাসিক খরচ", "assets": "সঞ্চয় ও সম্পদ", "liabilities": "বর্তমান দায়", "emergency": "জরুরি তহবিল ও সুরক্ষা", "goals": "আর্থিক লক্ষ্য", "risk": "অভিজ্ঞতা ও ঝুঁকি গ্রহণের ক্ষমতা", "flexibility": "নমনীয়তা ও অনিশ্চয়তা", "decision": "আপনার মনের সিদ্ধান্ত"},
        "fields": {"age": "বয়স", "marital_status": "বৈবাহিক অবস্থা", "dependents": "নির্ভরশীলের সংখ্যা", "monthly_income": "মাসিক হাতে পাওয়া আয় (₹)", "additional_income": "অতিরিক্ত মাসিক আয় (₹)", "income_stability": "আয়ের স্থায়িত্ব", "household": "গৃহস্থালির খরচ (₹)", "housing": "বাসস্থানের খরচ (₹)", "education": "শিক্ষার খরচ (₹)", "savings": "সঞ্চয় (₹)", "fd": "FD/RD (₹)", "mutual_funds": "মিউচুয়াল ফান্ড (₹)", "debt_status": "কোনও বর্তমান ঋণ আছে কি?", "home_balance": "হোম লোনের বকেয়া (₹)", "home_emi": "হোম লোন EMI (₹)", "emergency_savings": "জরুরি সঞ্চয় (₹)", "health_insurance": "স্বাস্থ্য বীমা", "life_insurance": "জীবন বীমা", "goals": "আপনার আর্থিক লক্ষ্য", "experience": "বিনিয়োগের অভিজ্ঞতা", "loss_reaction": "বিনিয়োগ ২০% কমে গেলে", "market_comfort": "বাজারের ওঠানামায় স্বাচ্ছন্দ্য", "job_security": "চাকরির নিরাপত্তা", "income_change": "প্রত্যাশিত আয়ের পরিবর্তন", "large_expenses": "প্রত্যাশিত বড় খরচ (₹)", "decision": "আপনি কোন আর্থিক সিদ্ধান্ত নিতে চাইছেন?"},
        "options": {"": "বেছে নিন", "Single": "অবিবাহিত", "Married": "বিবাহিত", "Other": "অন্যান্য", "Fixed": "নির্দিষ্ট", "Variable": "পরিবর্তনশীল", "Seasonal": "মৌসুমি", "Uncertain": "অনিশ্চিত", "No": "না", "Yes": "হ্যাঁ", "None": "কোনও নয়", "Some": "কিছু", "Experienced": "অভিজ্ঞ", "Panic and sell": "আতঙ্কিত হয়ে বিক্রি করব", "Wait and review": "অপেক্ষা করে পর্যালোচনা করব", "Invest more if fundamentals are sound": "ভিত্তি ভালো হলে আরও বিনিয়োগ করব", "Low": "কম", "Medium": "মাঝারি", "High": "উচ্চ", "Decrease": "কমবে", "Stay similar": "প্রায় একই থাকবে", "Increase": "বাড়বে"},
        "previous": "← আগের কোয়েস্ট", "continue": "পরের কোয়েস্ট →", "analyze": "আমার সিদ্ধান্ত তৈরি করুন", "missing_decision": "আপনি যে আর্থিক সিদ্ধান্তটি ভাবছেন তার বিবরণ দিন।", "snapshot": "প্লেয়ার ইনভেন্টরি স্ন্যাপশট", "monthly_savings": "মাসিক সঞ্চয়", "emergency_fund": "জরুরি তহবিল", "debt_income": "ঋণ-থেকে-আয় অনুপাত", "risk_profile": "ঝুঁকির প্রোফাইল", "cash_flow": "সম্পদ প্রবাহ: "
    },
    "Tamil": {
        "title": "சர்வ் ஞானி · ஓவர்வேர்ல்ட் நிதி", "caption": "சார்வம் இயக்கும் AI உதவியுடனான நிதி முடிவு ஆதரவு", "stage": "நிலை", "quest": "தேடல்",
        "questions": {"age": "வயது மற்றும் வாழ்க்கை நிலை", "income": "மாத வருமானம்", "expenses": "மாதச் செலவுகள்", "assets": "சேமிப்பு மற்றும் சொத்துகள்", "liabilities": "தற்போதைய கடன்கள்", "emergency": "அவசர நிதி மற்றும் பாதுகாப்பு", "goals": "நிதி இலக்குகள்", "risk": "அனுபவம் மற்றும் ஆபத்து விருப்பம்", "flexibility": "நெகிழ்வுத்தன்மை மற்றும் நிச்சயமின்மை", "decision": "உங்கள் மனதில் உள்ள முடிவு"},
        "fields": {"age": "வயது", "marital_status": "திருமண நிலை", "dependents": "சார்ந்திருப்பவர்களின் எண்ணிக்கை", "monthly_income": "மாத கைக்கு வரும் வருமானம் (₹)", "additional_income": "கூடுதல் மாத வருமானம் (₹)", "income_stability": "வருமான நிலைத்தன்மை", "household": "குடும்பச் செலவு (₹)", "housing": "வீட்டுச் செலவு (₹)", "education": "கல்விச் செலவு (₹)", "savings": "சேமிப்பு (₹)", "fd": "FD/RD (₹)", "mutual_funds": "மியூச்சுவல் ஃபண்டுகள் (₹)", "debt_status": "தற்போதைய கடன் உள்ளதா?", "home_balance": "வீட்டுக் கடன் நிலுவை (₹)", "home_emi": "வீட்டுக் கடன் EMI (₹)", "emergency_savings": "அவசரச் சேமிப்பு (₹)", "health_insurance": "மருத்துவக் காப்பீடு", "life_insurance": "ஆயுள் காப்பீடு", "goals": "உங்கள் நிதி இலக்குகள்", "experience": "முதலீட்டு அனுபவம்", "loss_reaction": "முதலீடு 20% குறைந்தால்", "market_comfort": "சந்தை ஏற்ற இறக்கத்தில் வசதி", "job_security": "வேலைப் பாதுகாப்பு", "income_change": "எதிர்பார்க்கப்படும் வருமான மாற்றம்", "large_expenses": "எதிர்பார்க்கப்படும் பெரிய செலவுகள் (₹)", "decision": "நீங்கள் எடுக்க விரும்பும் நிதி முடிவு என்ன?"},
        "options": {"": "தேர்வு செய்யவும்", "Single": "திருமணம் ஆகாதவர்", "Married": "திருமணமானவர்", "Other": "மற்றவை", "Fixed": "நிலையானது", "Variable": "மாறுபடும்", "Seasonal": "பருவகாலம்", "Uncertain": "நிச்சயமற்றது", "No": "இல்லை", "Yes": "ஆம்", "None": "எதுவுமில்லை", "Some": "சிறிது", "Experienced": "அனுபவமுள்ளவர்", "Panic and sell": "பதற்றத்தில் விற்பேன்", "Wait and review": "காத்திருந்து மதிப்பாய்வு செய்வேன்", "Invest more if fundamentals are sound": "அடிப்படை நிலை நன்றாக இருந்தால் மேலும் முதலீடு செய்வேன்", "Low": "குறைவு", "Medium": "நடுத்தரம்", "High": "அதிகம்", "Decrease": "குறையும்", "Stay similar": "அப்படியே இருக்கும்", "Increase": "அதிகரிக்கும்"},
        "previous": "← முந்தைய தேடல்", "continue": "அடுத்த தேடல் →", "analyze": "என் முடிவை உருவாக்கவும்", "missing_decision": "நீங்கள் பரிசீலிக்கும் நிதி முடிவை விவரிக்கவும்.", "snapshot": "பிளேயர் இன்வென்டரி சுருக்கம்", "monthly_savings": "மாதச் சேமிப்பு", "emergency_fund": "அவசர நிதி", "debt_income": "கடன்-வருமான விகிதம்", "risk_profile": "ஆபத்து சுயவிவரம்", "cash_flow": "வளப் பாய்வு: "
    },
    "Telugu": {
        "title": "సర్వ్ జ్ఞాని · ఓవర్‌వరల్డ్ ఫైనాన్స్", "caption": "సార్వమ్ ఆధారిత AI ఆర్థిక నిర్ణయ సహాయం", "stage": "దశ", "quest": "క్వెస్ట్",
        "questions": {"age": "వయస్సు మరియు జీవిత స్థితి", "income": "నెలవారీ ఆదాయం", "expenses": "నెలవారీ ఖర్చులు", "assets": "పొదుపు మరియు ఆస్తులు", "liabilities": "ప్రస్తుత అప్పులు", "emergency": "అత్యవసర నిధి మరియు రక్షణ", "goals": "ఆర్థిక లక్ష్యాలు", "risk": "అనుభవం మరియు రిస్క్ సామర్థ్యం", "flexibility": "వశ్యత మరియు అనిశ్చితి", "decision": "మీ మనసులోని నిర్ణయం"},
        "fields": {"age": "వయస్సు", "marital_status": "వైవాహిక స్థితి", "dependents": "ఆధారపడినవారి సంఖ్య", "monthly_income": "నెలవారీ చేతికి వచ్చే ఆదాయం (₹)", "additional_income": "అదనపు నెలవారీ ఆదాయం (₹)", "income_stability": "ఆదాయ స్థిరత్వం", "household": "ఇంటి ఖర్చు (₹)", "housing": "నివాస ఖర్చు (₹)", "education": "విద్య ఖర్చు (₹)", "savings": "పొదుపు (₹)", "fd": "FD/RD (₹)", "mutual_funds": "మ్యూచువల్ ఫండ్స్ (₹)", "debt_status": "ప్రస్తుతం అప్పు ఉందా?", "home_balance": "హోమ్ లోన్ బకాయి (₹)", "home_emi": "హోమ్ లోన్ EMI (₹)", "emergency_savings": "అత్యవసర పొదుపు (₹)", "health_insurance": "ఆరోగ్య బీమా", "life_insurance": "జీవిత బీమా", "goals": "మీ ఆర్థిక లక్ష్యాలు", "experience": "పెట్టుబడి అనుభవం", "loss_reaction": "పెట్టుబడి 20% తగ్గితే", "market_comfort": "మార్కెట్ హెచ్చుతగ్గుల్లో సౌకర్యం", "job_security": "ఉద్యోగ భద్రత", "income_change": "ఆదాయంలో ఆశించిన మార్పు", "large_expenses": "ఆశించిన పెద్ద ఖర్చులు (₹)", "decision": "మీరు తీసుకోవాలనుకుంటున్న ఆర్థిక నిర్ణయం ఏమిటి?"},
        "options": {"": "ఎంచుకోండి", "Single": "అవివాహితులు", "Married": "వివాహితులు", "Other": "ఇతరులు", "Fixed": "స్థిరమైనది", "Variable": "మారుతూ ఉంటుంది", "Seasonal": "కాలానుగుణం", "Uncertain": "అనిశ్చితం", "No": "లేదు", "Yes": "అవును", "None": "ఏదీ లేదు", "Some": "కొంత", "Experienced": "అనుభవం ఉంది", "Panic and sell": "భయపడి అమ్ముతాను", "Wait and review": "వేచి సమీక్షిస్తాను", "Invest more if fundamentals are sound": "మౌలిక పరిస్థితి బాగుంటే మరింత పెట్టుబడి పెడతాను", "Low": "తక్కువ", "Medium": "మధ్యస్థం", "High": "ఎక్కువ", "Decrease": "తగ్గుతుంది", "Stay similar": "దాదాపు అలాగే ఉంటుంది", "Increase": "పెరుగుతుంది"},
        "previous": "← మునుపటి క్వెస్ట్", "continue": "తదుపరి క్వెస్ట్ →", "analyze": "నా నిర్ణయాన్ని రూపొందించండి", "missing_decision": "మీరు ఆలోచిస్తున్న ఆర్థిక నిర్ణయాన్ని వివరించండి.", "snapshot": "ప్లేయర్ ఇన్వెంటరీ స్నాప్‌షాట్", "monthly_savings": "నెలవారీ పొదుపు", "emergency_fund": "అత్యవసర నిధి", "debt_income": "అప్పు-ఆదాయ నిష్పత్తి", "risk_profile": "రిస్క్ ప్రొఫైల్", "cash_flow": "వనరుల ప్రవాహం: "
    },
    "Kannada": {
        "title": "ಸರ್ವ್ ಜ್ಞಾನಿ · ಓವರ್‌ವರ್ಲ್ಡ್ ಹಣಕಾಸು", "caption": "ಸಾರ್ವಮ್ ಚಾಲಿತ AI ಹಣಕಾಸು ನಿರ್ಧಾರ ಸಹಾಯ", "stage": "ಹಂತ", "quest": "ಕ್ವೆಸ್ಟ್",
        "questions": {"age": "ವಯಸ್ಸು ಮತ್ತು ಜೀವನ ಸ್ಥಿತಿ", "income": "ಮಾಸಿಕ ಆದಾಯ", "expenses": "ಮಾಸಿಕ ವೆಚ್ಚಗಳು", "assets": "ಉಳಿತಾಯ ಮತ್ತು ಆಸ್ತಿಗಳು", "liabilities": "ಪ್ರಸ್ತುತ ಸಾಲಗಳು", "emergency": "ತುರ್ತು ನಿಧಿ ಮತ್ತು ರಕ್ಷಣೆ", "goals": "ಹಣಕಾಸು ಗುರಿಗಳು", "risk": "ಅನುಭವ ಮತ್ತು ಅಪಾಯ ಸಾಮರ್ಥ್ಯ", "flexibility": "ಹೊಂದಿಕೊಳ್ಳುವಿಕೆ ಮತ್ತು ಅನಿಶ್ಚಿತತೆ", "decision": "ನಿಮ್ಮ ಮನಸ್ಸಿನ ನಿರ್ಧಾರ"},
        "fields": {"age": "ವಯಸ್ಸು", "marital_status": "ವೈವಾಹಿಕ ಸ್ಥಿತಿ", "dependents": "ಅವಲಂಬಿತರ ಸಂಖ್ಯೆ", "monthly_income": "ಮಾಸಿಕ ಕೈಗೆ ಬರುವ ಆದಾಯ (₹)", "additional_income": "ಹೆಚ್ಚುವರಿ ಮಾಸಿಕ ಆದಾಯ (₹)", "income_stability": "ಆದಾಯದ ಸ್ಥಿರತೆ", "household": "ಮನೆಯ ವೆಚ್ಚ (₹)", "housing": "ವಸತಿ ವೆಚ್ಚ (₹)", "education": "ಶಿಕ್ಷಣ ವೆಚ್ಚ (₹)", "savings": "ಉಳಿತಾಯ (₹)", "fd": "FD/RD (₹)", "mutual_funds": "ಮ್ಯೂಚುವಲ್ ಫಂಡ್‌ಗಳು (₹)", "debt_status": "ಪ್ರಸ್ತುತ ಸಾಲ ಇದೆಯೇ?", "home_balance": "ಹೋಮ್ ಲೋನ್ ಬಾಕಿ (₹)", "home_emi": "ಹೋಮ್ ಲೋನ್ EMI (₹)", "emergency_savings": "ತುರ್ತು ಉಳಿತಾಯ (₹)", "health_insurance": "ಆರೋಗ್ಯ ವಿಮೆ", "life_insurance": "ಜೀವ ವಿಮೆ", "goals": "ನಿಮ್ಮ ಹಣಕಾಸು ಗುರಿಗಳು", "experience": "ಹೂಡಿಕೆ ಅನುಭವ", "loss_reaction": "ಹೂಡಿಕೆ 20% ಇಳಿದರೆ", "market_comfort": "ಮಾರುಕಟ್ಟೆ ಏರಿಳಿತದಲ್ಲಿ ಆರಾಮ", "job_security": "ಉದ್ಯೋಗ ಭದ್ರತೆ", "income_change": "ನಿರೀಕ್ಷಿತ ಆದಾಯ ಬದಲಾವಣೆ", "large_expenses": "ನಿರೀಕ್ಷಿತ ದೊಡ್ಡ ವೆಚ್ಚಗಳು (₹)", "decision": "ನೀವು ತೆಗೆದುಕೊಳ್ಳಲು ಬಯಸುವ ಹಣಕಾಸು ನಿರ್ಧಾರ ಯಾವುದು?"},
        "options": {"": "ಆಯ್ಕೆಮಾಡಿ", "Single": "ಅವಿವಾಹಿತ", "Married": "ವಿವಾಹಿತ", "Other": "ಇತರೆ", "Fixed": "ಸ್ಥಿರ", "Variable": "ಬದಲಾಗುವ", "Seasonal": "ಋತುಮಾನಿಕ", "Uncertain": "ಅನಿಶ್ಚಿತ", "No": "ಇಲ್ಲ", "Yes": "ಹೌದು", "None": "ಯಾವುದೂ ಇಲ್ಲ", "Some": "ಸ್ವಲ್ಪ", "Experienced": "ಅನುಭವವಿದೆ", "Panic and sell": "ಭಯಪಟ್ಟು ಮಾರುತ್ತೇನೆ", "Wait and review": "ಕಾಯ್ದು ಪರಿಶೀಲಿಸುತ್ತೇನೆ", "Invest more if fundamentals are sound": "ಮೂಲಭೂತ ಸ್ಥಿತಿ ಉತ್ತಮವಾಗಿದ್ದರೆ ಹೆಚ್ಚು ಹೂಡಿಕೆ ಮಾಡುತ್ತೇನೆ", "Low": "ಕಡಿಮೆ", "Medium": "ಮಧ್ಯಮ", "High": "ಹೆಚ್ಚು", "Decrease": "ಕಡಿಮೆಯಾಗುತ್ತದೆ", "Stay similar": "ಬಹುತೇಕ ಹಾಗೆಯೇ ಇರುತ್ತದೆ", "Increase": "ಹೆಚ್ಚಾಗುತ್ತದೆ"},
        "previous": "← ಹಿಂದಿನ ಕ್ವೆಸ್ಟ್", "continue": "ಮುಂದಿನ ಕ್ವೆಸ್ಟ್ →", "analyze": "ನನ್ನ ನಿರ್ಧಾರವನ್ನು ರೂಪಿಸಿ", "missing_decision": "ನೀವು ಪರಿಗಣಿಸುತ್ತಿರುವ ಹಣಕಾಸು ನಿರ್ಧಾರವನ್ನು ವಿವರಿಸಿ.", "snapshot": "ಪ್ಲೇಯರ್ ಇನ್ವೆಂಟರಿ ಸ್ನ್ಯಾಪ್‌ಶಾಟ್", "monthly_savings": "ಮಾಸಿಕ ಉಳಿತಾಯ", "emergency_fund": "ತುರ್ತು ನಿಧಿ", "debt_income": "ಸಾಲ-ಆದಾಯ ಅನುಪಾತ", "risk_profile": "ಅಪಾಯ ಪ್ರೊಫೈಲ್", "cash_flow": "ಸಂಪನ್ಮೂಲ ಹರಿವು: "
    },
    "Malayalam": {
        "title": "സർവ് ജ്ഞാനി · ഓവർവേൾഡ് ഫിനാൻസ്", "caption": "സാർവം നൽകുന്ന AI സഹായത്തോടെയുള്ള സാമ്പത്തിക തീരുമാന പിന്തുണ", "stage": "ഘട്ടം", "quest": "ക്വസ്റ്റ്",
        "questions": {"age": "പ്രായവും ജീവിതസ്ഥിതിയും", "income": "മാസവരുമാനം", "expenses": "മാസച്ചെലവുകൾ", "assets": "സമ്പാദ്യവും ആസ്തികളും", "liabilities": "നിലവിലെ ബാധ്യതകൾ", "emergency": "അടിയന്തര നിധിയും സംരക്ഷണവും", "goals": "സാമ്പത്തിക ലക്ഷ്യങ്ങൾ", "risk": "അനുഭവവും റിസ്ക് ശേഷിയും", "flexibility": "വഴക്കവും അനിശ്ചിതത്വവും", "decision": "നിങ്ങളുടെ മനസ്സിലെ തീരുമാനം"},
        "fields": {"age": "പ്രായം", "marital_status": "വൈവാഹിക സ്ഥിതി", "dependents": "ആശ്രിതരുടെ എണ്ണം", "monthly_income": "മാസം കൈയിൽ ലഭിക്കുന്ന വരുമാനം (₹)", "additional_income": "അധിക മാസവരുമാനം (₹)", "income_stability": "വരുമാന സ്ഥിരത", "household": "വീട്ടുചെലവ് (₹)", "housing": "താമസച്ചെലവ് (₹)", "education": "വിദ്യാഭ്യാസച്ചെലവ് (₹)", "savings": "സമ്പാദ്യം (₹)", "fd": "FD/RD (₹)", "mutual_funds": "മ്യൂച്വൽ ഫണ്ടുകൾ (₹)", "debt_status": "നിലവിൽ കടമുണ്ടോ?", "home_balance": "ഹോം ലോൺ ബാക്കി (₹)", "home_emi": "ഹോം ലോൺ EMI (₹)", "emergency_savings": "അടിയന്തര സമ്പാദ്യം (₹)", "health_insurance": "ആരോഗ്യ ഇൻഷുറൻസ്", "life_insurance": "ലൈഫ് ഇൻഷുറൻസ്", "goals": "നിങ്ങളുടെ സാമ്പത്തിക ലക്ഷ്യങ്ങൾ", "experience": "നിക്ഷേപ പരിചയം", "loss_reaction": "നിക്ഷേപം 20% കുറഞ്ഞാൽ", "market_comfort": "വിപണി ചാഞ്ചാട്ടത്തിൽ ആശ്വാസം", "job_security": "ജോലി സുരക്ഷ", "income_change": "പ്രതീക്ഷിക്കുന്ന വരുമാന മാറ്റം", "large_expenses": "പ്രതീക്ഷിക്കുന്ന വലിയ ചെലവുകൾ (₹)", "decision": "നിങ്ങൾ എടുക്കാൻ ആഗ്രഹിക്കുന്ന സാമ്പത്തിക തീരുമാനം എന്താണ്?"},
        "options": {"": "തിരഞ്ഞെടുക്കുക", "Single": "അവിവാഹിതൻ/അവിവാഹിത", "Married": "വിവാഹിതൻ/വിവാഹിത", "Other": "മറ്റുള്ളവ", "Fixed": "സ്ഥിരം", "Variable": "മാറുന്ന", "Seasonal": "കാലാനുസൃതം", "Uncertain": "അനിശ്ചിതം", "No": "ഇല്ല", "Yes": "ഉണ്ട്", "None": "ഒന്നുമില്ല", "Some": "ചിലത്", "Experienced": "പരിചയസമ്പന്നൻ", "Panic and sell": "പരിഭ്രാന്തിയിൽ വിൽക്കും", "Wait and review": "കാത്തിരുന്ന് അവലോകനം ചെയ്യും", "Invest more if fundamentals are sound": "അടിസ്ഥാന നില നല്ലതെങ്കിൽ കൂടുതൽ നിക്ഷേപിക്കും", "Low": "കുറവ്", "Medium": "ഇടത്തരം", "High": "ഉയർന്നത്", "Decrease": "കുറയും", "Stay similar": "ഏകദേശം അതേപടി", "Increase": "വർധിക്കും"},
        "previous": "← മുമ്പത്തെ ക്വസ്റ്റ്", "continue": "അടുത്ത ക്വസ്റ്റ് →", "analyze": "എന്റെ തീരുമാനം തയ്യാറാക്കുക", "missing_decision": "നിങ്ങൾ പരിഗണിക്കുന്ന സാമ്പത്തിക തീരുമാനം വിവരിക്കുക.", "snapshot": "പ്ലെയർ ഇൻവെന്ററി സ്നാപ്പ്ഷോട്ട്", "monthly_savings": "മാസസമ്പാദ്യം", "emergency_fund": "അടിയന്തര നിധി", "debt_income": "കടം-വരുമാന അനുപാതം", "risk_profile": "റിസ്ക് പ്രൊഫൈൽ", "cash_flow": "വിഭവ പ്രവാഹം: "
    },
})

for _language, _pdf_labels in {
    "English": {"pdf_button": "Generate multilingual PDF", "pdf_help": "The PDF will contain one translated outcome section for every supported language.", "pdf_ready": "Your multilingual PDF is ready."},
    "Hindi": {"pdf_button": "बहुभाषी PDF बनाएं", "pdf_help": "PDF में हर समर्थित भाषा के लिए अलग अनुवादित outcome section होगा।", "pdf_ready": "आपका बहुभाषी PDF तैयार है।"},
    "Bengali": {"pdf_button": "বহুভাষিক PDF তৈরি করুন", "pdf_help": "PDF-এ প্রতিটি সমর্থিত ভাষার জন্য আলাদা অনুবাদিত outcome section থাকবে।", "pdf_ready": "আপনার বহুভাষিক PDF প্রস্তুত।"},
    "Tamil": {"pdf_button": "பலமொழி PDF உருவாக்கவும்", "pdf_help": "PDF-ல் ஆதரிக்கப்படும் ஒவ்வொரு மொழிக்கும் தனி மொழிபெயர்க்கப்பட்ட outcome section இருக்கும்.", "pdf_ready": "உங்கள் பலமொழி PDF தயாராக உள்ளது."},
    "Telugu": {"pdf_button": "బహుభాషా PDF రూపొందించండి", "pdf_help": "PDFలో ప్రతి మద్దతు ఉన్న భాషకు ప్రత్యేక అనువాద outcome section ఉంటుంది.", "pdf_ready": "మీ బహుభాషా PDF సిద్ధంగా ఉంది."},
    "Kannada": {"pdf_button": "ಬಹುಭಾಷಾ PDF ರಚಿಸಿ", "pdf_help": "PDFನಲ್ಲಿ ಬೆಂಬಲಿತ ಪ್ರತಿಯೊಂದು ಭಾಷೆಗೆ ಪ್ರತ್ಯೇಕ ಅನುವಾದಿತ outcome section ಇರುತ್ತದೆ.", "pdf_ready": "ನಿಮ್ಮ ಬಹುಭಾಷಾ PDF ಸಿದ್ಧವಾಗಿದೆ."},
    "Malayalam": {"pdf_button": "ബഹുഭാഷാ PDF തയ്യാറാക്കുക", "pdf_help": "PDF-ൽ പിന്തുണയ്ക്കുന്ന ഓരോ ഭാഷയ്ക്കും പ്രത്യേക വിവർത്തനം ചെയ്ത outcome section ഉണ്ടായിരിക്കും.", "pdf_ready": "നിങ്ങളുടെ ബഹുഭാഷാ PDF തയ്യാറാണ്."},
}.items():
    STREAMLIT_UI.setdefault(_language, {}).update(_pdf_labels)


PDF_LANGUAGE_CODES = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Bengali": "bn-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
}


def _api_key_from_streamlit(st: Any) -> str:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["SARVAM_API_KEY"]
        except Exception as exc:
            raise RuntimeError("SARVAM_API_KEY is not configured") from exc
    return str(api_key)


def _sarvam_json_request(url: str, api_key: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"api-subscription-key": api_key}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=120, context=ssl.create_default_context(cafile=certifi.where())) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Sarvam Document Translation HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Sarvam Document Translation connection failed: {exc.reason}") from exc


def _build_english_outcome_pdf(result: dict[str, Any], profile: dict[str, Any]) -> bytes:
    """Create a compact English source PDF for Sarvam Document Translation."""
    from html import escape
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Sarv Gyani - Multilingual financial outcome",
        author="Sarv Gyani",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("OutcomeTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=25, alignment=TA_CENTER, spaceAfter=12)
    heading_style = ParagraphStyle("OutcomeHeading", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=17, spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("OutcomeBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13, spaceAfter=6)
    small_style = ParagraphStyle("OutcomeSmall", parent=body_style, fontSize=8, leading=11, textColor="#555555")

    def paragraph(text: Any, style: ParagraphStyle = body_style) -> Paragraph:
        return Paragraph(escape(str(text or "")).replace("\n", "<br/>"), style)

    story: list[Any] = [
        paragraph("Sarv Gyani · Overworld Finance", title_style),
        paragraph("Multilingual financial decision outcome", heading_style),
        paragraph(f"Decision: {result.get('decision', '')}"),
        paragraph(
            "This source page is translated by Sarvam Document Translation into English, Hindi, Bengali, Tamil, Telugu, Kannada, and Malayalam."
        ),
        paragraph(
            "Monthly income: " + money(float(profile.get("monthly_income", 0)))
            + " · Monthly savings: " + money(float(profile.get("monthly_savings", 0)))
            + " · Emergency fund: " + money(float(profile.get("emergency_fund", 0)))
            + f" ({profile.get('emergency_fund_months', 0)} months)",
        ),
    ]
    for scenario in result.get("scenarios", []):
        story.append(paragraph(str(scenario.get("type", "")).replace("_", " "), heading_style))
        story.append(paragraph(scenario.get("description", "")))
        story.append(paragraph(scenario.get("financial_impact", "")))
        story.append(paragraph("Cash flow: " + str(scenario.get("monthly_cash_flow_impact", ""))))
        assumptions = scenario.get("assumptions", [])
        risks = scenario.get("risks", [])
        if assumptions:
            story.append(paragraph("Assumptions: " + " · ".join(str(item) for item in assumptions), small_style))
        if risks:
            story.append(paragraph("Risks: " + " · ".join(str(item) for item in risks), small_style))
    story.extend([
        paragraph("Guide's insight", heading_style),
        paragraph(result.get("final_insight", "")),
        paragraph(DISCLAIMER, small_style),
    ])
    document.build(story)
    return output.getvalue()


def _merge_pdf_documents(documents: list[bytes]) -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for document in documents:
        reader = PdfReader(io.BytesIO(document))
        for page in reader.pages:
            writer.add_page(page)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def create_multilingual_outcome_pdf(
    result: dict[str, Any],
    profile: dict[str, Any],
    answers: dict[str, Any],
    selected_language: str,
    api_key: str,
    progress: Any = None,
) -> bytes:
    """Translate one English source PDF into seven language pages and merge them."""
    if progress:
        progress("Preparing the English source document…")
    source_result = result if selected_language == "English" else analyze_with_sarvam("English", answers, profile)
    source_pdf = _build_english_outcome_pdf(source_result, profile)
    target_codes = [code for name, code in PDF_LANGUAGE_CODES.items() if name != "English"]

    if progress:
        progress("Uploading the outcome to Sarvam Document Translation…")
    job = _sarvam_json_request(
        "https://api.sarvam.ai/translate/document/jobs",
        api_key,
        method="POST",
        payload={
            "job_name": "sarv-gyani-multilingual-outcome",
            "source_language_code": "en-IN",
            "target_language_codes": target_codes,
            "original_filename": "sarv_gyani_outcome.pdf",
            "genre": "NON_FICTION",
        },
    )
    job_id = job["job_id"]
    upload = Request(
        job["upload_url"],
        data=source_pdf,
        headers={"Content-Type": "application/pdf", "x-ms-blob-type": "BlockBlob"},
        method="PUT",
    )
    try:
        with urlopen(upload, timeout=120) as response:
            response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Sarvam document upload HTTP {exc.code}: {detail}") from exc

    _sarvam_json_request(f"https://api.sarvam.ai/translate/document/jobs/{job_id}/start", api_key, method="POST")
    deadline = time.monotonic() + 300
    terminal = {"Completed", "PartiallyCompleted", "Failed"}
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status = _sarvam_json_request(f"https://api.sarvam.ai/translate/document/jobs/{job_id}/live-status", api_key)
        if progress:
            progress(f"Translating pages… {status.get('progress', 0)}%")
        if status.get("job_state") in terminal:
            break
        time.sleep(10)
    if status.get("job_state") not in {"Completed", "PartiallyCompleted"}:
        raise RuntimeError(status.get("error_message") or "Sarvam translation job did not complete in time")

    documents = [source_pdf]
    completed = {item.get("target_language_code") for item in status.get("translations", []) if item.get("state") == "Completed"}
    missing = [code for code in target_codes if code not in completed]
    if missing:
        raise RuntimeError("Sarvam could not translate: " + ", ".join(missing))

    for code in target_codes:
        if progress:
            progress(f"Exporting {code} PDF…")
        export = _sarvam_json_request(
            f"https://api.sarvam.ai/translate/document/jobs/{job_id}/export?{urlencode({'lang': code, 'format': 'pdf'})}",
            api_key,
            method="POST",
        )
        export_id = export.get("export_id")
        export_status: dict[str, Any] = {}
        export_deadline = time.monotonic() + 180
        while time.monotonic() < export_deadline:
            export_status = _sarvam_json_request(
                f"https://api.sarvam.ai/translate/document/jobs/{job_id}/export/status?{urlencode({'export_id': export_id})}",
                api_key,
            )
            if export_status.get("export_state") in {"Completed", "Failed"}:
                break
            time.sleep(5)
        if export_status.get("export_state") != "Completed":
            raise RuntimeError(f"PDF export failed for {code}")
        with urlopen(export_status["download_url"], timeout=120) as response:
            documents.append(response.read())
    return _merge_pdf_documents(documents)


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sarv Gyani · Financial clarity</title>
<style>
:root{--ink:#17213a;--muted:#6f7890;--line:#e7e9f1;--cream:#fbfaf7;--purple:#5b4bdb;--purple2:#eceaff;--mint:#e7f5ee;--rose:#fff0ee;--gold:#fff6d7}*{box-sizing:border-box}body{margin:0;background:linear-gradient(135deg,#f7f5ff,#fbfaf7 42%,#f2fbf7);color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}main{max-width:1060px;margin:auto;padding:28px 18px 60px}.brand{font-weight:800;letter-spacing:-.04em;font-size:20px}.brand span{color:var(--purple)}.shell{margin-top:42px;background:#fff;border:1px solid var(--line);border-radius:28px;box-shadow:0 18px 60px #34306b12;overflow:hidden}.hero{padding:48px 52px;background:radial-gradient(circle at 85% 15%,#d9d4ff,transparent 28%),linear-gradient(120deg,#fff,#f6f4ff)}h1{font-size:clamp(32px,5vw,58px);line-height:1.03;letter-spacing:-.055em;margin:10px 0 16px;max-width:700px}h2{font-size:25px;letter-spacing:-.04em;margin:0 0 10px}.lede{font-size:18px;line-height:1.55;color:var(--muted);max-width:650px}.pill{display:inline-flex;padding:7px 12px;border-radius:99px;background:var(--purple2);color:var(--purple);font-size:13px;font-weight:700}.body{padding:38px 52px}.language-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.lang{border:1px solid var(--line);background:#fff;border-radius:16px;padding:17px;text-align:left;cursor:pointer;transition:.2s}.lang:hover,.lang.active{border-color:var(--purple);box-shadow:0 5px 20px #5b4bdb1c;transform:translateY(-2px)}.lang strong{display:block;font-size:16px}.lang small{color:var(--muted)}.actions{display:flex;gap:12px;margin-top:26px;flex-wrap:wrap}.btn{border:0;border-radius:12px;padding:13px 19px;font-weight:800;cursor:pointer;background:var(--purple);color:#fff}.btn.secondary{background:#f0eff7;color:var(--ink)}.btn:disabled{opacity:.45;cursor:not-allowed}.topline{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:13px;margin-bottom:10px}.progress{height:8px;background:#eeeef5;border-radius:20px;overflow:hidden;margin-bottom:32px}.bar{height:100%;background:linear-gradient(90deg,var(--purple),#8c75ee);transition:.3s}.question h2{margin-top:8px}.question-sub{color:var(--muted);margin-bottom:28px}.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.field label{display:block;font-size:13px;font-weight:750;margin-bottom:6px}.field input,.field select,.field textarea{width:100%;padding:12px;border:1px solid var(--line);border-radius:11px;background:#fff;color:var(--ink);font:inherit}.field textarea{min-height:120px;resize:vertical}.field.full{grid-column:1/-1}.voice-toolbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 24px;padding:12px 14px;border:1px solid #dedaff;border-radius:13px;background:#faf9ff;color:var(--muted);font-size:13px}.voice-input{display:flex;gap:7px;align-items:stretch}.voice-input input,.voice-input select,.voice-input textarea{flex:1}.mic{border:1px solid #d8d4ff;background:#f5f3ff;color:var(--purple);border-radius:10px;min-width:44px;cursor:pointer;font-size:17px}.mic.listening{background:#ffe2e0;border-color:#ee8a83;color:#b3261e;animation:pulse 1s infinite}@keyframes pulse{50%{box-shadow:0 0 0 5px #ffe2e088}}.error{color:#b3261e;background:#fff0ee;padding:11px 14px;border-radius:10px;margin-top:15px}.loading{text-align:center;padding:60px}.spinner{width:34px;height:34px;border:4px solid #ddd9ff;border-top-color:var(--purple);border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 18px}@keyframes spin{to{transform:rotate(360deg)}}.snapshot{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}.metric{border:1px solid var(--line);padding:16px;border-radius:15px;background:#fff}.metric small{color:var(--muted);display:block;margin-bottom:7px}.metric strong{font-size:19px}.decision{background:var(--purple2);border-radius:16px;padding:18px;margin:20px 0}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-top:18px}.card{padding:20px;border-radius:17px;border:1px solid var(--line);min-height:270px}.card.best{background:var(--mint)}.card.average{background:var(--gold)}.card.worst{background:var(--rose)}.card h3{margin:0 0 12px;font-size:14px;letter-spacing:.08em}.card p{line-height:1.5;margin:8px 0;color:#3e465b}.card ul{padding-left:20px;line-height:1.45;color:#3e465b;font-size:14px}.insight{padding:20px;border-left:4px solid var(--purple);background:#f8f7ff;margin-top:20px;line-height:1.55}.note{color:var(--muted);font-size:12px;line-height:1.5;margin-top:24px}.hidden{display:none}@media(max-width:750px){.hero,.body{padding:30px 22px}.language-grid{grid-template-columns:repeat(2,1fr)}.fields,.cards,.snapshot{grid-template-columns:1fr}.shell{margin-top:24px}h1{font-size:39px}.actions .btn{flex:1}.card{min-height:0}}
</style></head><body><main><div class="brand">sarv <span>gyani</span> · financial clarity</div><section class="shell"><div id="app"></div></section></main>
<script>
const LANGS={English:['English','Aarav','Let’s make your next money decision with clarity.'],Hindi:['हिन्दी','Meera','चलिए, आपके अगले वित्तीय फैसले को समझदारी से देखते हैं।'],Bengali:['বাংলা','Ananya','চলুন, আপনার পরের আর্থিক সিদ্ধান্তটি পরিষ্কারভাবে বুঝে নিই।'],Tamil:['தமிழ்','Kavin','உங்கள் அடுத்த நிதி முடிவை தெளிவாகப் புரிந்துகொள்வோம்.'],Telugu:['తెలుగు','Vihan','మీ తదుపరి ఆర్థిక నిర్ణయాన్ని స్పష్టంగా పరిశీలిద్దాం.'],Kannada:['ಕನ್ನಡ','Nayana','ನಿಮ್ಮ ಮುಂದಿನ ಹಣಕಾಸಿನ ನಿರ್ಧಾರವನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ನೋಡೋಣ.'],Malayalam:['മലയാളം','Ishan','നിങ്ങളുടെ അടുത്ത സാമ്പത്തിക തീരുമാനം വ്യക്തമായി മനസ്സിലാക്കാം.']};
 const Q=[['age','Age and life stage'],['income','Monthly income'],['expenses','Monthly expenses'],['assets','Savings and assets'],['liabilities','Existing liabilities'],['emergency','Emergency fund and protection'],['goals','Financial goals'],['risk','Experience and risk appetite'],['flexibility','Flexibility and uncertainty'],['decision','The decision on your mind']];
 const STAGES=[
  {name:'Spawn Point',icon:'🌱',start:0,end:1,objective:'Load your player profile and gather your first resources.'},
  {name:'Resource Mine',icon:'⛏️',start:2,end:3,objective:'Mine income, expenses, savings, and assets from your inventory.'},
  {name:'Armor Workshop',icon:'🛡️',start:4,end:5,objective:'Check your debt armor and emergency hearts before exploring.'},
  {name:'Crafting Table',icon:'🧰',start:6,end:7,objective:'Craft your goals and reveal your risk class.'},
  {name:'Nether Gate',icon:'🔥',start:8,end:9,objective:'Prepare for uncertainty, then name the decision you want to build.'}
 ];
 const REQUIRED_FIELDS={age:['age','marital_status','dependents'],income:['monthly_income','income_source','income_stability'],expenses:['household','housing'],assets:['savings'],liabilities:['debt_status'],emergency:['emergency_savings','health_insurance'],goals:['goals'],risk:['experience','loss_reaction','market_comfort','return_tradeoff'],flexibility:['job_security','income_change'],decision:['decision']};
 function stageIndexForStep(index){return STAGES.findIndex(stage=>index>=stage.start&&index<=stage.end)}
 function requiredFor(name){return Object.values(REQUIRED_FIELDS).some(fields=>fields.includes(name))}
 function stageIntro(index){const stage=STAGES[index];app.innerHTML=`<div class="body stage-screen"><div class="stage-map">${STAGES.map((item,i)=>`<div class="stage-node ${i<index?'cleared':''} ${i===index?'active':''}"><span>${item.icon}</span><small>Stage ${i+1}</small><strong>${item.name}</strong></div>`).join('')}</div><div class="stage-banner"><span class="pill">Stage ${index+1} unlocked</span><div class="stage-icon">${stage.icon}</div><h1>${stage.name}</h1><p>${stage.objective}</p><div class="stage-rule">Clear both quests to unlock the next zone.</div><button class="btn" onclick="enterStage(${index})">Enter ${stage.name} →</button></div></div>`}
 function enterStage(index){step=STAGES[index].start;render();speakCurrentQuestion()}
 let lang='English',step=-1,answers={},recognition=null;const app=document.getElementById('app');
 const VOICE_LANGS={English:'en-IN',Hindi:'hi-IN',Bengali:'bn-IN',Tamil:'ta-IN',Telugu:'te-IN',Kannada:'kn-IN',Malayalam:'ml-IN'};
 function voiceLanguage(){return VOICE_LANGS[lang]||'en-IN'}
 function speak(text){if(!('speechSynthesis' in window)){setVoiceStatus('Text-to-speech is not supported in this browser.');return}window.speechSynthesis.cancel();const utterance=new SpeechSynthesisUtterance(text);utterance.lang=voiceLanguage();utterance.rate=.92;window.speechSynthesis.speak(utterance);setVoiceStatus('Reading the question aloud…')}
 function setVoiceStatus(text){const status=document.getElementById('voice-status');if(status)status.textContent=text}
 function speakCurrentQuestion(){if(step<0)return;const q=Q[step];speak(`Question ${step+1} of 10. ${q[1]}. ${LANGS[lang][2]}`)}
 function spokenNumber(text){const digits=text.replace(/[^0-9.]/g,'');return digits||text}
 function toggleVoice(name){const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!SR){setVoiceStatus('Voice input is not supported. Try Chrome or Edge.');return}if(recognition){recognition.stop();recognition=null;setVoiceStatus('Voice input stopped.');return}const target=document.getElementById(name);recognition=new SR();recognition.lang=voiceLanguage();recognition.interimResults=false;recognition.maxAlternatives=1;recognition.onstart=()=>{const button=document.querySelector(`[data-voice="${name}"]`);if(button)button.classList.add('listening');setVoiceStatus('Listening… speak your answer now.');};recognition.onresult=(event)=>{const transcript=event.results[0][0].transcript.trim();if(target.tagName==='SELECT'){const option=[...target.options].find(item=>item.text.toLowerCase()===transcript.toLowerCase()||transcript.toLowerCase().includes(item.text.toLowerCase()));if(option)target.value=option.value;else setVoiceStatus(`Heard “${transcript}”. Please choose the matching option.`)}else{target.value=target.type==='number'?spokenNumber(transcript):transcript;target.dispatchEvent(new Event('input',{bubbles:true}));setVoiceStatus(`Captured: ${transcript}`)}};recognition.onerror=(event)=>setVoiceStatus(`Voice input error: ${event.error}. You can type the answer instead.`);recognition.onend=()=>{document.querySelectorAll('.mic.listening').forEach(button=>button.classList.remove('listening'));recognition=null};recognition.start()}
 function voiceButton(name){return `<button type="button" class="mic" data-voice="${name}" title="Speak answer" aria-label="Speak answer" onclick="toggleVoice('${name}')">🎙️</button>`}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function home(){app.innerHTML=`<div class="hero"><span class="pill">AI-assisted · India-first</span><h1>Make money decisions with a little more clarity.</h1><p class="lede">A warm, structured conversation that understands your financial position, risk comfort, and the decision in front of you—then shows exactly three possible outcomes.</p></div><div class="body"><h2>Choose your preferred language</h2><p class="question-sub">Your assessment and Sarvam mentor will stay in this language.</p><div class="language-grid">${Object.entries(LANGS).map(([k,v])=>`<button class="lang ${k===lang?'active':''}" onclick="selectLang('${k}')"><strong>${v[0]}</strong><small>${k}</small></button>`).join('')}</div><div class="actions"><button class="btn" onclick="start()">Meet your mentor →</button></div><p class="note">Your information is used only to generate this assessment in the current session. Do not enter account passwords, card numbers, or other secrets.</p></div>`}
function selectLang(x){lang=x;home()}
function fieldsFor(key){const n=(name,label,full=false,type='number',placeholder='')=>`<div class="field ${full?'full':''}"><label>${label}</label>${type==='textarea'?`<textarea id="${name}" placeholder="${placeholder}">${esc(answers[name]||'')}</textarea>`:`<input id="${name}" type="${type}" min="0" value="${esc(answers[name]||'')}" placeholder="${placeholder}">`}</div>`;const s=(name,label,opts,full=false)=>`<div class="field ${full?'full':''}"><label>${label}</label><select id="${name}"><option value="">Select</option>${opts.map(o=>`<option ${answers[name]===o?'selected':''}>${o}</option>`).join('')}</select></div>`;
if(key==='age')return n('age','Age')+s('marital_status','Marital status',['Single','Married','Other'])+n('dependents','Number of dependents');
if(key==='income')return n('monthly_income','Monthly take-home income (₹)')+n('additional_income','Additional monthly income (₹)')+s('income_source','Primary income source',['Salary','Business','Freelance','Pension','Other'])+s('income_stability','Income stability',['Fixed','Variable','Seasonal','Uncertain']);
if(key==='expenses')return n('household','Household expenses (₹)')+n('housing','Rent/home expenses (₹)')+n('education','Education expenses (₹)')+n('lifestyle','Lifestyle expenses (₹)')+n('medical','Medical expenses (₹)')+n('other','Other regular commitments (₹)');
if(key==='assets')return n('savings','Savings account (₹)')+n('fd','FD/RD (₹)')+n('mutual_funds','Mutual funds (₹)')+n('stocks','Stocks (₹)')+n('gold','Gold (₹)')+n('real_estate','Real estate (₹)')+n('retirement','EPF/PPF/NPS (₹)');
if(key==='liabilities')return n('home_balance','Home loan balance (₹)')+n('home_emi','Home loan EMI (₹)')+n('car_balance','Car loan balance (₹)')+n('car_emi','Car loan EMI (₹)')+n('personal_balance','Personal loan balance (₹)')+n('personal_emi','Personal loan EMI (₹)')+n('credit_card_balance','Credit card outstanding (₹)')+n('credit_card_emi','Credit card payment (₹)')+n('other_balance','Other debt balance (₹)')+n('other_emi','Other EMI (₹)');
if(key==='emergency')return n('emergency_savings','Emergency savings (₹)')+s('health_insurance','Health insurance',['Yes','No'])+s('life_insurance','Life/term insurance',['Yes','No']);
if(key==='goals')return n('goals','',true,'textarea','Example: buy a home in 5 years, retire by 55, fund my child’s education');
if(key==='risk')return s('experience','Investment experience',['None','Some','Experienced'])+s('loss_reaction','If an investment fell 20%, you would',['Panic and sell','Wait and review','Invest more if fundamentals are sound'])+s('market_comfort','Comfort with market fluctuations',['Low','Medium','High'])+s('return_tradeoff','For higher potential returns, I accept',['Very little risk','Some volatility','High volatility']);
if(key==='flexibility')return s('job_security','Job/income security',['Low','Medium','High'])+s('income_change','Expected income change',['Decrease','Stay similar','Increase','Uncertain'])+n('large_expenses','Expected large expenses in 12–24 months (₹)')+n('family_responsibilities','Additional family responsibilities (₹)',false,'number','Monthly estimate');
return n('decision','',true,'textarea','Example: Should I buy a ₹1 crore house or continue renting?');}
 function fieldsForVoice(key){
   const n=(name,label,full=false,type='number',placeholder='')=>{const control=type==='textarea'?`<textarea id="${name}" ${requiredFor(name)?'required':''} placeholder="${placeholder}">${esc(answers[name]||'')}</textarea>`:`<input id="${name}" type="${type}" min="0" ${requiredFor(name)?'required':''} value="${esc(answers[name]||'')}" placeholder="${placeholder}">`;return `<div class="field ${full?'full':''}"><label>${label}${requiredFor(name)?' *':''}</label><div class="voice-input">${control}${voiceButton(name)}</div></div>`};
   const s=(name,label,opts,full=false)=>`<div class="field ${full?'full':''}"><label>${label}${requiredFor(name)?' *':''}</label><div class="voice-input"><select id="${name}" ${requiredFor(name)?'required':''}><option value="">Select</option>${opts.map(o=>`<option ${answers[name]===o?'selected':''}>${o}</option>`).join('')}</select>${voiceButton(name)}</div></div>`;
  if(key==='age')return n('age','Age')+s('marital_status','Marital status',['Single','Married','Other'])+n('dependents','Number of dependents');
  if(key==='income')return n('monthly_income','Monthly take-home income (INR)')+n('additional_income','Additional monthly income (INR)')+s('income_source','Primary income source',['Salary','Business','Freelance','Pension','Other'])+s('income_stability','Income stability',['Fixed','Variable','Seasonal','Uncertain']);
  if(key==='expenses')return n('household','Household expenses (INR)')+n('housing','Rent/home expenses (INR)')+n('education','Education expenses (INR)')+n('lifestyle','Lifestyle expenses (INR)')+n('medical','Medical expenses (INR)')+n('other','Other regular commitments (INR)');
  if(key==='assets')return n('savings','Savings account (INR)')+n('fd','FD/RD (INR)')+n('mutual_funds','Mutual funds (INR)')+n('stocks','Stocks (INR)')+n('gold','Gold (INR)')+n('real_estate','Real estate (INR)')+n('retirement','EPF/PPF/NPS (INR)');
   if(key==='liabilities')return s('debt_status','Any existing debt?',['Yes','No'])+n('home_balance','Home loan balance (INR)')+n('home_emi','Home loan EMI (INR)')+n('car_balance','Car loan balance (INR)')+n('car_emi','Car loan EMI (INR)')+n('personal_balance','Personal loan balance (INR)')+n('personal_emi','Personal loan EMI (INR)')+n('credit_card_balance','Credit card outstanding (INR)')+n('credit_card_emi','Credit card payment (INR)')+n('other_balance','Other debt balance (INR)')+n('other_emi','Other EMI (INR)');
  if(key==='emergency')return n('emergency_savings','Emergency savings (INR)')+s('health_insurance','Health insurance',['Yes','No'])+s('life_insurance','Life/term insurance',['Yes','No']);
  if(key==='goals')return n('goals','',true,'textarea','Speak or type your financial goals');
  if(key==='risk')return s('experience','Investment experience',['None','Some','Experienced'])+s('loss_reaction','If an investment fell 20%, you would',['Panic and sell','Wait and review','Invest more if fundamentals are sound'])+s('market_comfort','Comfort with market fluctuations',['Low','Medium','High'])+s('return_tradeoff','For higher potential returns, I accept',['Very little risk','Some volatility','High volatility']);
  if(key==='flexibility')return s('job_security','Job/income security',['Low','Medium','High'])+s('income_change','Expected income change',['Decrease','Stay similar','Increase','Uncertain'])+n('large_expenses','Expected large expenses in 12–24 months (INR)')+n('family_responsibilities','Additional family responsibilities (INR)',false,'number','Monthly estimate');
  return n('decision','',true,'textarea','Speak or type the decision you are considering');
 }
 function start(){step=0;render();speakCurrentQuestion()}
 function render(){if(step<0)return home();const [key,title]=Q[step],display=LANGS[lang][2];app.innerHTML=`<div class="body"><div class="topline"><span>Question ${step+1} of 10</span><span>${esc(LANGS[lang][1])} · ${esc(display)}</span></div><div class="progress"><div class="bar" style="width:${(step+1)*10}%"></div></div><div class="question"><span class="pill">${step===9?'Your decision':'Financial discovery'}</span><h2>${esc(title)}</h2><p class="question-sub">${step===9?'Now that we understand your situation, tell us what is on your mind.':LANGS[lang][2]}</p><div class="voice-toolbar"><button type="button" class="btn secondary" onclick="speakCurrentQuestion()">🔊 Read question aloud</button><span id="voice-status">Use the microphone beside any answer field to speak.</span></div><div class="fields">${fieldsForVoice(key)}</div></div><div id="err"></div><div class="actions"><button class="btn secondary" ${step===0?'disabled':''} onclick="back()">← Back</button><button class="btn" onclick="next()">${step===9?'Analyze my decision':'Continue →'}</button></div></div>`}
function save(){const ids=[...document.querySelectorAll('input,select,textarea')];ids.forEach(x=>answers[x.id]=x.value)}
function valid(){if(step===9&&!String(answers.decision||'').trim())return 'Please describe the decision you are considering.';return ''}
 function back(){save();step--;render();speakCurrentQuestion()}
 async function next(){save();const e=valid();if(e){document.getElementById('err').innerHTML=`<div class="error">${e}</div>`;return}if(step<9){step++;render();speakCurrentQuestion();return}app.innerHTML='<div class="loading"><div class="spinner"></div><h2>Building your decision map…</h2><p class="question-sub">Sarvam is preparing three consistent scenarios in your language.</p></div>';try{const res=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({language:lang,answers})});const data=await res.json();if(!res.ok)throw new Error(data.error||'Analysis failed');showResult(data)}catch(err){app.innerHTML=`<div class="body"><div class="error">${esc(err.message)}</div><div class="actions"><button class="btn secondary" onclick="step=9;render()">← Return to decision</button></div></div>`}}
function showResult(d){const p=d.financial_profile||{};const card=(s,i,cl)=>`<article class="card ${cl}"><h3>${['BEST CASE','AVERAGE CASE','WORST CASE'][i]}</h3><p><strong>${esc(s.description)}</strong></p><p>${esc(s.financial_impact)}</p><p><strong>Cash flow:</strong> ${esc(s.monthly_cash_flow_impact)}</p><ul><li><strong>Assumptions:</strong> ${s.assumptions.map(esc).join('; ')}</li><li><strong>Risks:</strong> ${s.risks.map(esc).join('; ')}</li></ul></article>`;app.innerHTML=`<div class="body"><span class="pill">Your decision map · ${esc(d.personality)}</span><h2 style="margin-top:14px">Financial health snapshot</h2><div class="snapshot">${[['Monthly income',money(p.monthly_income)],['Monthly savings',money(p.monthly_savings)],['EMI burden',money(p.monthly_emi)],['Emergency fund',`${money(p.emergency_fund)} (${p.emergency_fund_months} mo)`],['Savings ratio',`${p.savings_ratio}%`],['Debt-to-income',`${p.debt_to_income_ratio}%`],['Net worth',money(p.estimated_net_worth)],['Risk profile',p.risk_profile]].map(x=>`<div class="metric"><small>${x[0]}</small><strong>${esc(x[1])}</strong></div>`).join('')}</div><div class="decision"><small>DECISION UNDER REVIEW</small><div><strong>${esc(d.decision)}</strong></div></div><h2>Three possible outcomes</h2><div class="cards">${d.scenarios.map((s,i)=>card(s,i,['best','average','worst'][i])).join('')}</div><div class="insight"><strong>Final insight</strong><br>${esc(d.final_insight)}</div><p class="note">${esc(d.disclaimer||'')}</p><div class="actions"><button class="btn" onclick="step=-1;answers={};home()">Start a new assessment</button></div></div>`}
 function start(){stageIntro(0)}
 function valid(){const key=Q[step][0];const missing=(REQUIRED_FIELDS[key]||[]).filter(name=>!String(answers[name]??'').trim());if(missing.length)return 'Fill every field marked * before clearing this quest.';if(key==='liabilities'&&answers.debt_status==='Yes'){const debtNumbers=['home_balance','home_emi','car_balance','car_emi','personal_balance','personal_emi','credit_card_balance','credit_card_emi','other_balance','other_emi'];if(!debtNumbers.some(name=>Number(answers[name])>0))return 'You selected debt, so enter at least one balance or EMI.'}return ''}
 function back(){save();const previous=stageIndexForStep(step);step--;const nextStage=stageIndexForStep(step);if(nextStage!==previous)stageIntro(nextStage);else{render();speakCurrentQuestion()}}
 async function next(){save();const e=valid();if(e){document.getElementById('err').innerHTML=`<div class="error">${esc(e)}</div>`;return}if(step<9){const previous=stageIndexForStep(step);step++;const nextStage=stageIndexForStep(step);if(nextStage!==previous)stageIntro(nextStage);else{render();speakCurrentQuestion()}return}app.innerHTML='<div class="loading"><div class="spinner"></div><h2>Crafting your decision map…</h2><p class="question-sub">Your guide is smelting your numbers into three possible worlds.</p></div>';try{const res=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({language:lang,answers})});const data=await res.json();if(!res.ok)throw new Error(data.error||'Analysis failed');showResult(data)}catch(err){app.innerHTML=`<div class="body"><div class="error">${esc(err.message)}</div><div class="actions"><button class="btn secondary" onclick="step=9;render()">← Return to build plan</button></div></div>`}}
 const UI={
  English:{title:'Craft a smarter money decision.',lead:'Mine your financial resources, check your armor, and explore exactly three possible worlds before you build.',choose:'Choose your biome language',languageHint:'Your quest log and guide will stay in this language.',spawn:'Spawn your guide →',inventoryNote:'Your inventory stays in this session. Keep your diamonds safe: never enter passwords, card numbers, or account secrets.',questLog:'Quest log',buildPlan:'Build plan',quest:'Quest',ofTen:'of 10',readQuest:'🔊 Read quest aloud',voiceHint:'Tap the mic on any slot to speak your answer.',previous:'← Previous quest',nextQuest:'Next quest →',craftMap:'Craft my decision map',stageUnlocked:'Stage {n} unlocked',stageRule:'Clear both quests to unlock the next zone.',enter:'Enter',required:'Fill every field marked * before clearing this quest.',debtRequired:'You selected debt, so enter at least one balance or EMI.',loading:'Crafting your decision map…',loadingHint:'Your guide is smelting your numbers into three possible worlds.',questComplete:'Quest complete',inventory:'Player inventory snapshot',underReview:'BUILD UNDER REVIEW',worlds:'Three possible worlds',best:'BEST CASE',average:'AVERAGE CASE',worst:'WORST CASE',resource:'Resource flow:',assumptions:'World assumptions:',risks:'Mob risks:',verdict:"Guide's verdict",newQuest:'Start a new quest',changeLanguage:'Change language',riskConservative:'Conservative',riskModerate:'Moderate',riskAggressive:'Aggressive',speakAnswer:'Speak answer',unsupported:'Voice input is not supported. Try Chrome or Edge.',reading:'Reading the quest aloud…',listening:'Listening… speak your answer now.',ttsUnsupported:'Text-to-speech is not supported in this browser.',disclaimer:'This application provides AI-assisted financial decision support for educational and informational purposes. It does not guarantee investment returns and is not a substitute for advice from a qualified financial advisor. All projections are estimates based on the information and assumptions provided.',age:'Age',marital:'Marital status',dependents:'Number of dependents',monthlyIncome:'Monthly take-home income (INR)',additionalIncome:'Additional monthly income (INR)',incomeSource:'Primary income source',incomeStability:'Income stability',household:'Household expenses (INR)',housing:'Rent/home expenses (INR)',education:'Education expenses (INR)',lifestyle:'Lifestyle expenses (INR)',medical:'Medical expenses (INR)',other:'Other regular commitments (INR)',savings:'Savings account (INR)',fd:'FD/RD (INR)',mutualFunds:'Mutual funds (INR)',stocks:'Stocks (INR)',gold:'Gold (INR)',realEstate:'Real estate (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'Any existing debt?',homeBalance:'Home loan balance (INR)',homeEmi:'Home loan EMI (INR)',carBalance:'Car loan balance (INR)',carEmi:'Car loan EMI (INR)',personalBalance:'Personal loan balance (INR)',personalEmi:'Personal loan EMI (INR)',cardBalance:'Credit card outstanding (INR)',cardEmi:'Credit card payment (INR)',otherBalance:'Other debt balance (INR)',otherEmi:'Other EMI (INR)',emergencySavings:'Emergency savings (INR)',health:'Health insurance',life:'Life/term insurance',goals:'Financial goals',experience:'Investment experience',lossReaction:'If an investment fell 20%, you would',marketComfort:'Comfort with market fluctuations',returnTradeoff:'For higher potential returns, I accept',jobSecurity:'Job/income security',incomeChange:'Expected income change',largeExpenses:'Expected large expenses in 12–24 months (INR)',familyResponsibilities:'Additional family responsibilities (INR)',monthlyEstimate:'Monthly estimate',decisionPlaceholder:'Speak or type the decision you are considering'},
  Hindi:{title:'एक बेहतर वित्तीय फैसला तैयार करें।',lead:'अपने वित्तीय संसाधन जुटाइए, अपना कवच जांचिए और फैसला बनाने से पहले तीन संभावित दुनिया देखिए।',choose:'अपनी बायोम भाषा चुनें',languageHint:'आपका क्वेस्ट लॉग और गाइड इसी भाषा में रहेगा।',spawn:'अपने गाइड को स्पॉन करें →',inventoryNote:'आपकी जानकारी इसी सत्र में रहती है। अपने डायमंड सुरक्षित रखें: पासवर्ड, कार्ड नंबर या खाता जानकारी न लिखें।',questLog:'क्वेस्ट लॉग',buildPlan:'बिल्ड प्लान',quest:'क्वेस्ट',ofTen:'में से 10',readQuest:'🔊 क्वेस्ट सुनें',voiceHint:'किसी भी स्लॉट के माइक पर टैप करके अपना जवाब बोलें।',previous:'← पिछली क्वेस्ट',nextQuest:'अगली क्वेस्ट →',craftMap:'मेरा फैसला क्राफ्ट करें',stageUnlocked:'स्टेज {n} अनलॉक',stageRule:'अगला ज़ोन खोलने के लिए दोनों क्वेस्ट पूरी करें।',enter:'प्रवेश करें',required:'क्वेस्ट पूरा करने से पहले * वाले सभी फ़ील्ड भरें।',debtRequired:'आपने कर्ज चुना है, इसलिए कम से कम एक बैलेंस या EMI लिखें।',loading:'आपका फैसला क्राफ्ट हो रहा है…',loadingHint:'आपका गाइड आपके नंबरों से तीन संभावित दुनिया बना रहा है।',questComplete:'क्वेस्ट पूरी',inventory:'प्लेयर इन्वेंटरी स्नैपशॉट',underReview:'बिल्ड की समीक्षा',worlds:'तीन संभावित दुनिया',best:'सबसे अच्छा परिणाम',average:'औसत परिणाम',worst:'सबसे कठिन परिणाम',resource:'संसाधन प्रवाह:',assumptions:'दुनिया की धारणाएं:',risks:'मोब जोखिम:',verdict:'गाइड का निष्कर्ष',newQuest:'नई क्वेस्ट शुरू करें',changeLanguage:'Change language',riskConservative:'सावधान',riskModerate:'मध्यम',riskAggressive:'आक्रामक',speakAnswer:'जवाब बोलें',unsupported:'इस ब्राउज़र में वॉइस इनपुट उपलब्ध नहीं है। Chrome या Edge आज़माएं।',reading:'क्वेस्ट पढ़ी जा रही है…',listening:'सुन रहे हैं… अपना जवाब बोलें।',ttsUnsupported:'इस ब्राउज़र में टेक्स्ट-टू-स्पीच उपलब्ध नहीं है।',disclaimer:'यह ऐप शैक्षिक और जानकारी के उद्देश्य से AI-सहायता प्राप्त वित्तीय निर्णय समर्थन देता है। यह निवेश रिटर्न की गारंटी नहीं देता और योग्य वित्तीय सलाहकार की सलाह का विकल्प नहीं है। सभी अनुमान आपके दिए हुए डेटा और धारणाओं पर आधारित हैं।',age:'उम्र',marital:'वैवाहिक स्थिति',dependents:'आश्रितों की संख्या',monthlyIncome:'मासिक हाथ में आय (INR)',additionalIncome:'अतिरिक्त मासिक आय (INR)',incomeSource:'आय का मुख्य स्रोत',incomeStability:'आय की स्थिरता',household:'घरेलू खर्च (INR)',housing:'किराया/घर का खर्च (INR)',education:'शिक्षा खर्च (INR)',lifestyle:'जीवनशैली खर्च (INR)',medical:'चिकित्सा खर्च (INR)',other:'अन्य नियमित प्रतिबद्धताएं (INR)',savings:'बचत खाता (INR)',fd:'FD/RD (INR)',mutualFunds:'म्यूचुअल फंड (INR)',stocks:'शेयर (INR)',gold:'सोना (INR)',realEstate:'रियल एस्टेट (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'क्या कोई कर्ज है?',homeBalance:'होम लोन बैलेंस (INR)',homeEmi:'होम लोन EMI (INR)',carBalance:'कार लोन बैलेंस (INR)',carEmi:'कार लोन EMI (INR)',personalBalance:'पर्सनल लोन बैलेंस (INR)',personalEmi:'पर्सनल लोन EMI (INR)',cardBalance:'क्रेडिट कार्ड बकाया (INR)',cardEmi:'क्रेडिट कार्ड भुगतान (INR)',otherBalance:'अन्य कर्ज बैलेंस (INR)',otherEmi:'अन्य EMI (INR)',emergencySavings:'आपातकालीन बचत (INR)',health:'स्वास्थ्य बीमा',life:'जीवन/टर्म बीमा',goals:'वित्तीय लक्ष्य',experience:'निवेश अनुभव',lossReaction:'निवेश 20% गिर जाए तो आप',marketComfort:'बाजार के उतार-चढ़ाव में सहजता',returnTradeoff:'अधिक संभावित रिटर्न के लिए मैं स्वीकार करता हूं',jobSecurity:'नौकरी/आय की सुरक्षा',incomeChange:'अपेक्षित आय परिवर्तन',largeExpenses:'अगले 12–24 महीनों के बड़े खर्च (INR)',familyResponsibilities:'अतिरिक्त पारिवारिक जिम्मेदारियां (INR)',monthlyEstimate:'मासिक अनुमान',decisionPlaceholder:'जिस वित्तीय फैसले पर सोच रहे हैं, उसे बोलें या लिखें'},
  Bengali:{title:'আরও ভালো আর্থিক সিদ্ধান্ত তৈরি করুন।',lead:'আপনার আর্থিক সম্পদ সংগ্রহ করুন, সুরক্ষা পরীক্ষা করুন এবং সিদ্ধান্তের আগে তিনটি সম্ভাব্য জগত দেখুন।',choose:'আপনার বায়োম ভাষা বেছে নিন',languageHint:'আপনার কোয়েস্ট লগ ও গাইড এই ভাষাতেই থাকবে।',spawn:'আপনার গাইডকে স্পন করুন →',inventoryNote:'আপনার তথ্য এই সেশনেই থাকে। ডায়মন্ড সুরক্ষিত রাখুন: পাসওয়ার্ড, কার্ড নম্বর বা অ্যাকাউন্ট তথ্য লিখবেন না।',questLog:'কোয়েস্ট লগ',buildPlan:'বিল্ড প্ল্যান',quest:'কোয়েস্ট',ofTen:'এর মধ্যে 10',readQuest:'🔊 কোয়েস্ট শুনুন',voiceHint:'যেকোনো স্লটের মাইকে ট্যাপ করে উত্তর বলুন।',previous:'← আগের কোয়েস্ট',nextQuest:'পরের কোয়েস্ট →',craftMap:'আমার সিদ্ধান্ত ক্রাফট করুন',stageUnlocked:'স্টেজ {n} আনলক হয়েছে',stageRule:'পরের জোন আনলক করতে দুটি কোয়েস্ট শেষ করুন।',enter:'প্রবেশ করুন',required:'কোয়েস্ট শেষ করার আগে * চিহ্নিত সব ঘর পূরণ করুন।',debtRequired:'আপনি ঋণ বেছে নিয়েছেন, তাই অন্তত একটি ব্যালান্স বা EMI লিখুন।',loading:'আপনার সিদ্ধান্ত ক্রাফট হচ্ছে…',loadingHint:'আপনার গাইড সংখ্যাগুলো দিয়ে তিনটি সম্ভাব্য জগত তৈরি করছে।',questComplete:'কোয়েস্ট সম্পূর্ণ',inventory:'প্লেয়ার ইনভেন্টরি স্ন্যাপশট',underReview:'বিল্ড পর্যালোচনা',worlds:'তিনটি সম্ভাব্য জগত',best:'সেরা ফলাফল',average:'গড় ফলাফল',worst:'সবচেয়ে কঠিন ফলাফল',resource:'রিসোর্স প্রবাহ:',assumptions:'জগতের অনুমান:',risks:'মব ঝুঁকি:',verdict:'গাইডের সিদ্ধান্ত',newQuest:'নতুন কোয়েস্ট শুরু করুন',changeLanguage:'Change language',riskConservative:'রক্ষণশীল',riskModerate:'মাঝারি',riskAggressive:'আক্রমণাত্মক',speakAnswer:'উত্তর বলুন',unsupported:'এই ব্রাউজারে ভয়েস ইনপুট নেই। Chrome বা Edge চেষ্টা করুন।',reading:'কোয়েস্ট পড়া হচ্ছে…',listening:'শুনছি… আপনার উত্তর বলুন।',ttsUnsupported:'এই ব্রাউজারে টেক্সট-টু-স্পিচ নেই।',disclaimer:'এই অ্যাপ শিক্ষামূলক ও তথ্যভিত্তিক উদ্দেশ্যে AI-সহায়িত আর্থিক সিদ্ধান্ত সহায়তা দেয়। এটি বিনিয়োগের রিটার্নের গ্যারান্টি নয় এবং যোগ্য আর্থিক পরামর্শদাতার বিকল্প নয়। সব অনুমান আপনার দেওয়া তথ্য ও ধারণার ভিত্তিতে তৈরি।',age:'বয়স',marital:'বৈবাহিক অবস্থা',dependents:'নির্ভরশীলের সংখ্যা',monthlyIncome:'মাসিক হাতে পাওয়া আয় (INR)',additionalIncome:'অতিরিক্ত মাসিক আয় (INR)',incomeSource:'আয়ের প্রধান উৎস',incomeStability:'আয়ের স্থায়িত্ব',household:'গৃহস্থালি খরচ (INR)',housing:'ভাড়া/বাড়ির খরচ (INR)',education:'শিক্ষা খরচ (INR)',lifestyle:'জীবনযাত্রার খরচ (INR)',medical:'চিকিৎসা খরচ (INR)',other:'অন্যান্য নিয়মিত দায় (INR)',savings:'সঞ্চয় অ্যাকাউন্ট (INR)',fd:'FD/RD (INR)',mutualFunds:'মিউচুয়াল ফান্ড (INR)',stocks:'শেয়ার (INR)',gold:'সোনা (INR)',realEstate:'রিয়েল এস্টেট (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'কোনও ঋণ আছে?',homeBalance:'হোম লোন ব্যালান্স (INR)',homeEmi:'হোম লোন EMI (INR)',carBalance:'কার লোন ব্যালান্স (INR)',carEmi:'কার লোন EMI (INR)',personalBalance:'পার্সোনাল লোন ব্যালান্স (INR)',personalEmi:'পার্সোনাল লোন EMI (INR)',cardBalance:'ক্রেডিট কার্ড বকেয়া (INR)',cardEmi:'ক্রেডিট কার্ড পেমেন্ট (INR)',otherBalance:'অন্যান্য ঋণ ব্যালান্স (INR)',otherEmi:'অন্যান্য EMI (INR)',emergencySavings:'জরুরি সঞ্চয় (INR)',health:'স্বাস্থ্য বীমা',life:'জীবন/টার্ম বীমা',goals:'আর্থিক লক্ষ্য',experience:'বিনিয়োগের অভিজ্ঞতা',lossReaction:'বিনিয়োগ 20% কমলে আপনি',marketComfort:'বাজারের ওঠানামায় স্বাচ্ছন্দ্য',returnTradeoff:'বেশি সম্ভাব্য রিটার্নের জন্য আমি মেনে নিই',jobSecurity:'চাকরি/আয়ের নিরাপত্তা',incomeChange:'প্রত্যাশিত আয় পরিবর্তন',largeExpenses:'পরের 12–24 মাসের বড় খরচ (INR)',familyResponsibilities:'অতিরিক্ত পারিবারিক দায় (INR)',monthlyEstimate:'মাসিক অনুমান',decisionPlaceholder:'আপনি যে আর্থিক সিদ্ধান্ত ভাবছেন তা বলুন বা লিখুন'},
  Tamil:{title:'சிறந்த நிதி முடிவை உருவாக்குங்கள்.',lead:'உங்கள் நிதி வளங்களை சேகரித்து, பாதுகாப்பை சரிபார்த்து, முடிவு எடுப்பதற்கு முன் மூன்று சாத்தியமான உலகங்களை பாருங்கள்.',choose:'உங்கள் பயோம் மொழியை தேர்வு செய்யுங்கள்',languageHint:'உங்கள் குவெஸ்ட் பதிவு மற்றும் வழிகாட்டி இந்த மொழியிலேயே இருக்கும்.',spawn:'உங்கள் வழிகாட்டியை ஸ்பான் செய்யுங்கள் →',inventoryNote:'உங்கள் தகவல் இந்த அமர்வில் மட்டுமே இருக்கும். வைரங்களை பாதுகாப்பாக வைத்திருங்கள்: கடவுச்சொல், கார்டு எண் அல்லது கணக்கு தகவலை எழுதாதீர்கள்.',questLog:'குவெஸ்ட் பதிவு',buildPlan:'பில்ட் திட்டம்',quest:'குவெஸ்ட்',ofTen:'10ல்',readQuest:'🔊 குவெஸ்டை கேளுங்கள்',voiceHint:'எந்த பதில் ஸ்லாட்டின் மைக்கையும் தட்டி பேசுங்கள்.',previous:'← முந்தைய குவெஸ்ட்',nextQuest:'அடுத்த குவெஸ்ட் →',craftMap:'என் முடிவு வரைபடத்தை உருவாக்கு',stageUnlocked:'ஸ்டேஜ் {n} திறக்கப்பட்டது',stageRule:'அடுத்த மண்டலத்தை திறக்க இரண்டு குவெஸ்ட்களையும் முடிக்கவும்.',enter:'உள்ளே செல்லுங்கள்',required:'குவெஸ்டை முடிக்க * குறியிட்ட எல்லா புலங்களையும் நிரப்புங்கள்.',debtRequired:'கடன் உள்ளது என்று தேர்ந்தெடுத்துள்ளீர்கள்; குறைந்தது ஒரு பேலன்ஸ் அல்லது EMI எழுதுங்கள்.',loading:'உங்கள் முடிவு உருவாகிறது…',loadingHint:'உங்கள் வழிகாட்டி எண்களை வைத்து மூன்று சாத்தியமான உலகங்களை உருவாக்குகிறார்.',questComplete:'குவெஸ்ட் முடிந்தது',inventory:'பிளேயர் இன்வென்டரி சுருக்கம்',underReview:'பில்ட் பரிசீலனையில்',worlds:'மூன்று சாத்தியமான உலகங்கள்',best:'சிறந்த முடிவு',average:'சராசரி முடிவு',worst:'கடினமான முடிவு',resource:'வள ஓட்டம்:',assumptions:'உலகக் கருதுகோள்கள்:',risks:'மாப் அபாயங்கள்:',verdict:'வழிகாட்டியின் முடிவு',newQuest:'புதிய குவெஸ்ட் தொடங்குங்கள்',changeLanguage:'Change language',riskConservative:'எச்சரிக்கை',riskModerate:'மிதமான',riskAggressive:'தீவிர',speakAnswer:'பதிலை பேசுங்கள்',unsupported:'இந்த உலாவியில் குரல் உள்ளீடு இல்லை. Chrome அல்லது Edge முயற்சிக்கவும்.',reading:'குவெஸ்ட் வாசிக்கப்படுகிறது…',listening:'கேட்கிறோம்… உங்கள் பதிலை பேசுங்கள்.',ttsUnsupported:'இந்த உலாவியில் உரை-குரல் வசதி இல்லை.',disclaimer:'இந்த பயன்பாடு கல்வி மற்றும் தகவல் நோக்கங்களுக்காக AI உதவியுடன் நிதி முடிவு ஆதரவை வழங்குகிறது. இது முதலீட்டு வருமானத்திற்கு உத்தரவாதம் அளிக்காது; தகுதியான நிதி ஆலோசகரின் ஆலோசனைக்கு மாற்றாகாது. அனைத்து கணிப்புகளும் நீங்கள் வழங்கிய தகவல் மற்றும் கருதுகோள்களின் அடிப்படையிலானவை.',age:'வயது',marital:'திருமண நிலை',dependents:'சார்ந்திருப்போர் எண்ணிக்கை',monthlyIncome:'மாத கைக்கு வரும் வருமானம் (INR)',additionalIncome:'கூடுதல் மாத வருமானம் (INR)',incomeSource:'முதன்மை வருமான மூலம்',incomeStability:'வருமான நிலைத்தன்மை',household:'குடும்ப செலவுகள் (INR)',housing:'வாடகை/வீட்டு செலவு (INR)',education:'கல்வி செலவு (INR)',lifestyle:'வாழ்க்கை முறை செலவு (INR)',medical:'மருத்துவ செலவு (INR)',other:'மற்ற வழக்கமான பொறுப்புகள் (INR)',savings:'சேமிப்பு கணக்கு (INR)',fd:'FD/RD (INR)',mutualFunds:'மியூச்சுவல் ஃபண்டுகள் (INR)',stocks:'பங்குகள் (INR)',gold:'தங்கம் (INR)',realEstate:'ரியல் எஸ்டேட் (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'ஏதேனும் கடன் உள்ளதா?',homeBalance:'வீட்டு கடன் பேலன்ஸ் (INR)',homeEmi:'வீட்டு கடன் EMI (INR)',carBalance:'கார் கடன் பேலன்ஸ் (INR)',carEmi:'கார் கடன் EMI (INR)',personalBalance:'தனிநபர் கடன் பேலன்ஸ் (INR)',personalEmi:'தனிநபர் கடன் EMI (INR)',cardBalance:'கிரெடிட் கார்டு பாக்கி (INR)',cardEmi:'கிரெடிட் கார்டு கட்டணம் (INR)',otherBalance:'மற்ற கடன் பேலன்ஸ் (INR)',otherEmi:'மற்ற EMI (INR)',emergencySavings:'அவசர சேமிப்பு (INR)',health:'மருத்துவ காப்பீடு',life:'ஆயுள்/டெர்ம் காப்பீடு',goals:'நிதி இலக்குகள்',experience:'முதலீட்டு அனுபவம்',lossReaction:'முதலீடு 20% குறைந்தால் நீங்கள்',marketComfort:'சந்தை ஏற்ற இறக்கத்தில் வசதி',returnTradeoff:'அதிக வருமான வாய்ப்புக்காக நான் ஏற்றுக்கொள்வது',jobSecurity:'வேலை/வருமான பாதுகாப்பு',incomeChange:'எதிர்பார்க்கப்படும் வருமான மாற்றம்',largeExpenses:'அடுத்த 12–24 மாதங்களின் பெரிய செலவுகள் (INR)',familyResponsibilities:'கூடுதல் குடும்ப பொறுப்புகள் (INR)',monthlyEstimate:'மாதாந்திர மதிப்பீடு',decisionPlaceholder:'நீங்கள் யோசிக்கும் நிதி முடிவை பேசுங்கள் அல்லது எழுதுங்கள்'},
  Telugu:{title:'మెరుగైన ఆర్థిక నిర్ణయాన్ని రూపొందించండి.',lead:'మీ ఆర్థిక వనరులను సేకరించి, మీ కవచాన్ని తనిఖీ చేసి, నిర్మించడానికి ముందు మూడు అవకాశాలను చూడండి.',choose:'మీ బయోమ్ భాషను ఎంచుకోండి',languageHint:'మీ క్వెస్ట్ లాగ్ మరియు గైడ్ ఈ భాషలోనే ఉంటాయి.',spawn:'మీ గైడ్‌ను స్పాన్ చేయండి →',inventoryNote:'మీ సమాచారం ఈ సెషన్‌లోనే ఉంటుంది. మీ డైమండ్లను కాపాడండి: పాస్‌వర్డ్‌లు, కార్డ్ నంబర్లు లేదా ఖాతా వివరాలు ఇవ్వకండి.',questLog:'క్వెస్ట్ లాగ్',buildPlan:'బిల్డ్ ప్లాన్',quest:'క్వెస్ట్',ofTen:'10లో',readQuest:'🔊 క్వెస్ట్ వినండి',voiceHint:'ఏదైనా జవాబు స్లాట్‌లోని మైక్‌ను నొక్కి మాట్లాడండి.',previous:'← మునుపటి క్వెస్ట్',nextQuest:'తదుపరి క్వెస్ట్ →',craftMap:'నా నిర్ణయ మ్యాప్‌ను రూపొందించు',stageUnlocked:'స్టేజ్ {n} అన్‌లాక్ అయింది',stageRule:'తదుపరి జోన్‌ను తెరవడానికి రెండు క్వెస్ట్‌లను పూర్తి చేయండి.',enter:'ప్రవేశించండి',required:'క్వెస్ట్ పూర్తి చేయడానికి * ఉన్న అన్ని ఫీల్డ్‌లను నింపండి.',debtRequired:'మీరు అప్పు ఉందని ఎంచుకున్నారు; కనీసం ఒక బ్యాలెన్స్ లేదా EMI ఇవ్వండి.',loading:'మీ నిర్ణయ మ్యాప్ తయారవుతోంది…',loadingHint:'మీ గైడ్ మీ సంఖ్యలతో మూడు అవకాశాలను రూపొందిస్తున్నారు.',questComplete:'క్వెస్ట్ పూర్తయింది',inventory:'ప్లేయర్ ఇన్వెంటరీ స్నాప్‌షాట్',underReview:'బిల్డ్ పరిశీలనలో',worlds:'మూడు సాధ్యమైన ప్రపంచాలు',best:'ఉత్తమ ఫలితం',average:'సగటు ఫలితం',worst:'కఠినమైన ఫలితం',resource:'వనరుల ప్రవాహం:',assumptions:'ప్రపంచ అంచనాలు:',risks:'మాబ్ ప్రమాదాలు:',verdict:'గైడ్ నిర్ణయం',newQuest:'కొత్త క్వెస్ట్ ప్రారంభించండి',changeLanguage:'Change language',riskConservative:'జాగ్రత్త',riskModerate:'మధ్యస్థ',riskAggressive:'దూకుడు',speakAnswer:'జవాబు మాట్లాడండి',unsupported:'ఈ బ్రౌజర్‌లో వాయిస్ ఇన్‌పుట్ లేదు. Chrome లేదా Edge ప్రయత్నించండి.',reading:'క్వెస్ట్ చదువుతోంది…',listening:'వింటున్నాం… మీ జవాబు చెప్పండి.',ttsUnsupported:'ఈ బ్రౌజర్‌లో టెక్స్ట్-టు-స్పీచ్ లేదు.',disclaimer:'ఈ అప్లికేషన్ విద్యా మరియు సమాచార ప్రయోజనాల కోసం AI సహాయంతో ఆర్థిక నిర్ణయ మద్దతు అందిస్తుంది. ఇది పెట్టుబడి రాబడికి హామీ ఇవ్వదు మరియు అర్హత కలిగిన ఆర్థిక సలహాదారు సలహాకు ప్రత్యామ్నాయం కాదు. అన్ని అంచనాలు మీరు ఇచ్చిన సమాచారం మరియు ఊహల ఆధారంగా ఉంటాయి.',age:'వయస్సు',marital:'వైవాహిక స్థితి',dependents:'ఆధారపడిన వారి సంఖ్య',monthlyIncome:'నెలవారీ చేతికి వచ్చే ఆదాయం (INR)',additionalIncome:'అదనపు నెలవారీ ఆదాయం (INR)',incomeSource:'ప్రధాన ఆదాయ వనరు',incomeStability:'ఆదాయ స్థిరత్వం',household:'ఇంటి ఖర్చులు (INR)',housing:'అద్దె/ఇంటి ఖర్చు (INR)',education:'విద్యా ఖర్చు (INR)',lifestyle:'జీవనశైలి ఖర్చు (INR)',medical:'వైద్య ఖర్చు (INR)',other:'ఇతర సాధారణ బాధ్యతలు (INR)',savings:'సేవింగ్స్ ఖాతా (INR)',fd:'FD/RD (INR)',mutualFunds:'మ్యూచువల్ ఫండ్లు (INR)',stocks:'షేర్లు (INR)',gold:'బంగారం (INR)',realEstate:'రియల్ ఎస్టేట్ (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'ఏదైనా అప్పు ఉందా?',homeBalance:'హోమ్ లోన్ బ్యాలెన్స్ (INR)',homeEmi:'హోమ్ లోన్ EMI (INR)',carBalance:'కార్ లోన్ బ్యాలెన్స్ (INR)',carEmi:'కార్ లోన్ EMI (INR)',personalBalance:'పర్సనల్ లోన్ బ్యాలెన్స్ (INR)',personalEmi:'పర్సనల్ లోన్ EMI (INR)',cardBalance:'క్రెడిట్ కార్డ్ బకాయి (INR)',cardEmi:'క్రెడిట్ కార్డ్ చెల్లింపు (INR)',otherBalance:'ఇతర అప్పు బ్యాలెన్స్ (INR)',otherEmi:'ఇతర EMI (INR)',emergencySavings:'అత్యవసర పొదుపు (INR)',health:'ఆరోగ్య బీమా',life:'జీవిత/టర్మ్ బీమా',goals:'ఆర్థిక లక్ష్యాలు',experience:'పెట్టుబడి అనుభవం',lossReaction:'పెట్టుబడి 20% పడిపోతే మీరు',marketComfort:'మార్కెట్ మార్పుల్లో సౌకర్యం',returnTradeoff:'ఎక్కువ రాబడి కోసం నేను అంగీకరించేది',jobSecurity:'ఉద్యోగం/ఆదాయ భద్రత',incomeChange:'అంచనా ఆదాయ మార్పు',largeExpenses:'తదుపరి 12–24 నెలల పెద్ద ఖర్చులు (INR)',familyResponsibilities:'అదనపు కుటుంబ బాధ్యతలు (INR)',monthlyEstimate:'నెలవారీ అంచనా',decisionPlaceholder:'మీరు ఆలోచిస్తున్న ఆర్థిక నిర్ణయాన్ని మాట్లాడండి లేదా టైప్ చేయండి'},
  Kannada:{title:'ಉತ್ತಮ ಹಣಕಾಸಿನ ನಿರ್ಧಾರವನ್ನು ರೂಪಿಸಿ.',lead:'ನಿಮ್ಮ ಹಣಕಾಸಿನ ಸಂಪನ್ಮೂಲಗಳನ್ನು ಸಂಗ್ರಹಿಸಿ, ನಿಮ್ಮ ಕವಚವನ್ನು ಪರಿಶೀಲಿಸಿ ಮತ್ತು ನಿರ್ಮಿಸುವ ಮೊದಲು ಮೂರು ಸಾಧ್ಯತೆಗಳನ್ನು ನೋಡಿ.',choose:'ನಿಮ್ಮ ಬಯೋಮ್ ಭಾಷೆಯನ್ನು ಆರಿಸಿ',languageHint:'ನಿಮ್ಮ ಕ್ವೆಸ್ಟ್ ಲಾಗ್ ಮತ್ತು ಮಾರ್ಗದರ್ಶಿ ಇದೇ ಭಾಷೆಯಲ್ಲಿ ಇರುತ್ತವೆ.',spawn:'ನಿಮ್ಮ ಮಾರ್ಗದರ್ಶಿಯನ್ನು ಸ್ಪಾನ್ ಮಾಡಿ →',inventoryNote:'ನಿಮ್ಮ ಮಾಹಿತಿ ಈ ಸೆಷನ್‌ನಲ್ಲೇ ಇರುತ್ತದೆ. ನಿಮ್ಮ ಡೈಮಂಡ್‌ಗಳನ್ನು ಕಾಪಾಡಿ: ಪಾಸ್‌ವರ್ಡ್, ಕಾರ್ಡ್ ಸಂಖ್ಯೆ ಅಥವಾ ಖಾತೆ ಮಾಹಿತಿಯನ್ನು ನೀಡಬೇಡಿ.',questLog:'ಕ್ವೆಸ್ಟ್ ಲಾಗ್',buildPlan:'ಬಿಲ್ಡ್ ಪ್ಲಾನ್',quest:'ಕ್ವೆಸ್ಟ್',ofTen:'10ರಲ್ಲಿ',readQuest:'🔊 ಕ್ವೆಸ್ಟ್ ಕೇಳಿ',voiceHint:'ಯಾವುದೇ ಉತ್ತರ ಸ್ಲಾಟ್‌ನ ಮೈಕ್ ಒತ್ತಿ ಮಾತನಾಡಿ.',previous:'← ಹಿಂದಿನ ಕ್ವೆಸ್ಟ್',nextQuest:'ಮುಂದಿನ ಕ್ವೆಸ್ಟ್ →',craftMap:'ನನ್ನ ನಿರ್ಧಾರ ನಕ್ಷೆ ರೂಪಿಸಿ',stageUnlocked:'ಸ್ಟೇಜ್ {n} ಅನ್ಲಾಕ್ ಆಗಿದೆ',stageRule:'ಮುಂದಿನ ವಲಯವನ್ನು ತೆರೆಯಲು ಎರಡೂ ಕ್ವೆಸ್ಟ್‌ಗಳನ್ನು ಪೂರ್ಣಗೊಳಿಸಿ.',enter:'ಪ್ರವೇಶಿಸಿ',required:'ಕ್ವೆಸ್ಟ್ ಪೂರ್ಣಗೊಳಿಸುವ ಮೊದಲು * ಗುರುತಿಸಿರುವ ಎಲ್ಲಾ ಕ್ಷೇತ್ರಗಳನ್ನು ತುಂಬಿ.',debtRequired:'ನೀವು ಸಾಲವಿದೆ ಎಂದು ಆರಿಸಿದ್ದೀರಿ; ಕನಿಷ್ಠ ಒಂದು ಬ್ಯಾಲೆನ್ಸ್ ಅಥವಾ EMI ನಮೂದಿಸಿ.',loading:'ನಿಮ್ಮ ನಿರ್ಧಾರ ನಕ್ಷೆ ರೂಪಗೊಳ್ಳುತ್ತಿದೆ…',loadingHint:'ನಿಮ್ಮ ಮಾರ್ಗದರ್ಶಿ ನಿಮ್ಮ ಸಂಖ್ಯೆಗಳೊಂದಿಗೆ ಮೂರು ಸಾಧ್ಯತೆಗಳನ್ನು ರೂಪಿಸುತ್ತಿದ್ದಾರೆ.',questComplete:'ಕ್ವೆಸ್ಟ್ ಪೂರ್ಣಗೊಂಡಿದೆ',inventory:'ಪ್ಲೇಯರ್ ಇನ್ವೆಂಟರಿ ಸ್ನ್ಯಾಪ್‌ಶಾಟ್',underReview:'ಬಿಲ್ಡ್ ಪರಿಶೀಲನೆಯಲ್ಲಿ',worlds:'ಮೂರು ಸಾಧ್ಯತೆಯ ಜಗತ್ತುಗಳು',best:'ಅತ್ಯುತ್ತಮ ಫಲಿತಾಂಶ',average:'ಸರಾಸರಿ ಫಲಿತಾಂಶ',worst:'ಕಠಿಣ ಫಲಿತಾಂಶ',resource:'ಸಂಪನ್ಮೂಲ ಹರಿವು:',assumptions:'ಜಗತ್ತಿನ ಊಹೆಗಳು:',risks:'ಮಾಬ್ ಅಪಾಯಗಳು:',verdict:'ಮಾರ್ಗದರ್ಶಿಯ ತೀರ್ಮಾನ',newQuest:'ಹೊಸ ಕ್ವೆಸ್ಟ್ ಪ್ರಾರಂಭಿಸಿ',changeLanguage:'Change language',riskConservative:'ಸಂಯಮಿತ',riskModerate:'ಮಧ್ಯಮ',riskAggressive:'ಆಕ್ರಮಣಕಾರಿ',speakAnswer:'ಉತ್ತರ ಮಾತನಾಡಿ',unsupported:'ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಧ್ವನಿ ಇನ್‌ಪುಟ್ ಇಲ್ಲ. Chrome ಅಥವಾ Edge ಪ್ರಯತ್ನಿಸಿ.',reading:'ಕ್ವೆಸ್ಟ್ ಓದಲಾಗುತ್ತಿದೆ…',listening:'ಕೇಳುತ್ತಿದ್ದೇವೆ… ನಿಮ್ಮ ಉತ್ತರವನ್ನು ಮಾತನಾಡಿ.',ttsUnsupported:'ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಪಠ್ಯದಿಂದ ಧ್ವನಿ ಸೌಲಭ್ಯ ಇಲ್ಲ.',disclaimer:'ಈ ಅಪ್ಲಿಕೇಶನ್ ಶೈಕ್ಷಣಿಕ ಮತ್ತು ಮಾಹಿತಿ ಉದ್ದೇಶಗಳಿಗಾಗಿ AI ಸಹಾಯದ ಹಣಕಾಸು ನಿರ್ಧಾರ ಬೆಂಬಲವನ್ನು ನೀಡುತ್ತದೆ. ಇದು ಹೂಡಿಕೆ ಆದಾಯವನ್ನು ಖಾತರಿಪಡಿಸುವುದಿಲ್ಲ ಮತ್ತು ಅರ್ಹ ಹಣಕಾಸು ಸಲಹೆಗಾರರ ಸಲಹೆಗೆ ಪರ್ಯಾಯವಲ್ಲ. ಎಲ್ಲಾ ಅಂದಾಜುಗಳು ನೀವು ನೀಡಿದ ಮಾಹಿತಿ ಮತ್ತು ಊಹೆಗಳ ಆಧಾರಿತವಾಗಿವೆ.',age:'ವಯಸ್ಸು',marital:'ವೈವಾಹಿಕ ಸ್ಥಿತಿ',dependents:'ಅವಲಂಬಿತರ ಸಂಖ್ಯೆ',monthlyIncome:'ಮಾಸಿಕ ಕೈಗೆಟುಕುವ ಆದಾಯ (INR)',additionalIncome:'ಹೆಚ್ಚುವರಿ ಮಾಸಿಕ ಆದಾಯ (INR)',incomeSource:'ಮುಖ್ಯ ಆದಾಯ ಮೂಲ',incomeStability:'ಆದಾಯದ ಸ್ಥಿರತೆ',household:'ಮನೆಯ ಖರ್ಚು (INR)',housing:'ಬಾಡಿಗೆ/ಮನೆ ಖರ್ಚು (INR)',education:'ಶಿಕ್ಷಣ ಖರ್ಚು (INR)',lifestyle:'ಜೀವನಶೈಲಿ ಖರ್ಚು (INR)',medical:'ವೈದ್ಯಕೀಯ ಖರ್ಚು (INR)',other:'ಇತರ ನಿಯಮಿತ ಬದ್ಧತೆಗಳು (INR)',savings:'ಉಳಿತಾಯ ಖಾತೆ (INR)',fd:'FD/RD (INR)',mutualFunds:'ಮ್ಯೂಚುವಲ್ ಫಂಡ್‌ಗಳು (INR)',stocks:'ಷೇರುಗಳು (INR)',gold:'ಚಿನ್ನ (INR)',realEstate:'ರಿಯಲ್ ಎಸ್ಟೇಟ್ (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'ಯಾವುದೇ ಸಾಲವಿದೆಯೇ?',homeBalance:'ಮನೆ ಸಾಲದ ಬಾಕಿ (INR)',homeEmi:'ಮನೆ ಸಾಲದ EMI (INR)',carBalance:'ಕಾರು ಸಾಲದ ಬಾಕಿ (INR)',carEmi:'ಕಾರು ಸಾಲದ EMI (INR)',personalBalance:'ವೈಯಕ್ತಿಕ ಸಾಲದ ಬಾಕಿ (INR)',personalEmi:'ವೈಯಕ್ತಿಕ ಸಾಲದ EMI (INR)',cardBalance:'ಕ್ರೆಡಿಟ್ ಕಾರ್ಡ್ ಬಾಕಿ (INR)',cardEmi:'ಕ್ರೆಡಿಟ್ ಕಾರ್ಡ್ ಪಾವತಿ (INR)',otherBalance:'ಇತರ ಸಾಲದ ಬಾಕಿ (INR)',otherEmi:'ಇತರ EMI (INR)',emergencySavings:'ತುರ್ತು ಉಳಿತಾಯ (INR)',health:'ಆರೋಗ್ಯ ವಿಮೆ',life:'ಜೀವನ/ಟರ್ಮ್ ವಿಮೆ',goals:'ಹಣಕಾಸಿನ ಗುರಿಗಳು',experience:'ಹೂಡಿಕೆ ಅನುಭವ',lossReaction:'ಹೂಡಿಕೆ 20% ಇಳಿದರೆ ನೀವು',marketComfort:'ಮಾರುಕಟ್ಟೆಯ ಏರಿಳಿತದಲ್ಲಿ ಆರಾಮ',returnTradeoff:'ಹೆಚ್ಚಿನ ಆದಾಯಕ್ಕಾಗಿ ನಾನು ಒಪ್ಪಿಕೊಳ್ಳುವುದು',jobSecurity:'ಉದ್ಯೋಗ/ಆದಾಯ ಭದ್ರತೆ',incomeChange:'ನಿರೀಕ್ಷಿತ ಆದಾಯ ಬದಲಾವಣೆ',largeExpenses:'ಮುಂದಿನ 12–24 ತಿಂಗಳ ದೊಡ್ಡ ಖರ್ಚುಗಳು (INR)',familyResponsibilities:'ಹೆಚ್ಚುವರಿ ಕುಟುಂಬ ಜವಾಬ್ದಾರಿಗಳು (INR)',monthlyEstimate:'ಮಾಸಿಕ ಅಂದಾಜು',decisionPlaceholder:'ನೀವು ಯೋಚಿಸುತ್ತಿರುವ ಹಣಕಾಸಿನ ನಿರ್ಧಾರವನ್ನು ಮಾತನಾಡಿ ಅಥವಾ ಟೈಪ್ ಮಾಡಿ'},
  Malayalam:{title:'മികച്ച സാമ്പത്തിക തീരുമാനം തയ്യാറാക്കാം.',lead:'നിങ്ങളുടെ സാമ്പത്തിക വിഭവങ്ങൾ ശേഖരിച്ച്, സുരക്ഷ പരിശോധിച്ച്, തീരുമാനത്തിന് മുമ്പ് മൂന്ന് സാധ്യതകൾ കാണാം.',choose:'നിങ്ങളുടെ ബയോം ഭാഷ തിരഞ്ഞെടുക്കുക',languageHint:'നിങ്ങളുടെ ക്വസ്റ്റ് ലോഗും ഗൈഡും ഈ ഭാഷയിൽ തന്നെ തുടരും.',spawn:'നിങ്ങളുടെ ഗൈഡിനെ സ്പോൺ ചെയ്യുക →',inventoryNote:'നിങ്ങളുടെ വിവരം ഈ സെഷനിൽ മാത്രം നിലനിൽക്കും. ഡയമണ്ടുകൾ സുരക്ഷിതമാക്കുക: പാസ്‌വേഡ്, കാർഡ് നമ്പർ, അക്കൗണ്ട് വിവരങ്ങൾ നൽകരുത്.',questLog:'ക്വസ്റ്റ് ലോഗ്',buildPlan:'ബിൽഡ് പ്ലാൻ',quest:'ക്വസ്റ്റ്',ofTen:'10ൽ',readQuest:'🔊 ക്വസ്റ്റ് കേൾക്കുക',voiceHint:'ഏത് ഉത്തര സ്ലോട്ടിലെയും മൈക്ക് അമർത്തി സംസാരിക്കുക.',previous:'← മുൻ ക്വസ്റ്റ്',nextQuest:'അടുത്ത ക്വസ്റ്റ് →',craftMap:'എന്റെ തീരുമാന മാപ്പ് തയ്യാറാക്കുക',stageUnlocked:'സ്റ്റേജ് {n} അൺലോക്ക് ചെയ്തു',stageRule:'അടുത്ത മേഖല തുറക്കാൻ രണ്ട് ക്വസ്റ്റുകളും പൂർത്തിയാക്കുക.',enter:'പ്രവേശിക്കുക',required:'ക്വസ്റ്റ് പൂർത്തിയാക്കുന്നതിന് മുമ്പ് * അടയാളമുള്ള എല്ലാ ഫീൽഡുകളും പൂരിപ്പിക്കുക.',debtRequired:'നിങ്ങൾ കടമുണ്ട് എന്ന് തിരഞ്ഞെടുത്തു; കുറഞ്ഞത് ഒരു ബാലൻസ് അല്ലെങ്കിൽ EMI നൽകുക.',loading:'നിങ്ങളുടെ തീരുമാനം തയ്യാറാക്കുന്നു…',loadingHint:'നിങ്ങളുടെ ഗൈഡ് നിങ്ങളുടെ കണക്കുകൾ ഉപയോഗിച്ച് മൂന്ന് സാധ്യതകൾ തയ്യാറാക്കുന്നു.',questComplete:'ക്വസ്റ്റ് പൂർത്തിയായി',inventory:'പ്ലെയർ ഇൻവെന്ററി സ്നാപ്ഷോട്ട്',underReview:'ബിൽഡ് പരിശോധനയിൽ',worlds:'മൂന്ന് സാധ്യതാ ലോകങ്ങൾ',best:'മികച്ച ഫലം',average:'ശരാശരി ഫലം',worst:'കഠിനമായ ഫലം',resource:'വിഭവ പ്രവാഹം:',assumptions:'ലോക അനുമാനങ്ങൾ:',risks:'മോബ് അപകടങ്ങൾ:',verdict:'ഗൈഡിന്റെ നിഗമനം',newQuest:'പുതിയ ക്വസ്റ്റ് തുടങ്ങുക',changeLanguage:'Change language',riskConservative:'സംയമിതം',riskModerate:'മിതമായ',riskAggressive:'ആക്രമണം',speakAnswer:'ഉത്തരം സംസാരിക്കുക',unsupported:'ഈ ബ്രൗസറിൽ വോയ്സ് ഇൻപുട്ട് ലഭ്യമല്ല. Chrome അല്ലെങ്കിൽ Edge പരീക്ഷിക്കുക.',reading:'ക്വസ്റ്റ് വായിക്കുന്നു…',listening:'കേൾക്കുന്നു… നിങ്ങളുടെ ഉത്തരം പറയുക.',ttsUnsupported:'ഈ ബ്രൗസറിൽ ടെക്സ്റ്റ്-ടു-സ്പീച്ച് ലഭ്യമല്ല.',disclaimer:'ഈ ആപ്ലിക്കേഷൻ വിദ്യാഭ്യാസവും വിവരാവശ്യങ്ങളുംക്കായി AI സഹായമുള്ള സാമ്പത്തിക തീരുമാന പിന്തുണ നൽകുന്നു. ഇത് നിക്ഷേപ വരുമാനം ഉറപ്പുനൽകുന്നില്ല; യോഗ്യതയുള്ള സാമ്പത്തിക ഉപദേഷ്ടാവിന്റെ ഉപദേശത്തിന് പകരമല്ല. എല്ലാ കണക്കുകളും നിങ്ങൾ നൽകിയ വിവരങ്ങളെയും അനുമാനങ്ങളെയും അടിസ്ഥാനമാക്കിയുള്ളതാണ്.',age:'പ്രായം',marital:'വൈവാഹിക സ്ഥിതി',dependents:'ആശ്രിതരുടെ എണ്ണം',monthlyIncome:'മാസം കൈയിലെത്തുന്ന വരുമാനം (INR)',additionalIncome:'അധിക മാസ വരുമാനം (INR)',incomeSource:'പ്രധാന വരുമാന ഉറവിടം',incomeStability:'വരുമാന സ്ഥിരത',household:'വീട്ടുചെലവ് (INR)',housing:'വാടക/വീടിന്റെ ചെലവ് (INR)',education:'വിദ്യാഭ്യാസ ചെലവ് (INR)',lifestyle:'ജീവിതശൈലി ചെലവ് (INR)',medical:'വൈദ്യചെലവ് (INR)',other:'മറ്റ് പതിവ് ബാധ്യതകൾ (INR)',savings:'സേവിംഗ്സ് അക്കൗണ്ട് (INR)',fd:'FD/RD (INR)',mutualFunds:'മ്യൂച്വൽ ഫണ്ടുകൾ (INR)',stocks:'ഓഹരികൾ (INR)',gold:'സ്വർണം (INR)',realEstate:'റിയൽ എസ്റ്റേറ്റ് (INR)',retirement:'EPF/PPF/NPS (INR)',debtStatus:'കടമുണ്ടോ?',homeBalance:'ഹോം ലോൺ ബാലൻസ് (INR)',homeEmi:'ഹോം ലോൺ EMI (INR)',carBalance:'കാർ ലോൺ ബാലൻസ് (INR)',carEmi:'കാർ ലോൺ EMI (INR)',personalBalance:'പേഴ്സണൽ ലോൺ ബാലൻസ് (INR)',personalEmi:'പേഴ്സണൽ ലോൺ EMI (INR)',cardBalance:'ക്രെഡിറ്റ് കാർഡ് കുടിശ്ശിക (INR)',cardEmi:'ക്രെഡിറ്റ് കാർഡ് പേയ്മെന്റ് (INR)',otherBalance:'മറ്റ് കട ബാലൻസ് (INR)',otherEmi:'മറ്റ് EMI (INR)',emergencySavings:'അടിയന്തര സേവിംഗ്സ് (INR)',health:'ആരോഗ്യ ഇൻഷുറൻസ്',life:'ലൈഫ്/ടേം ഇൻഷുറൻസ്',goals:'സാമ്പത്തിക ലക്ഷ്യങ്ങൾ',experience:'നിക്ഷേപ പരിചയം',lossReaction:'നിക്ഷേപം 20% കുറഞ്ഞാൽ നിങ്ങൾ',marketComfort:'മാർക്കറ്റ് മാറ്റങ്ങളിൽ സൗകര്യം',returnTradeoff:'കൂടുതൽ വരുമാനത്തിനായി ഞാൻ സ്വീകരിക്കുന്നത്',jobSecurity:'ജോലി/വരുമാന സുരക്ഷ',incomeChange:'പ്രതീക്ഷിക്കുന്ന വരുമാന മാറ്റം',largeExpenses:'അടുത്ത 12–24 മാസത്തെ വലിയ ചെലവുകൾ (INR)',familyResponsibilities:'അധിക കുടുംബ ബാധ്യതകൾ (INR)',monthlyEstimate:'മാസിക കണക്ക്',decisionPlaceholder:'നിങ്ങൾ ആലോചിക്കുന്ന സാമ്പത്തിക തീരുമാനം സംസാരിക്കുകയോ ടൈപ്പ് ചെയ്യുകയോ ചെയ്യുക'}
 };
 const Q_COPY={
  English:[['Age and life stage','Tell us about your age, family situation, and dependents.'],['Monthly income','What is your monthly take-home income and how stable is it?'],['Monthly expenses','Estimate your regular household and lifestyle expenses.'],['Savings and assets','List your savings and major assets.'],['Existing liabilities','Tell us about loans, cards, and EMI obligations.'],['Emergency fund and protection','How prepared are you for an unexpected financial shock?'],['Financial goals','What are your short-, medium-, and long-term goals?'],['Experience and risk appetite','Help us understand your investing experience and comfort with risk.'],['Flexibility and uncertainty','What might change your finances in the next 12–24 months?'],['The decision on your mind','Now that we understand your situation, what decision is on your mind?']],
  Hindi:[['उम्र और जीवन-स्थिति','अपनी उम्र, परिवार और आश्रितों के बारे में बताइए।'],['मासिक आय','आपकी मासिक आय कितनी है और कितनी स्थिर है?'],['मासिक खर्च','अपने नियमित घरेलू और जीवनशैली खर्च का अनुमान दें।'],['बचत और संपत्ति','अपनी बचत और प्रमुख संपत्तियां लिखें।'],['मौजूदा देनदारियां','लोन, कार्ड और EMI के बारे में बताइए।'],['आपातकालीन निधि और सुरक्षा','अचानक वित्तीय संकट के लिए आप कितने तैयार हैं?'],['वित्तीय लक्ष्य','अपने छोटे, मध्यम और लंबे समय के लक्ष्यों के बारे में बताइए।'],['अनुभव और जोखिम','निवेश अनुभव और जोखिम लेने की सहजता बताइए।'],['लचीलापन और अनिश्चितता','अगले 12–24 महीनों में आपकी वित्तीय स्थिति में क्या बदल सकता है?'],['आपके मन का फैसला','अब बताइए कि आप कौन सा वित्तीय फैसला लेना चाहते हैं।']],
  Bengali:[['বয়স ও জীবনপর্যায়','আপনার বয়স, পরিবার ও নির্ভরশীলদের কথা বলুন।'],['মাসিক আয়','আপনার মাসিক হাতে পাওয়া আয় কত এবং তা কতটা স্থিতিশীল?'],['মাসিক খরচ','নিয়মিত গৃহস্থালি ও জীবনযাত্রার খরচের হিসাব দিন।'],['সঞ্চয় ও সম্পদ','আপনার সঞ্চয় ও প্রধান সম্পদ লিখুন।'],['বর্তমান দায়','ঋণ, কার্ড ও EMI সম্পর্কে বলুন।'],['জরুরি তহবিল ও সুরক্ষা','হঠাৎ আর্থিক সমস্যার জন্য আপনি কতটা প্রস্তুত?'],['আর্থিক লক্ষ্য','স্বল্প, মধ্য ও দীর্ঘমেয়াদি লক্ষ্য বলুন।'],['অভিজ্ঞতা ও ঝুঁকি','বিনিয়োগের অভিজ্ঞতা ও ঝুঁকিতে স্বাচ্ছন্দ্য বলুন।'],['নমনীয়তা ও অনিশ্চয়তা','আগামী 12–24 মাসে আপনার আর্থিক অবস্থায় কী বদলাতে পারে?'],['মনের সিদ্ধান্ত','এখন বলুন, কোন গুরুত্বপূর্ণ আর্থিক সিদ্ধান্ত আপনার সামনে?']],
  Tamil:[['வயது மற்றும் வாழ்க்கை நிலை','உங்கள் வயது, குடும்ப நிலை மற்றும் சார்ந்திருப்போர் பற்றி கூறுங்கள்.'],['மாத வருமானம்','உங்கள் மாத கைக்கு வரும் வருமானம் மற்றும் அதன் நிலைத்தன்மை என்ன?'],['மாத செலவுகள்','வழக்கமான குடும்ப மற்றும் வாழ்க்கை முறை செலவுகளை கணிக்கவும்.'],['சேமிப்பு மற்றும் சொத்துகள்','உங்கள் சேமிப்பு மற்றும் முக்கிய சொத்துகளை எழுதுங்கள்.'],['தற்போதைய கடன்கள்','கடன்கள், கார்டுகள் மற்றும் EMI பற்றி கூறுங்கள்.'],['அவசர நிதி மற்றும் பாதுகாப்பு','திடீர் நிதி சிக்கலுக்கு நீங்கள் எவ்வளவு தயாராக இருக்கிறீர்கள்?'],['நிதி இலக்குகள்','குறுகிய, நடுத்தர மற்றும் நீண்ட கால இலக்குகளை கூறுங்கள்.'],['அனுபவம் மற்றும் ஆபத்து','முதலீட்டு அனுபவம் மற்றும் ஆபத்தில் உங்கள் வசதியை கூறுங்கள்.'],['நெகிழ்வு மற்றும் நிச்சயமின்மை','அடுத்த 12–24 மாதங்களில் உங்கள் நிதி நிலையில் என்ன மாறலாம்?'],['உங்கள் மனதில் உள்ள முடிவு','இப்போது நீங்கள் எடுக்க நினைக்கும் முக்கிய நிதி முடிவை கூறுங்கள்.']],
  Telugu:[['వయస్సు మరియు జీవన దశ','మీ వయస్సు, కుటుంబ పరిస్థితి మరియు ఆధారపడిన వారి గురించి చెప్పండి.'],['నెలవారీ ఆదాయం','మీ నెలవారీ చేతికి వచ్చే ఆదాయం మరియు స్థిరత్వం ఎంత?'],['నెలవారీ ఖర్చులు','మీ సాధారణ ఇంటి మరియు జీవనశైలి ఖర్చులను అంచనా వేయండి.'],['పొదుపు మరియు ఆస్తులు','మీ పొదుపులు మరియు ముఖ్యమైన ఆస్తులను నమోదు చేయండి.'],['ప్రస్తుత అప్పులు','లోన్లు, కార్డులు మరియు EMIల గురించి చెప్పండి.'],['అత్యవసర నిధి మరియు రక్షణ','ఆకస్మిక ఆర్థిక సమస్యకు మీరు ఎంత సిద్ధంగా ఉన్నారు?'],['ఆర్థిక లక్ష్యాలు','మీ స్వల్ప, మధ్య మరియు దీర్ఘకాల లక్ష్యాలను చెప్పండి.'],['అనుభవం మరియు రిస్క్','పెట్టుబడి అనుభవం మరియు రిస్క్‌లో మీ సౌకర్యం గురించి చెప్పండి.'],['వశ్యత మరియు అనిశ్చితి','తదుపరి 12–24 నెలల్లో మీ ఆర్థిక పరిస్థితిలో ఏమి మారవచ్చు?'],['మీ మనసులోని నిర్ణయం','ఇప్పుడు మీరు తీసుకోవాలనుకుంటున్న ముఖ్యమైన ఆర్థిక నిర్ణయం ఏమిటి?']],
  Kannada:[['ವಯಸ್ಸು ಮತ್ತು ಜೀವನ ಹಂತ','ನಿಮ್ಮ ವಯಸ್ಸು, ಕುಟುಂಬ ಪರಿಸ್ಥಿತಿ ಮತ್ತು ಅವಲಂಬಿತರ ಬಗ್ಗೆ ಹೇಳಿ.'],['ಮಾಸಿಕ ಆದಾಯ','ನಿಮ್ಮ ಮಾಸಿಕ ಕೈಗೆ ಬರುವ ಆದಾಯ ಮತ್ತು ಅದರ ಸ್ಥಿರತೆ ಎಷ್ಟು?'],['ಮಾಸಿಕ ಖರ್ಚು','ನಿಯಮಿತ ಮನೆ ಮತ್ತು ಜೀವನಶೈಲಿ ಖರ್ಚುಗಳನ್ನು ಅಂದಾಜಿಸಿ.'],['ಉಳಿತಾಯ ಮತ್ತು ಆಸ್ತಿಗಳು','ನಿಮ್ಮ ಉಳಿತಾಯ ಮತ್ತು ಪ್ರಮುಖ ಆಸ್ತಿಗಳನ್ನು ನಮೂದಿಸಿ.'],['ಪ್ರಸ್ತುತ ಸಾಲಗಳು','ಸಾಲಗಳು, ಕಾರ್ಡ್‌ಗಳು ಮತ್ತು EMIಗಳ ಬಗ್ಗೆ ಹೇಳಿ.'],['ತುರ್ತು ನಿಧಿ ಮತ್ತು ರಕ್ಷಣೆ','ಅನಿರೀಕ್ಷಿತ ಹಣಕಾಸಿನ ಆಘಾತಕ್ಕೆ ನೀವು ಎಷ್ಟು ಸಿದ್ಧರಾಗಿದ್ದೀರಿ?'],['ಹಣಕಾಸಿನ ಗುರಿಗಳು','ನಿಮ್ಮ ಅಲ್ಪ, ಮಧ್ಯಮ ಮತ್ತು ದೀರ್ಘಕಾಲದ ಗುರಿಗಳನ್ನು ಹೇಳಿ.'],['ಅನುಭವ ಮತ್ತು ಅಪಾಯ ಸ್ವೀಕಾರ','ಹೂಡಿಕೆ ಅನುಭವ ಮತ್ತು ಅಪಾಯದಲ್ಲಿ ನಿಮ್ಮ ಆರಾಮದ ಬಗ್ಗೆ ಹೇಳಿ.'],['ನಮ್ಯತೆ ಮತ್ತು ಅನಿಶ್ಚಿತತೆ','ಮುಂದಿನ 12–24 ತಿಂಗಳಲ್ಲಿ ನಿಮ್ಮ ಹಣಕಾಸಿನಲ್ಲಿ ಏನು ಬದಲಾಗಬಹುದು?'],['ನಿಮ್ಮ ಮನಸ್ಸಿನಲ್ಲಿರುವ ನಿರ್ಧಾರ','ಈಗ ನೀವು ತೆಗೆದುಕೊಳ್ಳಲು ಬಯಸುವ ಪ್ರಮುಖ ಹಣಕಾಸಿನ ನಿರ್ಧಾರವೇನು?']],
  Malayalam:[['പ്രായവും ജീവിത ഘട്ടവും','നിങ്ങളുടെ പ്രായം, കുടുംബസ്ഥിതി, ആശ്രിതർ എന്നിവ പറയുക.'],['മാസ വരുമാനം','നിങ്ങളുടെ മാസത്തിൽ കൈയിലെത്തുന്ന വരുമാനവും സ്ഥിരതയും എത്രയാണ്?'],['മാസ ചെലവുകൾ','പതിവ് വീട്ടുചെലവും ജീവിതശൈലി ചെലവും കണക്കാക്കുക.'],['സേവിംഗ്സും ആസ്തികളും','നിങ്ങളുടെ സേവിംഗ്സും പ്രധാന ആസ്തികളും രേഖപ്പെടുത്തുക.'],['നിലവിലെ ബാധ്യതകൾ','ലോണുകൾ, കാർഡുകൾ, EMIകൾ എന്നിവയെക്കുറിച്ച് പറയുക.'],['അടിയന്തര നിധിയും സുരക്ഷയും','അപ്രതീക്ഷിത സാമ്പത്തിക ആഘാതത്തിന് നിങ്ങൾ എത്രത്തോളം തയ്യാറാണ്?'],['സാമ്പത്തിക ലക്ഷ്യങ്ങൾ','ഹ്രസ്വ, ഇടത്തരം, ദീർഘകാല ലക്ഷ്യങ്ങൾ പറയുക.'],['പരിചയവും റിസ്ക് താൽപര്യവും','നിക്ഷേപ പരിചയവും റിസ്കിലെ സൗകര്യവും പറയുക.'],['വഴക്കവും അനിശ്ചിതത്വവും','അടുത്ത 12–24 മാസങ്ങളിൽ നിങ്ങളുടെ സാമ്പത്തിക നിലയിൽ എന്ത് മാറാം?'],['മനസ്സിലുള്ള തീരുമാനം','ഇപ്പോൾ നിങ്ങൾ എടുക്കാൻ ആഗ്രഹിക്കുന്ന പ്രധാന സാമ്പത്തിക തീരുമാനം എന്താണ്?']]
 };
 const STAGE_COPY={English:[['Spawn Point','Load your player profile and gather your first resources.'],['Resource Mine','Mine income, expenses, savings, and assets from your inventory.'],['Armor Workshop','Check your debt armor and emergency hearts before exploring.'],['Crafting Table','Craft your goals and reveal your risk class.'],['Nether Gate','Prepare for uncertainty, then name the decision you want to build.']],Hindi:[['स्पॉन पॉइंट','अपना प्लेयर प्रोफाइल लोड करें और शुरुआती संसाधन जुटाएं।'],['रिसोर्स माइन','अपनी इन्वेंटरी से आय, खर्च, बचत और संपत्ति निकालें।'],['आर्मर वर्कशॉप','आगे बढ़ने से पहले कर्ज कवच और आपातकालीन दिल जांचें।'],['क्राफ्टिंग टेबल','अपने लक्ष्य बनाएं और जोखिम वर्ग जानें।'],['नेदर गेट','अनिश्चितता के लिए तैयार हों और अपना फैसला बताएं।']],Bengali:[['স্পন পয়েন্ট','প্লেয়ার প্রোফাইল তৈরি করুন এবং প্রথম সম্পদ সংগ্রহ করুন।'],['রিসোর্স মাইন','ইনভেন্টরি থেকে আয়, খরচ, সঞ্চয় ও সম্পদ খুঁজে নিন।'],['আর্মর ওয়ার্কশপ','এগোনোর আগে ঋণ সুরক্ষা ও জরুরি হৃদয় পরীক্ষা করুন।'],['ক্রাফটিং টেবিল','লক্ষ্য তৈরি করুন এবং ঝুঁকির শ্রেণি জানুন।'],['নেদার গেট','অনিশ্চয়তার জন্য প্রস্তুত হয়ে সিদ্ধান্তটি বলুন।']],Tamil:[['ஸ்பான் பாயிண்ட்','பிளேயர் சுயவிவரத்தை உருவாக்கி முதல் வளங்களை சேகரிக்கவும்.'],['வளச் சுரங்கம்','இன்வென்டரியில் இருந்து வருமானம், செலவு, சேமிப்பை சேகரிக்கவும்.'],['ஆர்மர் பணிமனை','செல்வதற்கு முன் கடன் கவசம் மற்றும் அவசர இதயங்களை சரிபார்க்கவும்.'],['கிராஃப்டிங் டேபிள்','இலக்குகளை உருவாக்கி ஆபத்து வகையை அறியவும்.'],['நெதர் கேட்','நிச்சயமின்மைக்கு தயாராகி முடிவை சொல்லவும்.']],Telugu:[['స్పాన్ పాయింట్','ప్లేయర్ ప్రొఫైల్ సెట్ చేసి మొదటి వనరులను సేకరించండి.'],['రిసోర్స్ మైన్','ఇన్వెంటరీ నుంచి ఆదాయం, ఖర్చులు, పొదుపులు, ఆస్తులను సేకరించండి.'],['ఆర్మర్ వర్క్‌షాప్','ముందుకు వెళ్లే ముందు అప్పు కవచం మరియు అత్యవసర హృదయాలను తనిఖీ చేయండి.'],['క్రాఫ్టింగ్ టేబుల్','లక్ష్యాలను రూపొందించి రిస్క్ తరగతిని తెలుసుకోండి.'],['నెదర్ గేట్','అనిశ్చితికి సిద్ధమై మీరు నిర్మించాలనుకునే నిర్ణయాన్ని చెప్పండి.']],Kannada:[['ಸ್ಪಾನ್ ಪಾಯಿಂಟ್','ಪ್ಲೇಯರ್ ಪ್ರೊಫೈಲ್ ಸಿದ್ಧಪಡಿಸಿ ಮೊದಲ ಸಂಪನ್ಮೂಲಗಳನ್ನು ಸಂಗ್ರಹಿಸಿ.'],['ರಿಸೋರ್ಸ್ ಮೈನ್','ಇನ್ವೆಂಟರಿಯಿಂದ ಆದಾಯ, ಖರ್ಚು, ಉಳಿತಾಯ ಮತ್ತು ಆಸ್ತಿಗಳನ್ನು ಸಂಗ್ರಹಿಸಿ.'],['ಆರ್ಮರ್ ವರ್ಕ್‌ಶಾಪ್','ಮುಂದುವರಿಯುವ ಮೊದಲು ಸಾಲದ ಕವಚ ಮತ್ತು ತುರ್ತು ಹೃದಯಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.'],['ಕ್ರಾಫ್ಟಿಂಗ್ ಟೇಬಲ್','ಗುರಿಗಳನ್ನು ರೂಪಿಸಿ ಮತ್ತು ಅಪಾಯ ವರ್ಗವನ್ನು ತಿಳಿದುಕೊಳ್ಳಿ.'],['ನೆದರ್ ಗೇಟ್','ಅನಿಶ್ಚಿತತೆಗೆ ಸಿದ್ಧರಾಗಿ, ನೀವು ನಿರ್ಮಿಸಲು ಬಯಸುವ ನಿರ್ಧಾರವನ್ನು ಹೇಳಿ.']],Malayalam:[['സ്പോൺ പോയിന്റ്','പ്ലെയർ പ്രൊഫൈൽ തയ്യാറാക്കി ആദ്യ വിഭവങ്ങൾ ശേഖരിക്കുക.'],['റിസോഴ്സ് മൈൻ','ഇൻവെന്ററിയിൽ നിന്ന് വരുമാനം, ചെലവ്, സേവിംഗ്സ്, ആസ്തികൾ ശേഖരിക്കുക.'],['ആർമർ വർക്ക്‌ഷോപ്പ്','മുന്നോട്ട് പോകും മുമ്പ് കടം കവചവും അടിയന്തര ഹൃദയങ്ങളും പരിശോധിക്കുക.'],['ക്രാഫ്റ്റിംഗ് ടേബിൾ','ലക്ഷ്യങ്ങൾ തയ്യാറാക്കി റിസ്ക് വിഭാഗം മനസ്സിലാക്കുക.'],['നെതർ ഗേറ്റ്','അനിശ്ചിതത്വത്തിന് തയ്യാറായി നിങ്ങൾ നിർമ്മിക്കാൻ ആഗ്രഹിക്കുന്ന തീരുമാനം പറയുക.']]};
 const OPTION_TEXT={Hindi:{Single:'अविवाहित',Married:'विवाहित',Other:'अन्य',Salary:'वेतन',Business:'व्यवसाय',Freelance:'फ्रीलांस',Pension:'पेंशन',Fixed:'स्थिर',Variable:'बदलती',Seasonal:'मौसमी',Uncertain:'अनिश्चित',Yes:'हां',No:'नहीं',None:'कोई नहीं',Some:'कुछ',Experienced:'अनुभवी','Panic and sell':'घबराकर बेच दूंगा','Wait and review':'रुककर समीक्षा करूंगा','Invest more if fundamentals are sound':'स्थिति अच्छी हो तो और निवेश करूंगा',Low:'कम',Medium:'मध्यम',High:'उच्च','Very little risk':'बहुत कम जोखिम','Some volatility':'कुछ उतार-चढ़ाव','High volatility':'उच्च उतार-चढ़ाव',Decrease:'कमी', 'Stay similar':'लगभग समान',Increase:'बढ़ोतरी'},Bengali:{Single:'অবিবাহিত',Married:'বিবাহিত',Other:'অন্যান্য',Salary:'চাকরি',Business:'ব্যবসা',Freelance:'ফ্রিল্যান্স',Pension:'পেনশন',Fixed:'স্থির',Variable:'পরিবর্তনশীল',Seasonal:'মৌসুমি',Uncertain:'অনিশ্চিত',Yes:'হ্যাঁ',No:'না',None:'কোনও নয়',Some:'কিছু',Experienced:'অভিজ্ঞ','Panic and sell':'আতঙ্কে বিক্রি করব','Wait and review':'অপেক্ষা করে দেখব','Invest more if fundamentals are sound':'ভিত্তি ভালো হলে আরও বিনিয়োগ করব',Low:'কম',Medium:'মাঝারি',High:'বেশি','Very little risk':'খুব কম ঝুঁকি','Some volatility':'কিছু ওঠানামা','High volatility':'বেশি ওঠানামা',Decrease:'কমবে','Stay similar':'একই থাকবে',Increase:'বাড়বে'},Tamil:{Single:'திருமணம் ஆகவில்லை',Married:'திருமணமானவர்',Other:'மற்றவை',Salary:'சம்பளம்',Business:'வணிகம்',Freelance:'ஃப்ரீலான்ஸ்',Pension:'ஓய்வூதியம்',Fixed:'நிலையானது',Variable:'மாறுபடும்',Seasonal:'பருவகாலம்',Uncertain:'நிச்சயமற்றது',Yes:'ஆம்',No:'இல்லை',None:'இல்லை',Some:'சில',Experienced:'அனுபவம் உள்ளவர்','Panic and sell':'பதறி விற்பேன்','Wait and review':'காத்திருந்து மதிப்பாய்வு செய்வேன்','Invest more if fundamentals are sound':'அடிப்படை நன்றாக இருந்தால் கூடுதல் முதலீடு செய்வேன்',Low:'குறைவு',Medium:'மிதம்',High:'அதிகம்','Very little risk':'மிகக் குறைந்த ஆபத்து','Some volatility':'சில ஏற்ற இறக்கம்','High volatility':'அதிக ஏற்ற இறக்கம்',Decrease:'குறையும்','Stay similar':'அதேபோல் இருக்கும்',Increase:'அதிகரிக்கும்'},Telugu:{Single:'అవివాహితులు',Married:'వివాహితులు',Other:'ఇతర',Salary:'జీతం',Business:'వ్యాపారం',Freelance:'ఫ్రీలాన్స్',Pension:'పెన్షన్',Fixed:'స్థిరం',Variable:'మారుతుంది',Seasonal:'కాలానుగుణం',Uncertain:'అనిశ్చితం',Yes:'అవును',No:'కాదు',None:'ఏమీ లేదు',Some:'కొంత',Experienced:'అనుభవం ఉన్న','Panic and sell':'భయపడి అమ్ముతాను','Wait and review':'ఆగి పరిశీలిస్తాను','Invest more if fundamentals are sound':'ఆధారాలు బాగుంటే మరింత పెట్టుబడి పెడతాను',Low:'తక్కువ',Medium:'మధ్యస్థ',High:'ఎక్కువ','Very little risk':'చాలా తక్కువ రిస్క్','Some volatility':'కొంత మార్పు','High volatility':'ఎక్కువ మార్పు',Decrease:'తగ్గుతుంది','Stay similar':'అదేలా ఉంటుంది',Increase:'పెరుగుతుంది'},Kannada:{Single:'ಅವಿವಾಹಿತ',Married:'ವಿವಾಹಿತ',Other:'ಇತರೆ',Salary:'ಸಂಬಳ',Business:'ವ್ಯಾಪಾರ',Freelance:'ಫ್ರೀಲಾನ್ಸ್',Pension:'ಪಿಂಚಣಿ',Fixed:'ಸ್ಥಿರ',Variable:'ಬದಲಾಗುವ',Seasonal:'ಋತುಮಾನ',Uncertain:'ಅನಿಶ್ಚಿತ',Yes:'ಹೌದು',No:'ಇಲ್ಲ',None:'ಇಲ್ಲ',Some:'ಸ್ವಲ್ಪ',Experienced:'ಅನುಭವವುಳ್ಳ','Panic and sell':'ಭಯಪಟ್ಟು ಮಾರುತ್ತೇನೆ','Wait and review':'ಕಾಯ್ದು ಪರಿಶೀಲಿಸುತ್ತೇನೆ','Invest more if fundamentals are sound':'ಆಧಾರ ಉತ್ತಮವಿದ್ದರೆ ಇನ್ನಷ್ಟು ಹೂಡಿಕೆ ಮಾಡುತ್ತೇನೆ',Low:'ಕಡಿಮೆ',Medium:'ಮಧ್ಯಮ',High:'ಹೆಚ್ಚು','Very little risk':'ಬಹಳ ಕಡಿಮೆ ಅಪಾಯ','Some volatility':'ಸ್ವಲ್ಪ ಏರಿಳಿತ','High volatility':'ಹೆಚ್ಚು ಏರಿಳಿತ',Decrease:'ಕಡಿಮೆಯಾಗುತ್ತದೆ','Stay similar':'ಅದೇ ಇರುತ್ತದೆ',Increase:'ಹೆಚ್ಚಾಗುತ್ತದೆ'},Malayalam:{Single:'അവിവാഹിത',Married:'വിവാഹിത',Other:'മറ്റുള്ളവ',Salary:'ശമ്പളം',Business:'ബിസിനസ്',Freelance:'ഫ്രീലാൻസ്',Pension:'പെൻഷൻ',Fixed:'സ്ഥിരം',Variable:'മാറാവുന്ന',Seasonal:'കാലാവധി',Uncertain:'അനിശ്ചിതം',Yes:'അതെ',No:'ഇല്ല',None:'ഒന്നുമില്ല',Some:'കുറച്ച്',Experienced:'പരിചയസമ്പന്നൻ','Panic and sell':'പരിഭ്രമിച്ച് വിൽക്കും','Wait and review':'കാത്തിരുന്ന് പരിശോധിക്കും','Invest more if fundamentals are sound':'അടിസ്ഥാനം നല്ലെങ്കിൽ കൂടുതൽ നിക്ഷേപിക്കും',Low:'കുറവ്',Medium:'മിതം',High:'കൂടുതൽ','Very little risk':'വളരെ കുറവ് റിസ്ക്','Some volatility':'ചില മാറ്റങ്ങൾ','High volatility':'കൂടുതൽ മാറ്റങ്ങൾ',Decrease:'കുറയും','Stay similar':'സമാനമായിരിക്കും',Increase:'കൂടും'}};
 function tr(key){return (UI[lang]&&UI[lang][key])||UI.English[key]||key}
 function qCopy(index){return (Q_COPY[lang]||Q_COPY.English)[index]}
 function stageCopy(index){return (STAGE_COPY[lang]||STAGE_COPY.English)[index]}
 function optionText(value){return (OPTION_TEXT[lang]&&OPTION_TEXT[lang][value])||value}
 function riskText(value){return value==='Conservative'?tr('riskConservative'):value==='Aggressive'?tr('riskAggressive'):tr('riskModerate')}
 function languageControl(){return `<label class="language-control">${UI.English.changeLanguage}: <select onchange="changeLanguage(this.value)">${Object.keys(LANGS).map(key=>`<option value="${key}" ${key===lang?'selected':''}>${key}</option>`).join('')}</select></label>`}
 function changeLanguage(value){lang=value;if(screenStage!==null)stageIntro(screenStage);else if(step>=0)render();else home()}
 let screenStage=null;
 function stageIntro(index){screenStage=index;const copy=stageCopy(index);app.innerHTML=`<div class="body stage-screen"><div class="page-language">${languageControl()}</div><div class="stage-map">${STAGES.map((item,i)=>{const text=stageCopy(i);return `<div class="stage-node ${i<index?'cleared':''} ${i===index?'active':''}"><span>${item.icon}</span><small>${tr('stageUnlocked').replace('{n}',i+1)}</small><strong>${text[0]}</strong></div>`}).join('')}</div><div class="stage-banner"><span class="pill">${tr('stageUnlocked').replace('{n}',index+1)}</span><div class="stage-icon">${STAGES[index].icon}</div><h1>${copy[0]}</h1><p>${copy[1]}</p><div class="stage-rule">${tr('stageRule')}</div><button class="btn" onclick="enterStage(${index})">${tr('enter')} ${copy[0]} →</button></div></div>`}
 function enterStage(index){screenStage=null;step=STAGES[index].start;render();speakCurrentQuestion()}
 function speak(text){if(!('speechSynthesis' in window)){setVoiceStatus(tr('ttsUnsupported'));return}window.speechSynthesis.cancel();const utterance=new SpeechSynthesisUtterance(text);utterance.lang=voiceLanguage();utterance.rate=.92;window.speechSynthesis.speak(utterance);setVoiceStatus(tr('reading'))}
 function speakCurrentQuestion(){if(step<0)return;const q=qCopy(step);speak(`${tr('quest')} ${step+1} ${tr('ofTen')}. ${q[0]}. ${q[1]}`)}
 function fieldsForVoice(key){
  const n=(name,labelKey,full=false,type='number',placeholder='')=>{const control=type==='textarea'?`<textarea id="${name}" ${requiredFor(name)?'required':''} placeholder="${placeholder}">${esc(answers[name]||'')}</textarea>`:`<input id="${name}" type="${type}" min="0" ${requiredFor(name)?'required':''} value="${esc(answers[name]||'')}" placeholder="${placeholder}">`;return `<div class="field ${full?'full':''}"><label>${tr(labelKey)}${requiredFor(name)?' *':''}</label><div class="voice-input">${control}${voiceButton(name)}</div></div>`};
  const s=(name,labelKey,opts,full=false)=>`<div class="field ${full?'full':''}"><label>${tr(labelKey)}${requiredFor(name)?' *':''}</label><div class="voice-input"><select id="${name}" ${requiredFor(name)?'required':''}><option value="">${optionText('Select')}</option>${opts.map(o=>`<option value="${o}" ${answers[name]===o?'selected':''}>${optionText(o)}</option>`).join('')}</select>${voiceButton(name)}</div></div>`;
  if(key==='age')return n('age','age')+s('marital_status','marital',['Single','Married','Other'])+n('dependents','dependents');
  if(key==='income')return n('monthly_income','monthlyIncome')+n('additional_income','additionalIncome')+s('income_source','incomeSource',['Salary','Business','Freelance','Pension','Other'])+s('income_stability','incomeStability',['Fixed','Variable','Seasonal','Uncertain']);
  if(key==='expenses')return n('household','household')+n('housing','housing')+n('education','education')+n('lifestyle','lifestyle')+n('medical','medical')+n('other','other');
  if(key==='assets')return n('savings','savings')+n('fd','fd')+n('mutual_funds','mutualFunds')+n('stocks','stocks')+n('gold','gold')+n('real_estate','realEstate')+n('retirement','retirement');
  if(key==='liabilities')return s('debt_status','debtStatus',['Yes','No'])+n('home_balance','homeBalance')+n('home_emi','homeEmi')+n('car_balance','carBalance')+n('car_emi','carEmi')+n('personal_balance','personalBalance')+n('personal_emi','personalEmi')+n('credit_card_balance','cardBalance')+n('credit_card_emi','cardEmi')+n('other_balance','otherBalance')+n('other_emi','otherEmi');
  if(key==='emergency')return n('emergency_savings','emergencySavings')+s('health_insurance','health',['Yes','No'])+s('life_insurance','life',['Yes','No']);
  if(key==='goals')return n('goals','goals',true,'textarea',tr('goals'));
  if(key==='risk')return s('experience','experience',['None','Some','Experienced'])+s('loss_reaction','lossReaction',['Panic and sell','Wait and review','Invest more if fundamentals are sound'])+s('market_comfort','marketComfort',['Low','Medium','High'])+s('return_tradeoff','returnTradeoff',['Very little risk','Some volatility','High volatility']);
  if(key==='flexibility')return s('job_security','jobSecurity',['Low','Medium','High'])+s('income_change','incomeChange',['Decrease','Stay similar','Increase','Uncertain'])+n('large_expenses','largeExpenses')+n('family_responsibilities','familyResponsibilities',false,'number',tr('monthlyEstimate'));
  return n('decision','buildPlan',true,'textarea',tr('decisionPlaceholder'));
 }
 function home(){screenStage=null;const languageNames=Object.keys(LANGS);app.innerHTML=`<div class="hero"><span class="pill">⛏️ Overworld Finance · Sarvam powered</span><h1>${tr('title')}</h1><p class="lede">${tr('lead')}</p><div class="voxel-scene" aria-label="Voxel Overworld scene"><div class="voxel-sun"></div><div class="voxel-cloud"></div><div class="voxel-hill"></div><div class="voxel-ground"></div><div class="voxel-tree one"></div><div class="voxel-tree two"></div><div class="voxel-player" title="Player"></div><div class="voxel-golem" title="Golem"></div><div class="voxel-mob" title="Mob"></div></div></div><div class="body"><div class="page-language">${languageControl()}</div><h2>${tr('choose')}</h2><p class="question-sub">${tr('languageHint')}</p><div class="language-grid">${languageNames.map(key=>`<button class="lang ${key===lang?'active':''}" onclick="selectLang('${key}')"><strong>${LANGS[key][0]}</strong><small>${key}</small></button>`).join('')}</div><div class="actions"><button class="btn" onclick="start()">${tr('spawn')}</button></div><p class="note">${tr('inventoryNote')}</p></div>`}
 function selectLang(value){lang=value;home()}
 function render(){screenStage=null;const [key]=Q[step],info=qCopy(step),display=LANGS[lang][2];app.innerHTML=`<div class="body"><div class="page-language">${languageControl()}</div><div class="topline"><span>${tr('quest')} ${step+1} ${tr('ofTen')}</span><span>${esc(LANGS[lang][1])} · ${esc(display)}</span></div><div class="progress"><div class="bar" style="width:${(step+1)*10}%"></div></div><div class="question"><span class="pill">${step===9?tr('buildPlan'):tr('questLog')}</span><h2>${esc(info[0])}</h2><p class="question-sub">${esc(info[1])}</p><div class="voice-toolbar"><button type="button" class="btn secondary" onclick="speakCurrentQuestion()">${tr('readQuest')}</button><span id="voice-status">${tr('voiceHint')}</span></div><div class="fields">${fieldsForVoice(key)}</div></div><div id="err"></div><div class="actions"><button class="btn secondary" ${step===0?'disabled':''} onclick="back()">${tr('previous')}</button><button class="btn" onclick="next()">${step===9?tr('craftMap'):tr('nextQuest')}</button></div></div>`}
 function valid(){const key=Q[step][0];const missing=(REQUIRED_FIELDS[key]||[]).filter(name=>!String(answers[name]??'').trim());if(missing.length)return tr('required');if(key==='liabilities'&&answers.debt_status==='Yes'){const debtNumbers=['home_balance','home_emi','car_balance','car_emi','personal_balance','personal_emi','credit_card_balance','credit_card_emi','other_balance','other_emi'];if(!debtNumbers.some(name=>Number(answers[name])>0))return tr('debtRequired')}return ''}
 function showResult(d){const p=d.financial_profile||{};const labels=[tr('best'),tr('average'),tr('worst')];const card=(s,i,cl)=>`<article class="card ${cl}"><h3>${labels[i]}</h3><p><strong>${esc(s.description)}</strong></p><p>${esc(s.financial_impact)}</p><p><strong>${tr('resource')}</strong> ${esc(s.monthly_cash_flow_impact)}</p><ul><li><strong>${tr('assumptions')}</strong> ${s.assumptions.map(esc).join('; ')}</li><li><strong>${tr('risks')}</strong> ${s.risks.map(esc).join('; ')}</li></ul></article>`;app.innerHTML=`<div class="body"><div class="page-language">${languageControl()}</div><span class="pill">${tr('questComplete')} · ${esc(d.personality)}</span><h2 style="margin-top:14px">${tr('inventory')}</h2><div class="snapshot">${[[tr('monthlyIncome'),money(p.monthly_income)],[tr('savings'),money(p.monthly_savings)],[tr('homeEmi'),money(p.monthly_emi)],[tr('emergencySavings'),`${money(p.emergency_fund)} (${p.emergency_fund_months} mo)`],[tr('savings'),`${p.savings_ratio}%`],[tr('debtStatus'),`${p.debt_to_income_ratio}%`],[tr('realEstate'),money(p.estimated_net_worth)],[tr('experience'),riskText(p.risk_profile)]].map(x=>`<div class="metric"><small>${x[0]}</small><strong>${esc(x[1])}</strong></div>`).join('')}</div><div class="decision"><small>${tr('underReview')}</small><div><strong>${esc(d.decision)}</strong></div></div><h2>${tr('worlds')}</h2><div class="cards">${d.scenarios.map((s,i)=>card(s,i,['best','average','worst'][i])).join('')}</div><div class="insight"><strong>${tr('verdict')}</strong><br>${esc(d.final_insight)}</div><p class="note">${esc(tr('disclaimer'))}</p><div class="actions"><button class="btn" onclick="step=-1;answers={};home()">${tr('newQuest')}</button></div></div>`}
 function optionText(value){if(value==='Select'){return ({Hindi:'चुनें',Bengali:'নির্বাচন করুন',Tamil:'தேர்வு செய்யுங்கள்',Telugu:'ఎంచుకోండి',Kannada:'ಆಯ್ಕೆಮಾಡಿ',Malayalam:'തിരഞ്ഞെടുക്കുക',English:'Select'}[lang]||'Select')}return (OPTION_TEXT[lang]&&OPTION_TEXT[lang][value])||value}
 function voiceButton(name){return `<button type="button" class="mic" data-voice="${name}" title="${tr('speakAnswer')}" aria-label="${tr('speakAnswer')}" onclick="toggleVoice('${name}')">🎙️</button>`}
 function money(v){return '₹'+Number(v||0).toLocaleString('en-IN')};home();
</script></body></html>'''


# Minecraft-inspired presentation layer: original pixel styling and game
# terminology, with no external game assets or dependencies.
THEME_CSS = """
:root{--ink:#eef5e7;--muted:#b3c2aa;--line:#536b50;--purple:#7fc94d;--purple2:#263d27;--mint:#234c2e;--rose:#51272c;--gold:#4b421f}
body{background:linear-gradient(180deg,#17251a 0 24%,#263c24 24% 25%,#111812 25% 100%);color:var(--ink);font-family:"Courier New",monospace;image-rendering:pixelated}
body:before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.14;background:repeating-linear-gradient(0deg,transparent 0 7px,#d8f1c2 8px 9px),repeating-linear-gradient(90deg,transparent 0 7px,#d8f1c2 8px 9px);mix-blend-mode:overlay}
main{max-width:1120px}.brand{color:#d9e8ce;text-transform:uppercase;letter-spacing:.1em;text-shadow:3px 3px 0 #0c120d}.brand span{color:#8bd052}.shell{border-radius:0;border:4px solid #0b100c;box-shadow:0 0 0 4px #6a805d,12px 12px 0 #080b08;background:#18231a}.hero{background:linear-gradient(135deg,#203c24,#17241a 58%,#304d2a);border-bottom:4px solid #0b100c}.hero:after{content:"▦ ▦ ▦ ▦ ▦";display:block;color:#7eb45d;letter-spacing:18px;margin-top:28px;opacity:.7}.pill{border-radius:0;border:2px solid #9cd56f;background:#1c351e;color:#c9f1a4;text-transform:uppercase;letter-spacing:.06em}.lede,.question-sub,.note{color:var(--muted)}.body{background:linear-gradient(135deg,#17241a,#1d2d20)}h1,h2{font-family:"Courier New",monospace;text-shadow:3px 3px 0 #0d150e}h1{color:#e6f6d8}.language-grid{grid-template-columns:repeat(4,1fr)}.lang,.metric,.card{border-radius:0;border:3px solid #0b100c;box-shadow:inset 0 0 0 2px #6b825f,5px 5px 0 #0b100c}.lang{background:#2c432a;color:var(--ink)}.lang:hover,.lang.active{border-color:#b6ea86;background:#3b5a32;transform:translateY(-3px)}.lang small{color:#c0d0b8}.btn{border-radius:0;border:3px solid #0b100c;background:#70b842;color:#fff;box-shadow:inset 3px 3px 0 #a6e477,4px 4px 0 #0b100c;text-shadow:2px 2px 0 #315522;text-transform:uppercase;font-family:inherit}.btn:hover{background:#85ce52;transform:translate(1px,1px)}.btn.secondary{background:#556a54;color:#f0f8e9;box-shadow:inset 3px 3px 0 #81977b,4px 4px 0 #0b100c}.topline{color:#c2d4b9;text-transform:uppercase}.progress{height:18px;border:3px solid #0b100c;border-radius:0;background:#0c130d;box-shadow:inset 0 0 0 2px #354a35}.bar{background:repeating-linear-gradient(90deg,#6fbe43 0 14px,#8dde54 14px 18px);box-shadow:inset 0 3px 0 #b5ef82}.field input,.field select,.field textarea{border:2px solid #617b5d;border-radius:0;background:#0e1710;color:#edf9e8;box-shadow:inset 3px 3px 0 #071007;font-family:inherit}.field input:focus,.field select:focus,.field textarea:focus{outline:3px solid #a0df6e}.voice-toolbar{border-radius:0;border:2px solid #789d62;background:#1a301d;color:#c7d8bf}.mic{border:2px solid #0b100c;border-radius:0;background:#4e713f;color:#f2ffeb;box-shadow:inset 2px 2px 0 #8fb980,3px 3px 0 #0b100c}.mic.listening{background:#a6423e}.error{border-radius:0;border:2px solid #d56d5f;background:#4c2428;color:#ffd8d2}.loading{background:#17241a}.spinner{border-radius:0;border:4px solid #456143;border-top-color:#9be16e}.metric{background:#213321}.metric small{color:#b9cbb1;text-transform:uppercase}.metric strong{color:#f0f9e9}.decision{border-radius:0;border:3px solid #0b100c;background:#263e27;box-shadow:inset 0 0 0 2px #6b825f,5px 5px 0 #0b100c}.card{color:#f0f8e9}.card.best{background:var(--mint)}.card.average{background:var(--gold)}.card.worst{background:var(--rose)}.card p,.card ul{color:#e0ebd9}.card h3{color:#c5f39e;text-shadow:2px 2px 0 #102013}.insight{border-radius:0;border:3px solid #79a45f;border-left:8px solid #a4dc75;background:#233b25;color:#eef9e8}.hidden{display:none}@media(max-width:750px){.language-grid{grid-template-columns:repeat(2,1fr)}.shell{box-shadow:0 0 0 3px #6a805d,7px 7px 0 #080b08}}
"""
STAGE_CSS = """
.stage-screen{min-height:560px}.stage-map{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:34px}.stage-node{padding:12px 8px;text-align:center;border:2px solid #3f583e;background:#142016;opacity:.55}.stage-node.cleared{opacity:1;background:#203e24;border-color:#7ebd59}.stage-node.active{opacity:1;background:#3a5f32;border-color:#b5eb80;box-shadow:0 0 0 3px #162617,0 0 0 5px #77a85b}.stage-node span{display:block;font-size:26px}.stage-node small,.stage-node strong{display:block;font-size:11px;text-transform:uppercase}.stage-node strong{color:#dff3d3;margin-top:5px}.stage-banner{text-align:center;padding:42px 24px;border:4px solid #0b100c;background:linear-gradient(135deg,#284c2c,#162418);box-shadow:inset 0 0 0 3px #6a895e,8px 8px 0 #0b100c}.stage-icon{font-size:70px;line-height:1;margin:18px}.stage-banner h1{margin:0;font-size:42px;color:#e6f8d8}.stage-banner p{max-width:560px;margin:16px auto;color:#c5d6bc;font-size:17px;line-height:1.6}.stage-rule{display:inline-block;margin:10px 0 26px;padding:10px 15px;border:2px solid #657e5c;background:#142017;color:#b7d7a9;font-size:13px}.voxel-scene{position:relative;height:190px;margin-top:30px;overflow:hidden;border:4px solid #0b100c;background:linear-gradient(#73b8d5 0 58%,#8acb59 58% 72%,#4a8b3c 72% 100%);box-shadow:inset 0 -12px 0 #315d2f,8px 8px 0 #0b100c}.voxel-sun{position:absolute;right:12%;top:18px;width:42px;height:42px;background:#ffe27b;box-shadow:0 0 0 6px #f3c85a}.voxel-cloud{position:absolute;top:34px;left:16%;width:80px;height:18px;background:#e7f4ea;box-shadow:18px -12px 0 #e7f4ea,38px 2px 0 #e7f4ea}.voxel-hill{position:absolute;left:0;bottom:55px;width:52%;height:72px;background:#4a8e43;clip-path:polygon(0 100%,0 58%,12% 58%,12% 35%,26% 35%,26% 0,45% 0,45% 22%,61% 22%,61% 48%,78% 48%,78% 70%,100% 70%,100% 100%)}.voxel-ground{position:absolute;inset:auto 0 0;height:60px;background:repeating-linear-gradient(90deg,#5aa049 0 18px,#4c8b40 18px 36px);border-top:5px solid #367034}.voxel-tree{position:absolute;bottom:58px;width:28px;height:55px;background:#6c452d;box-shadow:0 -25px 0 #285e31,14px -36px 0 #34743a,-14px -34px 0 #3c8041}.voxel-tree.one{left:8%}.voxel-tree.two{right:25%;transform:scale(.78)}.voxel-player,.voxel-golem,.voxel-mob{position:absolute;z-index:3;bottom:52px;text-align:center;filter:drop-shadow(3px 4px 0 #1b351d)}.voxel-player{left:43%}.voxel-golem{right:10%}.voxel-mob{left:66%;bottom:48px}.voxel-player:before{content:'🧑';font-size:54px}.voxel-golem:before{content:'🗿';font-size:56px}.voxel-mob:before{content:'🐑';font-size:40px}
"""
HTML = HTML.replace("</style>", THEME_CSS + STAGE_CSS + "</style>")
SCENE = '<div class="voxel-scene" aria-label="Voxel Overworld scene"><div class="voxel-sun"></div><div class="voxel-cloud"></div><div class="voxel-hill"></div><div class="voxel-ground"></div><div class="voxel-tree one"></div><div class="voxel-tree two"></div><div class="voxel-player" title="Player"></div><div class="voxel-golem" title="Golem"></div><div class="voxel-mob" title="Mob"></div></div>'
HTML = HTML.replace('</p></div><div class="body">', '</p>' + SCENE + '</div><div class="body">', 1)
for _old, _new in (
    ("Sarv Gyani · Financial clarity", "Sarv Gyani · Overworld Finance"),
    ("sarv gyani · financial clarity", "sarv gyani · overworld finance"),
    ("financial clarity</div>", "overworld finance</div>"),
    ("Sarv Gyani · financial clarity", "Sarv Gyani · Overworld Finance"),
    ("AI-assisted · India-first", "⛏️ Overworld Finance · Sarvam powered"),
    ("Make money decisions with a little more clarity.", "Craft a smarter money decision."),
    ("A warm, structured conversation that understands your financial position, risk comfort, and the decision in front of you—then shows exactly three possible outcomes.", "Mine your financial resources, check your armor, and explore exactly three possible worlds before you build."),
    ("Choose your preferred language", "Choose your biome language"),
    ("Your assessment and Sarvam mentor will stay in this language.", "Your quest log and guide will stay in this language."),
    ("Meet your mentor →", "Spawn your guide →"),
    ("Your information is used only to generate this assessment in the current session. Do not enter account passwords, card numbers, or other secrets.", "Your inventory stays in this session. Keep your diamonds safe: never enter passwords, card numbers, or account secrets."),
    ("Financial discovery", "Quest log"),
    ("Your decision", "Build plan"),
    ("Question ", "Quest "),
    ("Read question aloud", "Read quest aloud"),
    ("Use the microphone beside any answer field to speak.", "Tap the mic on any slot to speak your answer."),
    ("Continue →", "Next quest →"),
    ("Analyze my decision", "Craft my decision map"),
    ("← Back", "← Previous quest"),
    ("Building your decision map…", "Crafting your decision map…"),
    ("Sarvam is preparing three consistent scenarios in your language.", "Your guide is smelting your numbers into three possible worlds."),
    ("Return to decision", "Return to build plan"),
    ("Your decision map ·", "Quest complete ·"),
    ("Financial health snapshot", "Player inventory snapshot"),
    ("Three possible outcomes", "Three possible worlds"),
    ("Final insight", "Guide's verdict"),
    ("DECISION UNDER REVIEW", "BUILD UNDER REVIEW"),
    ("Start a new assessment", "Start a new quest"),
    ("Cash flow:", "Resource flow:"),
    ("Assumptions:", "World assumptions:"),
    ("Risks:", "Mob risks:"),
    ("Monthly income", "💰 Income resources"),
    ("Monthly savings", "⛏️ Saved resources"),
    ("EMI burden", "🛡️ EMI armor"),
    ("Emergency fund", "❤️ Emergency hearts"),
    ("Savings ratio", "📦 Savings stack"),
    ("Debt-to-income", "⚔️ Debt load"),
    ("Net worth", "💎 Net worth"),
    ("Risk profile", "🧭 Risk class"),
):
    HTML = HTML.replace(_old, _new)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: Any, content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else (json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, HTML.encode("utf-8"), "text/html")
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/analyze":
            self._send(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            language = body.get("language", "English")
            answers = body.get("answers", {})
            if language not in LANGUAGES:
                raise ValueError("Unsupported language")
            if not isinstance(answers, dict) or not str(answers.get("decision", "")).strip():
                raise ValueError("The tenth question must contain a financial decision")
            profile = calculate_profile(answers)
            analysis = analyze_with_sarvam(language, answers, profile)
            analysis["disclaimer"] = DISCLAIMER
            analysis["financial_profile"] = {**profile, **analysis.get("financial_profile", {})}
            self._send(200, analysis)
        except (json.JSONDecodeError, ValidationError, ValueError, RuntimeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # Keep provider details server-side while returning a useful message.
            print(f"Analysis error: {exc}", file=sys.stderr)
            self._send(502, {"error": "Sarvam analysis is temporarily unavailable. Please try again."})

    def log_message(self, format: str, *args: Any) -> None:
        return


def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="Sarv Gyani", page_icon="⛏️", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');
        :root { --mc-night:#102018; --mc-panel:#1b2b1d; --mc-panel-2:#263e27; --mc-line:#71925f; --mc-green:#79c24a; --mc-lime:#b6ec7c; --mc-text:#eff8e8; --mc-muted:#c1d4b7; }
        .stApp {
            background:
                linear-gradient(rgba(12,24,15,.83),rgba(12,24,15,.88)),
                repeating-linear-gradient(0deg,rgba(255,255,255,.025) 0 2px,transparent 2px 12px),
                linear-gradient(135deg,#263f68 0 34%,#5d9cbd 34% 48%,#6da84b 48% 64%,#2d6332 64% 100%) !important;
            color:var(--mc-text);
        }
        [data-testid="stHeader"] { background:transparent; }
        [data-testid="stToolbar"] { visibility:hidden; }
        .block-container { max-width:1100px; padding-top:2.4rem; padding-bottom:4rem; }
        h1,h2,h3 { font-family:'Press Start 2P','Courier New',monospace !important; color:#f0ffd9 !important; text-shadow:4px 4px 0 #0a120b; letter-spacing:.02em; }
        h1 { font-size:clamp(1.35rem,4vw,2.8rem) !important; line-height:1.35 !important; }
        h2 { font-size:1.25rem !important; line-height:1.5 !important; }
        h3 { font-size:1rem !important; line-height:1.5 !important; }
        p, label, [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p { color:var(--mc-muted) !important; font-family:'VT323','Courier New',monospace !important; font-size:1.25rem !important; }
        .mc-scene { position:relative; height:150px; margin:1rem 0 1.5rem; overflow:hidden; border:4px solid #0b120b; box-shadow:8px 8px 0 #080d08, inset 0 0 0 3px #71925f; background:linear-gradient(#5c9fc3 0 56%,#8bc95d 56% 70%,#3d7d38 70%); }
        .mc-scene:after { content:''; position:absolute; inset:auto 0 0; height:42px; background:repeating-linear-gradient(90deg,#4e913f 0 18px,#3b7835 18px 36px); border-top:5px solid #285c2b; }
        .mc-sun { position:absolute; right:10%; top:22px; width:38px; height:38px; background:#ffe98a; box-shadow:0 0 0 6px #edcb5b; }
        .mc-cloud { position:absolute; left:14%; top:32px; width:70px; height:16px; background:#edf8ed; box-shadow:18px -10px 0 #edf8ed,38px 2px 0 #edf8ed; }
        .mc-tree { position:absolute; bottom:43px; width:22px; height:52px; background:#68462c; z-index:2; box-shadow:0 -23px 0 #286332,14px -32px 0 #34753b,-12px -31px 0 #3f8444; }
        .mc-tree.one { left:8%; } .mc-tree.two { right:24%; transform:scale(.8); }
        .mc-mob,.mc-golem,.mc-player { position:absolute; bottom:37px; z-index:3; font-size:43px; filter:drop-shadow(3px 4px 0 #1b351d); }
        .mc-player { left:42%; } .mc-golem { right:9%; } .mc-mob { left:65%; font-size:34px; }
        .mc-quest-banner { display:flex; align-items:center; gap:14px; padding:14px 18px; margin:1rem 0; background:linear-gradient(90deg,#294b2c,#1b301e); border:3px solid #0b120b; box-shadow:inset 0 0 0 2px #71925f,5px 5px 0 #080d08; color:#eaffd7; font-family:'Press Start 2P','Courier New',monospace; font-size:.75rem; line-height:1.7; }
        .mc-quest-banner .icon { font-size:1.7rem; }
        .stProgress > div > div > div > div { background:repeating-linear-gradient(90deg,#69b943 0 14px,#a4e870 14px 18px) !important; }
        div[data-baseweb="select"] > div, input, textarea { background:#102016 !important; color:#eff8e8 !important; border:2px solid #6c935d !important; border-radius:0 !important; box-shadow:inset 3px 3px 0 #081008 !important; font-family:'VT323','Courier New',monospace !important; font-size:1.25rem !important; }
        div[data-baseweb="select"] > div:focus-within, input:focus, textarea:focus { border-color:#b7ee7d !important; box-shadow:0 0 0 3px #86c95b !important; }
        .stButton > button { min-height:3rem; border:3px solid #0b120b !important; border-radius:0 !important; background:#6bb747 !important; color:#f5ffe9 !important; box-shadow:inset 3px 3px 0 #a9e87d,5px 5px 0 #080d08 !important; font-family:'Press Start 2P','Courier New',monospace !important; font-size:.7rem !important; text-shadow:2px 2px 0 #315522; }
        .stButton > button:hover { background:#83d058 !important; transform:translate(1px,1px); }
        [data-testid="stMetric"] { background:#1d3420; border:3px solid #0b120b; box-shadow:inset 0 0 0 2px #71925f,5px 5px 0 #080d08; padding:1rem; }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#eff8e8 !important; font-family:'VT323','Courier New',monospace !important; }
        [data-testid="stAlert"] { border-radius:0; border:3px solid #71925f; background:#213a23; color:#eff8e8; }
        hr { border-color:#71925f !important; }
        </style>
        <div class="mc-scene" aria-label="Minecraft Overworld scene">
            <span class="mc-sun"></span><span class="mc-cloud"></span>
            <span class="mc-tree one"></span><span class="mc-tree two"></span>
            <span class="mc-player">🧑</span><span class="mc-mob">🐑</span><span class="mc-golem">🗿</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if "answers" not in st.session_state:
        st.session_state.answers = {}
    if "step" not in st.session_state:
        st.session_state.step = 0
    if "language" not in st.session_state:
        st.session_state.language = "English"

    language = st.selectbox("Language", list(LANGUAGES), key="language")
    ui = STREAMLIT_UI.get(language, {})
    labels = ui.get("fields", {})
    options = ui.get("options", {})

    def label(key: str, fallback: str) -> str:
        return labels.get(key, fallback)

    def option(value: str) -> str:
        return options.get(value, value)

    st.title(ui.get("title", "Sarv Gyani · Overworld Finance"))
    st.caption(ui.get("caption", "AI-assisted financial decision support powered by Sarvam"))
    answers = st.session_state.answers
    step = st.session_state.step

    questions = [
        ("age", "Age and life stage", "age", "marital_status", "dependents"),
        ("income", "Monthly income", "monthly_income", "additional_income", "income_stability"),
        ("expenses", "Monthly expenses", "household", "housing", "education"),
        ("assets", "Savings and assets", "savings", "fd", "mutual_funds"),
        ("liabilities", "Existing liabilities", "debt_status", "home_balance", "home_emi"),
        ("emergency", "Emergency fund", "emergency_savings", "health_insurance", "life_insurance"),
        ("goals", "Financial goals", "goals", None, None),
        ("risk", "Risk appetite", "experience", "loss_reaction", "market_comfort"),
        ("flexibility", "Flexibility", "job_security", "income_change", "large_expenses"),
        ("decision", "The decision", "decision", None, None),
    ]

    question_key, default_title, field1, field2, field3 = questions[step]
    title = ui.get("questions", {}).get(question_key, default_title)
    stage_icons = ["🌱", "⛏️", "🛡️", "🧰", "🔥"]
    st.markdown(
        f'<div class="mc-quest-banner"><span class="icon">{stage_icons[min(step // 2, 4)]}</span>'
        f'<span>{ui.get("stage", "STAGE")} {min(step // 2 + 1, 5)} · '
        f'{ui.get("quest", "QUEST")} {step + 1}/10<br>{title}</span></div>',
        unsafe_allow_html=True,
    )
    st.progress((step + 1) / 10)
    st.subheader(f"{step + 1}/10 · {title}")

    if step == 0:
        answers["age"] = st.number_input(label("age", "Age"), min_value=0, value=int(answers.get("age", 0)), key="field_age")
        marital_options = ["", "Single", "Married", "Other"]
        answers["marital_status"] = st.selectbox(label("marital_status", "Marital status"), marital_options, index=max(0, marital_options.index(str(answers.get("marital_status", ""))) if str(answers.get("marital_status", "")) in marital_options else 0), format_func=option, key="field_marital_status")
        answers["dependents"] = st.number_input(label("dependents", "Dependents"), min_value=0, value=int(answers.get("dependents", 0)), key="field_dependents")
    elif step == 1:
        answers["monthly_income"] = st.number_input(label("monthly_income", "Monthly take-home income (₹)"), min_value=0.0, value=float(answers.get("monthly_income", 0)), key="field_monthly_income")
        answers["additional_income"] = st.number_input(label("additional_income", "Additional monthly income (₹)"), min_value=0.0, value=float(answers.get("additional_income", 0)), key="field_additional_income")
        income_options = ["Fixed", "Variable", "Seasonal", "Uncertain"]
        answers["income_stability"] = st.selectbox(label("income_stability", "Income stability"), income_options, format_func=option, key="field_income_stability")
    elif step == 2:
        for key, fallback in [("household", "Household"), ("housing", "Housing"), ("education", "Education")]:
            answers[key] = st.number_input(label(key, f"{fallback} expenses (₹)"), min_value=0.0, value=float(answers.get(key, 0)), key=f"field_{key}")
    elif step == 3:
        for key, fallback in [("savings", "Savings"), ("fd", "FD/RD"), ("mutual_funds", "Mutual funds")]:
            answers[key] = st.number_input(label(key, f"{fallback} (₹)"), min_value=0.0, value=float(answers.get(key, 0)), key=f"field_{key}")
    elif step == 4:
        debt_options = ["No", "Yes"]
        answers["debt_status"] = st.selectbox(label("debt_status", "Existing debt?"), debt_options, index=debt_options.index(str(answers.get("debt_status", "No"))) if str(answers.get("debt_status", "No")) in debt_options else 0, format_func=option, key="field_debt_status")
        answers["home_balance"] = st.number_input(label("home_balance", "Home loan balance (₹)"), min_value=0.0, value=float(answers.get("home_balance", 0)), key="field_home_balance")
        answers["home_emi"] = st.number_input(label("home_emi", "Home loan EMI (₹)"), min_value=0.0, value=float(answers.get("home_emi", 0)), key="field_home_emi")
    elif step == 5:
        answers["emergency_savings"] = st.number_input(label("emergency_savings", "Emergency savings (₹)"), min_value=0.0, value=float(answers.get("emergency_savings", 0)), key="field_emergency_savings")
        yes_no = ["Yes", "No"]
        answers["health_insurance"] = st.selectbox(label("health_insurance", "Health insurance"), yes_no, format_func=option, key="field_health_insurance")
        answers["life_insurance"] = st.selectbox(label("life_insurance", "Life insurance"), yes_no, format_func=option, key="field_life_insurance")
    elif step == 6:
        answers["goals"] = st.text_area(label("goals", "Your financial goals"), value=str(answers.get("goals", "")), key="field_goals")
    elif step == 7:
        experience_options = ["None", "Some", "Experienced"]
        loss_options = ["Panic and sell", "Wait and review", "Invest more if fundamentals are sound"]
        comfort_options = ["Low", "Medium", "High"]
        answers["experience"] = st.selectbox(label("experience", "Investment experience"), experience_options, format_func=option, key="field_experience")
        answers["loss_reaction"] = st.selectbox(label("loss_reaction", "If an investment fell 20%"), loss_options, format_func=option, key="field_loss_reaction")
        answers["market_comfort"] = st.selectbox(label("market_comfort", "Market comfort"), comfort_options, format_func=option, key="field_market_comfort")
    elif step == 8:
        security_options = ["Low", "Medium", "High"]
        change_options = ["Decrease", "Stay similar", "Increase", "Uncertain"]
        answers["job_security"] = st.selectbox(label("job_security", "Job security"), security_options, format_func=option, key="field_job_security")
        answers["income_change"] = st.selectbox(label("income_change", "Expected income change"), change_options, format_func=option, key="field_income_change")
        answers["large_expenses"] = st.number_input(label("large_expenses", "Expected large expenses (₹)"), min_value=0.0, value=float(answers.get("large_expenses", 0)), key="field_large_expenses")
    else:
        answers["decision"] = st.text_area(label("decision", "What decision are you considering?"), value=str(answers.get("decision", "")), key="field_decision")

    cols = st.columns([1, 1])
    with cols[0]:
        if st.button(ui.get("previous", "Previous"), disabled=step == 0, key="previous_button"):
            st.session_state.step -= 1
            st.rerun()
    with cols[1]:
        if step < 9:
            if st.button(ui.get("continue", "Continue"), type="primary", key="continue_button"):
                st.session_state.step += 1
                st.rerun()
        elif st.button(ui.get("analyze", "Analyze my decision"), type="primary", key="analyze_button"):
            if not str(answers.get("decision", "")).strip():
                st.error(ui.get("missing_decision", "Please describe the decision you are considering."))
            else:
                try:
                    api_key = _api_key_from_streamlit(st)
                    os.environ["SARVAM_API_KEY"] = api_key
                    profile = calculate_profile(answers)
                    result = analyze_with_sarvam(language, answers, profile)
                    result["disclaimer"] = DISCLAIMER
                    st.session_state.analysis_result = result
                    st.session_state.analysis_profile = profile
                    st.session_state.analysis_language = language
                    st.session_state.multilingual_pdf = None
                except Exception as exc:
                    st.error(str(exc))

    if step == 9 and st.session_state.get("analysis_result"):
        saved_result = st.session_state.analysis_result
        saved_profile = st.session_state.analysis_profile
        saved_language = st.session_state.get("analysis_language", language)
        st.subheader(ui.get("snapshot", "Financial health snapshot"))
        st.metric(ui.get("monthly_savings", "Monthly savings"), money(saved_profile["monthly_savings"]))
        st.metric(ui.get("emergency_fund", "Emergency fund"), f"{money(saved_profile['emergency_fund'])} ({saved_profile['emergency_fund_months']} months)")
        st.metric(ui.get("debt_income", "Debt-to-income"), f"{saved_profile['debt_to_income_ratio']}%")
        st.metric(ui.get("risk_profile", "Risk profile"), saved_profile["risk_profile"])
        for scenario in saved_result["scenarios"]:
            st.markdown(f"### {scenario['type'].replace('_', ' ')}")
            st.write(scenario["description"])
            st.write(scenario["financial_impact"])
            st.caption(ui.get("cash_flow", "Cash flow: ") + scenario["monthly_cash_flow_impact"])
        st.info(saved_result["final_insight"])
        st.caption(saved_result["disclaimer"])
        st.divider()
        st.caption(ui.get("pdf_help", "The PDF will contain one translated outcome section for every supported language."))
        if st.button(ui.get("pdf_button", "Generate multilingual PDF"), key="generate_multilingual_pdf"):
            try:
                api_key = _api_key_from_streamlit(st)
                with st.status(ui.get("pdf_button", "Generate multilingual PDF"), expanded=True) as status:
                    pdf_bytes = create_multilingual_outcome_pdf(
                        saved_result,
                        saved_profile,
                        answers,
                        saved_language,
                        api_key,
                        progress=st.write,
                    )
                    st.session_state.multilingual_pdf = pdf_bytes
                    status.update(label=ui.get("pdf_ready", "Your multilingual PDF is ready."), state="complete")
            except Exception as exc:
                st.error(f"PDF generation failed: {exc}")
        if st.session_state.get("multilingual_pdf"):
            st.success(ui.get("pdf_ready", "Your multilingual PDF is ready."))
            st.download_button(
                label=ui.get("pdf_ready", "Download multilingual PDF"),
                data=st.session_state.multilingual_pdf,
                file_name="sarv_gyani_multilingual_outcome.pdf",
                mime="application/pdf",
                key="download_multilingual_pdf",
            )


def main() -> None:
    load_local_env()
    try:
        import streamlit as st
        from streamlit.runtime import exists
        if exists():
            run_streamlit_app()
            return
    except Exception:
        pass
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Sarv Gyani running at http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Sarv Gyani")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
