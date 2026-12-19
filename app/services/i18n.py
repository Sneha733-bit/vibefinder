"""Multilingual registry, query normalization, and deterministic backend translations."""

from __future__ import annotations

import logging
import re
from typing import Dict, Optional, Tuple

from app.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "en"

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "en": {"code": "en", "name": "English", "native_name": "English"},
    "kn": {"code": "kn", "name": "Kannada", "native_name": "ಕನ್ನಡ"},
    "hi": {"code": "hi", "name": "Hindi", "native_name": "हिन्दी"},
    "ta": {"code": "ta", "name": "Tamil", "native_name": "தமிழ்"},
    "te": {"code": "te", "name": "Telugu", "native_name": "తెలుగు"},
    "ml": {"code": "ml", "name": "Malayalam", "native_name": "മലയാളം"},
    "mr": {"code": "mr", "name": "Marathi", "native_name": "मराठी"},
    "bn": {"code": "bn", "name": "Bengali", "native_name": "বাংলা"},
}


def normalize_language(lang: Optional[str]) -> str:
    """Validate and normalize language code, falling back safely to 'en'."""
    if not lang:
        return DEFAULT_LANGUAGE
    cleaned = str(lang).strip().lower().split("-")[0].split("_")[0]
    return cleaned if cleaned in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


def get_language_name(lang: Optional[str]) -> str:
    code = normalize_language(lang)
    return SUPPORTED_LANGUAGES[code]["name"]


# Deterministic multilingual dining & greeting lexicon for offline/zero-cost intent recognition
MULTILINGUAL_DINING_TERMS: Dict[str, str] = {
    # Kannada
    "ರೆಸ್ಟೋರೆಂಟ್": "restaurant", "ಊಟ": "food meal", "ಒಳ್ಳೆಯ": "good",
    "ಸುಂದರವಾದ": "beautiful", "ವಾತಾವರಣ": "ambience", "ಹುಡುಕಿ": "find",
    "ಹುಟ್ಟುಹಬ್ಬ": "birthday", "ಕುಟುಂಬ": "family", "ರೋಮ್ಯಾಂಟಿಕ್": "romantic",
    "ಬಜೆಟ್": "budget", "ಸೇವೆ": "service", "ಶಾಂತ": "peaceful quiet",
    # Hindi
    "रेस्टोरेंट": "restaurant", "खाना": "food", "खाने": "food", "अच्छे": "good",
    "अच्छा": "good", "सुंदर": "beautiful", "माहौल": "ambience", "खोजें": "find",
    "जन्मदिन": "birthday", "परिवार": "family", "रोमांटिक": "romantic",
    "बजट": "budget", "सेवा": "service", "शांत": "peaceful quiet",
    # Tamil
    "உணவகம்": "restaurant", "உணவகத்தைக்": "restaurant", "உணவு": "food",
    "உணவும்": "food", "நல்ல": "good", "அழகான": "beautiful",
    "சூழல்": "ambience", "சூழலும்": "ambience", "கண்டுபிடிக்கவும்": "find",
    "பிறந்தநாள்": "birthday", "குடும்பம்": "family", "பட்ஜெட்": "budget",
    # Telugu
    "రెస్టారెంట్": "restaurant", "భోజనం": "food meal", "ఆహారం": "food",
    "మంచి": "good", "అందమైన": "beautiful", "వాతావరణం": "ambience",
    "కనుగొనండి": "find", "పుట్టినరోజు": "birthday", "కుటుంబం": "family",
    # Malayalam
    "റസ്റ്റോറന്റ്": "restaurant", "ഭക്ഷണം": "food", "നല്ല": "good",
    "മനോഹരമായ": "beautiful", "അന്തരീക്ഷം": "ambience", "കണ്ടെത്തുക": "find",
    "കുടുംബം": "family", "ജന്മദിനം": "birthday",
    # Marathi
    "रेस्टॉरंट": "restaurant", "जेवण": "food meal", "चांगले": "good",
    "सुंदर": "beautiful", "वातावरण": "ambience", "शोधा": "find",
    "वाढदिवस": "birthday", "कुटुंब": "family",
    # Bengali
    "রেস্টুরেন্ট": "restaurant", "খাবার": "food", "ভালো": "good",
    "সুন্দর": "beautiful", "পরিবেশ": "ambience", "খুঁজুন": "find",
    "জন্মদিন": "birthday", "পরিবার": "family",
}

MULTILINGUAL_GREETINGS: Tuple[str, ...] = (
    "ನಮಸ್ಕಾರ", "ನಮಸ್ತೆ",
    "नमस्ते", "नमस्कार", "हाय", "हेलो",
    "வணக்கம்", "ஹலோ",
    "నమస్కారం", "హలో",
    "നമസ്കാരം", "ഹലോ",
    "নমস্কার", "হ্যালো",
)


def contains_multilingual_dining_intent(query: str) -> bool:
    """Return True if query contains known non-English dining/food/ambience vocabulary."""
    q = (query or "").strip()
    return any(term in q for term in MULTILINGUAL_DINING_TERMS)


def is_multilingual_greeting(query: str) -> bool:
    """Return True for standalone non-English greetings."""
    cleaned = re.sub(r"[!?.,।\s]+", " ", (query or "").strip()).strip()
    return cleaned in MULTILINGUAL_GREETINGS


_TRANSLATION_GROQ_CLIENT = None


def translate_query_to_english_for_retrieval(
    query: str,
    language: str,
    settings: Optional[Settings] = None,
) -> str:
    """Produce an English semantic search query for ChromaDB without altering user_query."""
    clean = (query or "").strip()
    if not clean:
        return ""
    if clean.isascii():
        return clean

    # 1. Deterministic lexicon mapping first (0 ms; covers common Indian-script dining queries)
    mapped_tokens = list(
        dict.fromkeys(eng for term, eng in MULTILINGUAL_DINING_TERMS.items() if term in clean)
    )
    if len(mapped_tokens) >= 2 or (mapped_tokens and (settings is None or not settings.is_groq_configured)):
        return " ".join(mapped_tokens)

    # 2. If Groq is configured and lexicon coverage is sparse, translate concisely
    if settings is not None and settings.is_groq_configured:
        global _TRANSLATION_GROQ_CLIENT
        try:
            from groq import Groq

            if _TRANSLATION_GROQ_CLIENT is None:
                api_key = settings.GROQ_API_KEY.get_secret_value() if settings.GROQ_API_KEY else ""
                _TRANSLATION_GROQ_CLIENT = Groq(
                    api_key=api_key,
                    timeout=min(settings.GROQ_TIMEOUT_SECONDS, 4.0),
                    max_retries=0,
                )
            resp = _TRANSLATION_GROQ_CLIENT.chat.completions.create(
                model=settings.GROQ_MODEL,
                temperature=0.0,
                max_tokens=60,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Translate the user's restaurant search query into concise English keywords "
                            "for semantic search. Return ONLY the English text, no explanation."
                        ),
                    },
                    {"role": "user", "content": clean},
                ],
            )
            translated = (resp.choices[0].message.content or "").strip()
            if translated:
                return translated
        except Exception as exc:
            logger.warning("Groq query translation fallback to lexicon (%s): %s", language, exc)

    return " ".join(mapped_tokens) if mapped_tokens else clean


BACKEND_MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "greeting": "Hey there! 👋 Welcome to VibeFinder! Tell me what kind of food, mood, budget, or occasion you have in mind, and I'll find the best spots for you.",
        "help": "I can help you discover restaurants by vibe, cuisine, occasion, budget, or location! Try asking for a cozy dinner, birthday spot, or use the Occasion Explorer and Filters.",
        "out_of_domain": "That sounds interesting! 😊 I'm designed to help you discover restaurants. Tell me your preferred cuisine, budget, location or dining occasion, and I'll help you find the right place!",
        "no_matches": "We couldn't find a restaurant matching your preferences right now. Try changing your cuisine, budget, location or dining experience.",
        "insufficient_evidence": "Insufficient evidence",
        "food_pos": "Customer reviews consistently praise food taste, freshness, and quality.",
        "food_mixed": "Mostly positive food feedback with minor quality or portion cautions.",
        "food_neg": "Mixed to negative food feedback reported in customer reviews.",
        "exp_pleasant": "pleasant ambience",
        "exp_mixed_amb": "mixed/noisy ambience",
        "exp_good_srv": "attentive service",
        "exp_caution_srv": "service/wait-time cautions",
        "exp_clean": "clean setting",
        "exp_dirty": "cleanliness concerns",
        "exp_summary": "Review evidence highlights {parts}.",
        "val_pos": "Reviews highlight strong value for money.",
        "val_neg": "Some reviews note high pricing relative to portion or experience.",
        "val_cost": "Approximate cost for two is ₹{cost}.",
        "ver_ok": "Evidence verified against retrieved restaurant reviews.",
        "ver_conflict": "Evidence verified with conflicting review signals.",
        "ver_none": "Insufficient evidence: no verified customer review excerpts retrieved.",
        "rank_summary": "Ranked with score {score}/5 ({highlights}; confidence {conf:.2f}).",
        "rank_conflict_note": " Note: customer reviews contain mixed opinions.",
        "chat_intro": "Here are the top evidence-grounded matches I found:",
        "chat_cmp_intro": "Here is the Multi-Agent Review Intelligence comparison:",
    },
    "kn": {
        "greeting": "ನಮಸ್ಕಾರ! 👋 VibeFinder ಗೆ ಸ್ವಾಗತ! ನಿಮಗೆ ಇಷ್ಟವಾದ ಆಹಾರ, ವಾತಾವರಣ, ಬಜೆಟ್ ಅಥವಾ ವಿಶೇಷ ಸಂದರ್ಭವನ್ನು ತಿಳಿಸಿ, ನಾನು ಉತ್ತಮ ರೆಸ್ಟೋರೆಂಟ್‌ಗಳನ್ನು ಹುಡುಕುತ್ತೇನೆ.",
        "help": "ವಾತಾವರಣ, ಆಹಾರ ಶೈಲಿ, ಸಂದರ್ಭ, ಬಜೆಟ್ ಅಥವಾ ಸ್ಥಳದ ಆಧಾರದ ಮೇಲೆ ಉತ್ತಮ ರೆಸ್ಟೋರೆಂಟ್‌ಗಳನ್ನು ಹುಡುಕಲು ನಾನು ಸಹಾಯ ಮಾಡುತ್ತೇನೆ!",
        "out_of_domain": "ಅದು ಆಸಕ್ತಿದಾಯಕವಾಗಿದೆ! 😊 ನಾನು ರೆಸ್ಟೋರೆಂಟ್‌ಗಳನ್ನು ಹುಡುಕಲು ಸಹಾಯ ಮಾಡುವ ಸಹಾಯಕ. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಇಷ್ಟದ ಆಹಾರ, ಬಜೆಟ್, ಸ್ಥಳ ಅಥವಾ ಸಂದರ್ಭವನ್ನು ತಿಳಿಸಿ!",
        "no_matches": "ನಿಮ್ಮ ಆದ್ಯತೆಗಳಿಗೆ ಹೊಂದಿಕೆಯಾಗುವ ರೆಸ್ಟೋರೆಂಟ್ ಸದ್ಯಕ್ಕೆ ಸಿಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಆಹಾರ ಶೈಲಿ, ಬಜೆಟ್ ಅಥವಾ ಸ್ಥಳವನ್ನು ಬದಲಾಯಿಸಿ ಪ್ರಯತ್ನಿಸಿ.",
        "insufficient_evidence": "ಸಾಕಷ್ಟು ಪುರಾವೆಗಳಿಲ್ಲ",
        "food_pos": "ಗ್ರಾಹಕರ ವಿಮರ್ಶೆಗಳು ಆಹಾರದ ರುಚಿ, ತಾಜಾತನ ಮತ್ತು ಗುಣಮಟ್ಟವನ್ನು ನಿರಂತರವಾಗಿ ಪ್ರಶಂಸಿಸುತ್ತವೆ.",
        "food_mixed": "ಹೆಚ್ಚಾಗಿ ಉತ್ತಮ ಆಹಾರ ಪ್ರತಿಕ್ರಿಯೆ ಇದೆ, ಆದರೆ ಸಣ್ಣ ಗುಣಮಟ್ಟದ ಎಚ್ಚರಿಕೆಗಳಿವೆ.",
        "food_neg": "ಗ್ರಾಹಕರ ವಿಮರ್ಶೆಗಳಲ್ಲಿ ಆಹಾರದ ಬಗ್ಗೆ ಮಿಶ್ರ ಅಥವಾ ನಕಾರಾತ್ಮಕ ಪ್ರತಿಕ್ರಿಯೆ ಇದೆ.",
        "exp_pleasant": "ಆಹ್ಲಾದಕರ ವಾತಾವರಣ",
        "exp_mixed_amb": "ಮಿಶ್ರ/ಗದ್ದಲದ ವಾತಾವರಣ",
        "exp_good_srv": "ಉತ್ತಮ ಮತ್ತು ಗಮನಿಸುವ ಸೇವೆ",
        "exp_caution_srv": "ಸೇವೆ/ಕಾಯುವ ಸಮಯದ ಎಚ್ಚರಿಕೆ",
        "exp_clean": "ಸ್ವಚ್ಛವಾದ ಪರಿಸರ",
        "exp_dirty": "ಸ್ವಚ್ಛತೆಯ ಬಗ್ಗೆ ಕಾಳಜಿ",
        "exp_summary": "ವಿಮರ್ಶೆ ಪುರಾವೆಗಳು {parts} ಅನ್ನು ತೋರಿಸುತ್ತವೆ.",
        "val_pos": "ವಿಮರ್ಶೆಗಳು ಹಣಕ್ಕೆ ತಕ್ಕ ಉತ್ತಮ ಮೌಲ್ಯವನ್ನು ಸೂಚಿಸುತ್ತವೆ.",
        "val_neg": "ಕೆಲವು ವಿಮರ್ಶೆಗಳು ಬೆಲೆಗೆ ಹೋಲಿಸಿದರೆ ಪ್ರಮಾಣ ಅಥವಾ ಅನುಭವ ಕಡಿಮೆ ಎಂದು ಹೇಳುತ್ತವೆ.",
        "val_cost": "ಇಬ್ಬರಿಗೆ ಅಂದಾಜು ವೆಚ್ಚ ₹{cost}.",
        "ver_ok": "ಪಡೆದ ರೆಸ್ಟೋರೆಂಟ್ ವಿಮರ್ಶೆಗಳ ಆಧಾರದ ಮೇಲೆ ಪುರಾವೆ ದೃಢೀಕರಿಸಲಾಗಿದೆ.",
        "ver_conflict": "ವಿಭಿನ್ನ ಅಭಿಪ್ರಾಯಗಳೊಂದಿಗೆ ಪುರಾವೆ ದೃಢೀಕರಿಸಲಾಗಿದೆ.",
        "ver_none": "ಸಾಕಷ್ಟು ಪುರಾವೆಗಳಿಲ್ಲ: ಪರಿಶೀಲಿಸಿದ ಗ್ರಾಹಕ ವಿಮರ್ಶೆಗಳು ಲಭ್ಯವಿಲ್ಲ.",
        "rank_summary": "ಅಂಕ {score}/5 ({highlights}; ವಿಶ್ವಾಸಾರ್ಹತೆ {conf:.2f}) ಆಧಾರದ ಮೇಲೆ ಶ್ರೇಣೀಕರಿಸಲಾಗಿದೆ.",
        "rank_conflict_note": " ಗಮನಿಸಿ: ಗ್ರಾಹಕರ ವಿಮರ್ಶೆಗಳಲ್ಲಿ ಮಿಶ್ರ ಅಭಿಪ್ರಾಯಗಳಿವೆ.",
        "chat_intro": "ನಿಮ್ಮ ಆದ್ಯತೆಗಳಿಗೆ ಹೊಂದಿಕೆಯಾಗುವ ಪ್ರಮುಖ ರೆಸ್ಟೋರೆಂಟ್‌ಗಳು ಇಲ್ಲಿವೆ:",
        "chat_cmp_intro": "ಬಹು-ಏಜೆಂಟ್ ವಿಮರ್ಶೆ ವಿಶ್ಲೇಷಣೆಯ ಹೋಲಿಕೆ ಇಲ್ಲಿವೆ:",
    },
    "hi": {
        "greeting": "नमस्ते! 👋 VibeFinder में आपका स्वागत है! बताइए आप किस तरह का खाना, माहौल, बजट या अवसर ढूंढ रहे हैं, मैं आपके लिए बेहतरीन रेस्टोरेंट खोजता हूँ।",
        "help": "मैं आपको माहौल, व्यंजन, अवसर, बजट या स्थान के आधार पर बेहतरीन रेस्टोरेंट खोजने में मदद कर सकता हूँ!",
        "out_of_domain": "यह दिलचस्प है! 😊 मैं आपको रेस्टोरेंट खोजने में मदद करने के लिए बना हूँ। कृपया अपना पसंदीदा व्यंजन, बजट, स्थान या अवसर बताएं!",
        "no_matches": "अभी आपकी पसंद से मेल खाने वाला कोई रेस्टोरेंट नहीं मिला। कृपया व्यंजन, बजट, स्थान या अनुभव बदलकर फिर प्रयास करें।",
        "insufficient_evidence": "पर्याप्त प्रमाण नहीं",
        "food_pos": "ग्राहक समीक्षाओं में भोजन के स्वाद, ताजगी और गुणवत्ता की लगातार प्रशंसा की गई है।",
        "food_mixed": "भोजन के बारे में अधिकतर सकारात्मक प्रतिक्रिया है, साथ ही कुछ छोटे सुझाव भी हैं।",
        "food_neg": "ग्राहक समीक्षाओं में भोजन को लेकर मिश्रित या नकारात्मक प्रतिक्रिया मिली है।",
        "exp_pleasant": "सुखद माहौल",
        "exp_mixed_amb": "मिश्रित/शोर वाला माहौल",
        "exp_good_srv": "सजग और विनम्र सेवा",
        "exp_caution_srv": "सेवा/प्रतीक्षा समय की चेतावनी",
        "exp_clean": "साफ-सुथरा वातावरण",
        "exp_dirty": "सफाई से जुड़ी चिंता",
        "exp_summary": "समीक्षा प्रमाण {parts} को दर्शाते हैं।",
        "val_pos": "समीक्षाएँ पैसे के अनुसार बेहतरीन मूल्य बताती हैं।",
        "val_neg": "कुछ समीक्षाओं में कीमत के मुकाबले मात्रा या अनुभव कम बताया गया है।",
        "val_cost": "दो लोगों के लिए अनुमानित खर्च ₹{cost} है।",
        "ver_ok": "प्राप्त रेस्टोरेंट समीक्षाओं से प्रमाण सत्यापित किए गए हैं।",
        "ver_conflict": "परस्पर विरोधी समीक्षा संकेतों के साथ प्रमाण सत्यापित।",
        "ver_none": "पर्याप्त प्रमाण नहीं: कोई सत्यापित ग्राहक समीक्षा उपलब्ध नहीं है।",
        "rank_summary": "स्कोर {score}/5 ({highlights}; विश्वास {conf:.2f}) के साथ रैंक किया गया।",
        "rank_conflict_note": " नोट: ग्राहक समीक्षाओं में मिश्रित राय शामिल हैं।",
        "chat_intro": "यहाँ आपके लिए सबसे उपयुक्त रेस्टोरेंट विकल्प हैं:",
        "chat_cmp_intro": "यहाँ मल्टी-एजेंट समीक्षा विश्लेषण तुलना है:",
    },
    "ta": {
        "greeting": "வணக்கம்! 👋 VibeFinder-க்கு நல்வரவு! நீங்கள் விரும்பும் உணவு, சூழல், பட்ஜெட் அல்லது நிகழ்வை சொல்லுங்கள், சிறந்த உணவகங்களைக் கண்டறிகிறேன்.",
        "help": "உணவு வகை, சூழல், நிகழ்வு, பட்ஜெட் அல்லது இடத்தின் அடிப்படையில் சிறந்த உணவகங்களைக் கண்டறிய நான் உதவுவேன்!",
        "out_of_domain": "அது சுவாரஸ்யமாக உள்ளது! 😊 நான் உணவகங்களைக் கண்டறிய உதவுவதற்காக வடிவமைக்கப்பட்டுள்ளேன். உங்கள் விருப்பமான உணவு, பட்ஜெட் அல்லது இடத்தைச் சொல்லுங்கள்!",
        "no_matches": "உங்கள் விருப்பங்களுக்குப் பொருந்தும் உணவகம் இப்போது கிடைக்கவில்லை. உணவு வகை, பட்ஜெட் அல்லது இடத்தை மாற்றி முயற்சிக்கவும்.",
        "insufficient_evidence": "போதிய சான்றுகள் இல்லை",
        "food_pos": "வாடிக்கையாளர் மதிப்புரைகள் உணவின் சுவை, புத்துணர்ச்சி மற்றும் தரத்தைப் பாராட்டுகின்றன.",
        "food_mixed": "உணவு குறித்து பெரும்பாலும் நேர்மறையான கருத்துக்கள் உள்ளன; சில சிறிய எச்சரிக்கைகளும் உள்ளன.",
        "food_neg": "வாடிக்கையாளர் மதிப்புரைகளில் உணவு குறித்து கலவையான அல்லது எதிர்மறையான கருத்துக்கள் உள்ளன.",
        "exp_pleasant": "இனிமையான சூழல்",
        "exp_mixed_amb": "கலவையான/சத்தமான சூழல்",
        "exp_good_srv": "கவனமான சேவை",
        "exp_caution_srv": "சேவை/காத்திருப்பு நேர எச்சரிக்கை",
        "exp_clean": "சுத்தமான இடம்",
        "exp_dirty": "தூய்மை குறித்த கவலை",
        "exp_summary": "மதிப்புரைச் சான்றுகள் {parts} ஆகியவற்றைக் காட்டுகின்றன.",
        "val_pos": "மதிப்புரைகள் பணத்திற்குச் சிறந்த மதிப்பைக் குறிப்பிடுகின்றன.",
        "val_neg": "சில மதிப்புரைகள் விலைக்கு ஏற்ப அளவு அல்லது அனுபவம் இல்லை என்கின்றன.",
        "val_cost": "இருவருக்கான தோராய செலவு ₹{cost}.",
        "ver_ok": "பெறப்பட்ட உணவக மதிப்புரைகளின் அடிப்படையில் சான்றுகள் சரிபார்க்கப்பட்டன.",
        "ver_conflict": "மாறுபட்ட கருத்துக்களுடன் சான்றுகள் சரிபார்க்கப்பட்டன.",
        "ver_none": "போதிய சான்றுகள் இல்லை: சரிபார்க்கப்பட்ட வாடிக்கையாளர் மதிப்புரைகள் இல்லை.",
        "rank_summary": "மதிப்பெண் {score}/5 ({highlights}; நம்பகத்தன்மை {conf:.2f}) அடிப்படையில் வரிசைப்படுத்தப்பட்டது.",
        "rank_conflict_note": " குறிப்பு: வாடிக்கையாளர் மதிப்புரைகளில் கலவையான கருத்துக்கள் உள்ளன.",
        "chat_intro": "உங்களுக்கான சிறந்த சான்று அடிப்படையிலான உணவகங்கள் இதோ:",
        "chat_cmp_intro": "பல்-முகவர் மதிப்புரை ஒப்பீடு இதோ:",
    },
    "te": {
        "greeting": "నమస్కారం! 👋 VibeFinder కు స్వాగతం! మీకు నచ్చిన ఆహారం, వాతావరణం, బడ్జెట్ లేదా సందర్భాన్ని చెప్పండి, నేను ఉత్తమ రెస్టారెంట్లను వెతుకుతాను.",
        "help": "వాతావరణం, వంటకాలు, సందర్భం, బడ్జెట్ లేదా ప్రాంతం ఆధారంగా మంచి రెస్టారెంట్లను కనుగొనడంలో నేను సహాయం చేస్తాను!",
        "out_of_domain": "అది ఆసక్తికరంగా ఉంది! 😊 నేను రెస్టారెంట్లను కనుగొనడంలో సహాయపడటానికి రూపొందించబడ్డాను. దయచేసి మీకు నచ్చిన వంటకం, బడ్జెట్ లేదా ప్రాంతాన్ని చెప్పండి!",
        "no_matches": "మీ ప్రాధాన్యతలకు సరిపోయే రెస్టారెంట్ ప్రస్తుతం కనుగొనబడలేదు. దయచేసి వంటకం, బడ్జెట్ లేదా ప్రాంతాన్ని మార్చి ప్రయత్నించండి.",
        "insufficient_evidence": "తగిన ఆధారాలు లేవు",
        "food_pos": "కస్టమర్ సమీక్షలు ఆహార రుచి, తాజాదనం మరియు నాణ్యతను ప్రశంసిస్తున్నాయి.",
        "food_mixed": "ఆహారంపై ఎక్కువగా సానుకూల స్పందన ఉంది, కొన్ని చిన్న జాగ్రత్తలు ఉన్నాయి.",
        "food_neg": "కస్టమర్ సమీక్షలలో ఆహారంపై మిశ్రమ లేదా ప్రతికూల అభిప్రాయాలు ఉన్నాయి.",
        "exp_pleasant": "ఆహ్లాదకరమైన వాతావరణం",
        "exp_mixed_amb": "మిశ్రమ/శబ్దం గల వాతావరణం",
        "exp_good_srv": "శ్రద్ధగల సేవ",
        "exp_caution_srv": "సేవ/వేచి ఉండే సమయ హెచ్చరికలు",
        "exp_clean": "శుభ్రమైన వాతావరణం",
        "exp_dirty": "శుభ్రతపై ఆందోళనలు",
        "exp_summary": "సమీక్ష ఆధారాలు {parts} ను చూపుతున్నాయి.",
        "val_pos": "సమీక్షలు డబ్బుకు తగిన విలువను సూచిస్తున్నాయి.",
        "val_neg": "కొన్ని సమీక్షలు ధరకు తగిన పరిమాణం లేదని పేర్కొన్నాయి.",
        "val_cost": "ఇద్దరికి సుమారు ఖర్చు ₹{cost}.",
        "ver_ok": "సేకరించిన రెస్టారెంట్ సమీక్షలతో ఆధారాలు ధృవీకరించబడ్డాయి.",
        "ver_conflict": "భిన్నమైన అభిప్రాయాలతో ఆధారాలు ధృవీకరించబడ్డాయి.",
        "ver_none": "తగిన ఆధారాలు లేవు: ధృవీకరించిన కస్టమర్ సమీక్షలు లేవు.",
        "rank_summary": "స్కోరు {score}/5 ({highlights}; విశ్వాసం {conf:.2f}) ఆధారంగా ర్యాంక్ చేయబడింది.",
        "rank_conflict_note": " గమనిక: కస్టమర్ సమీక్షలలో మిశ్రమ అభిప్రాయాలు ఉన్నాయి.",
        "chat_intro": "మీ కోసం నేను కనుగొన్న ఉత్తమ రెస్టారెంట్లు ఇవి:",
        "chat_cmp_intro": "మల్టీ-ఏజెంట్ సమీక్ష విశ్లేషణ పోలిక ఇక్కడ ఉంది:",
    },
    "ml": {
        "greeting": "നമസ്കാരം! 👋 VibeFinder-ലേക്ക് സ്വാഗതം! നിങ്ങൾക്ക് ഇഷ്ടമുള്ള ഭക്ഷണം, അന്തരീക്ഷം, ബജറ്റ് അല്ലെങ്കിൽ അവസരം പറയൂ, മികച്ച റസ്റ്റോറന്റുകൾ കണ്ടെത്താൻ ഞാൻ സഹായിക്കാം.",
        "help": "ഭക്ഷണം, അന്തരീക്ഷം, അവസരം, ബജറ്റ് അല്ലെങ്കിൽ സ്ഥലം എന്നിവ അടിസ്ഥാനമാക്കി മികച്ച റസ്റ്റോറന്റുകൾ കണ്ടെത്താൻ ഞാൻ സഹായിക്കും!",
        "out_of_domain": "രസകരമായ ചോദ്യം! 😊 റസ്റ്റോറന്റുകൾ കണ്ടെത്താൻ സഹായിക്കാനാണ് ഞാൻ രൂപകൽപ്പന ചെയ്തിരിക്കുന്നത്. നിങ്ങളുടെ ഇഷ്ടപ്പെട്ട ഭക്ഷണം, ബജറ്റ് അല്ലെങ്കിൽ സ്ഥലം പറയൂ!",
        "no_matches": "നിങ്ങളുടെ മുൻഗണനകൾക്ക് അനുയോജ്യമായ റസ്റ്റോറന്റ് ഇപ്പോൾ കണ്ടെത്താനായില്ല. ഭക്ഷണരീതി, ബജറ്റ് അല്ലെങ്കിൽ സ്ഥലം മാറ്റി വീണ്ടും ശ്രമിക്കുക.",
        "insufficient_evidence": "മതിയായ തെളിവുകളില്ല",
        "food_pos": "ഉപഭോക്തൃ അവലോകനങ്ങൾ ഭക്ഷണത്തിന്റെ രുചിയും പുതുമയും ഗുണനിലവാരവും പ്രശംസിക്കുന്നു.",
        "food_mixed": "ഭക്ഷണത്തെക്കുറിച്ച് പൊതുവെ നല്ല അഭിപ്രായങ്ങളാണുള്ളത്; ചെറിയ നിർദ്ദേശങ്ങളുമുണ്ട്.",
        "food_neg": "ഉപഭോക്തൃ അവലോകനങ്ങളിൽ ഭക്ഷണത്തെക്കുറിച്ച് സമ്മിശ്ര പ്രതികരണമാണുള്ളത്.",
        "exp_pleasant": "സുഖകരമായ അന്തരീക്ഷം",
        "exp_mixed_amb": "ശബ്ദമുള്ള/സമ്മിശ്ര അന്തരീക്ഷം",
        "exp_good_srv": "മികച്ച സേവനം",
        "exp_caution_srv": "സേവന/കാത്തിരിപ്പ് സമയ മുന്നറിയിപ്പ്",
        "exp_clean": "വൃത്തിയുള്ള ചുറ്റുപാട്",
        "exp_dirty": "ശുചിത്വ ആശങ്കകൾ",
        "exp_summary": "അവലോകന തെളിവുകൾ {parts} എടുത്തുകാണിക്കുന്നു.",
        "val_pos": "പണത്തിന് മികച്ച മൂല്യം ലഭിക്കുന്നുവെന്ന് അവലോകനങ്ങൾ പറയുന്നു.",
        "val_neg": "വിലയുമായി താരതമ്യം ചെയ്യുമ്പോൾ അളവ് കുറവാണെന്ന് ചിലർ അഭിപ്രായപ്പെടുന്നു.",
        "val_cost": "രണ്ടുപേർക്ക് ഏകദേശ ചെലവ് ₹{cost}.",
        "ver_ok": "ലഭിച്ച റസ്റ്റോറന്റ് അവലോകനങ്ങൾ ഉപയോഗിച്ച് തെളിവുകൾ സ്ഥിരീകരിച്ചു.",
        "ver_conflict": "വ്യത്യസ്ത അഭിപ്രായങ്ങളോടെ തെളിവുകൾ സ്ഥിരീകരിച്ചു.",
        "ver_none": "മതിയായ തെളിവുകളില്ല: സ്ഥിരീകരിച്ച ഉപഭോക്തൃ അവലോകനങ്ങൾ ലഭ്യമല്ല.",
        "rank_summary": "സ്കോർ {score}/5 ({highlights}; വിശ്വാസ്യത {conf:.2f}) അടിസ്ഥാനമാക്കി റാങ്ക് ചെയ്തു.",
        "rank_conflict_note": " ശ്രദ്ധിക്കുക: അവലോകനങ്ങളിൽ സമ്മിശ്ര അഭിപ്രായങ്ങളുണ്ട്.",
        "chat_intro": "നിങ്ങൾക്കായി കണ്ടെത്തിയ മികച്ച റസ്റ്റോറന്റുകൾ ഇതാ:",
        "chat_cmp_intro": "മൾട്ടി-ഏജന്റ് അവലോകന താരതമ്യം ഇതാ:",
    },
    "mr": {
        "greeting": "नमस्कार! 👋 VibeFinder मध्ये स्वागत आहे! तुम्हाला कोणते जेवण, वातावरण, बजेट किंवा प्रसंग हवा आहे ते सांगा, मी तुमच्यासाठी सर्वोत्तम रेस्टॉरंट शोधतो.",
        "help": "मी तुम्हाला वातावरण, खाद्यप्रकार, प्रसंग, बजेट किंवा ठिकाणानुसार उत्तम रेस्टॉरंट शोधण्यात मदत करू शकतो!",
        "out_of_domain": "ते मनोरंजक आहे! 😊 मी तुम्हाला रेस्टॉरंट शोधण्यात मदत करण्यासाठी तयार आहे. कृपया तुमचा आवडता खाद्यप्रकार, बजेट, ठिकाण किंवा प्रसंग सांगा!",
        "no_matches": "सध्या तुमच्या पसंतीशी जुळणारे रेस्टॉरंट सापडले नाही. कृपया खाद्यप्रकार, बजेट किंवा ठिकाण बदलून पुन्हा प्रयत्न करा.",
        "insufficient_evidence": "पुरेसे पुरावे नाहीत",
        "food_pos": "ग्राहकांच्या पुनरावलोकनांमध्ये अन्नाची चव, ताजेपणा आणि दर्जा यांचे सातत्याने कौतुक केले आहे.",
        "food_mixed": "अन्नाबद्दल बहुतेक सकारात्मक अभिप्राय आहेत, काही किरकोळ सूचनांसह.",
        "food_neg": "ग्राहकांच्या पुनरावलोकनांमध्ये अन्नाबद्दल संमिश्र किंवा नकारात्मक अभिप्राय आहेत.",
        "exp_pleasant": "आल्हाददायक वातावरण",
        "exp_mixed_amb": "गोंगाटाचे/संमिश्र वातावरण",
        "exp_good_srv": "उत्तम आणि तत्पर सेवा",
        "exp_caution_srv": "सेवा/प्रतीक्षा वेळेबद्दल सूचना",
        "exp_clean": "स्वच्छ परिसर",
        "exp_dirty": "स्वच्छतेबाबत चिंता",
        "exp_summary": "पुनरावलोकन पुरावे {parts} दर्शवतात.",
        "val_pos": "पुनरावलोकने पैशानुसार उत्तम मूल्य दर्शवतात.",
        "val_neg": "काही पुनरावलोकनांमध्ये किमतीच्या तुलनेत प्रमाण कमी असल्याचे नमूद आहे.",
        "val_cost": "दोघांसाठी अंदाजे खर्च ₹{cost}.",
        "ver_ok": "मिळालेल्या रेस्टॉरंट पुनरावलोकनांमधून पुरावे पडताळले आहेत.",
        "ver_conflict": "परस्परविरोधी संकेतांसह पुरावे पडताळले आहेत.",
        "ver_none": "पुरेसे पुरावे नाहीत: पडताळलेले ग्राहक पुनरावलोकन उपलब्ध नाही.",
        "rank_summary": "गुण {score}/5 ({highlights}; विश्वासार्हता {conf:.2f}) नुसार क्रमवारी लावली आहे.",
        "rank_conflict_note": " टीप: ग्राहकांच्या पुनरावलोकनांमध्ये संमिश्र मते आहेत.",
        "chat_intro": "तुमच्यासाठी योग्य ठरलेली प्रमुख रेस्टॉरंट्स येथे आहेत:",
        "chat_cmp_intro": "येथे मल्टी-एजंट पुनरावलोकन तुलना आहे:",
    },
    "bn": {
        "greeting": "নমস্কার! 👋 VibeFinder-এ স্বাগতম! আপনার পছন্দের খাবার, পরিবেশ, বাজেট বা উপলক্ষ বলুন, আমি সেরা রেস্টুরেন্ট খুঁজে দিচ্ছি।",
        "help": "আমি আপনাকে পরিবেশ, খাবার, উপলক্ষ, বাজেট বা অবস্থানের ভিত্তিতে সেরা রেস্টুরেন্ট খুঁজে পেতে সাহায্য করতে পারি!",
        "out_of_domain": "বেশ আকর্ষণীয়! 😊 আমি আপনাকে রেস্টুরেন্ট খুঁজে দিতে তৈরি হয়েছি। অনুগ্রহ করে আপনার পছন্দের খাবার, বাজেট, অবস্থান বা উপলক্ষ বলুন!",
        "no_matches": "এই মুহূর্তে আপনার পছন্দের সাথে মানানসই কোনো রেস্টুরেন্ট পাওয়া যায়নি। অনুগ্রহ করে খাবার, বাজেট বা অবস্থান পরিবর্তন করে চেষ্টা করুন।",
        "insufficient_evidence": "পর্যাপ্ত প্রমাণ নেই",
        "food_pos": "গ্রাহকদের রিভিউতে খাবারের স্বাদ, সতেজতা এবং মানের প্রশংসা করা হয়েছে।",
        "food_mixed": "খাবার সম্পর্কে বেশিরভাগ মতামত ইতিবাচক, সাথে কিছু ছোট সতর্কতা রয়েছে।",
        "food_neg": "গ্রাহকদের রিভিউতে খাবার নিয়ে মিশ্র বা নেতিবাচক মতামত পাওয়া গেছে।",
        "exp_pleasant": "মনোরম পরিবেশ",
        "exp_mixed_amb": "কোলাহলপূর্ণ/মিশ্র পরিবেশ",
        "exp_good_srv": "মনোযোগী ও আন্তরিক সেবা",
        "exp_caution_srv": "সেবা/অপেক্ষার সময় নিয়ে সতর্কতা",
        "exp_clean": "পরিচ্ছন্ন পরিবেশ",
        "exp_dirty": "পরিচ্ছন্নতা নিয়ে উদ্বেগ",
        "exp_summary": "রিভিউ প্রমাণ {parts} নির্দেশ করে।",
        "val_pos": "রিভিউ অনুযায়ী দামের তুলনায় দারুণ মান পাওয়া যায়।",
        "val_neg": "কিছু রিভিউতে দামের তুলনায় পরিমাণ কম বলে উল্লেখ আছে।",
        "val_cost": "দুইজনের জন্য আনুমানিক খরচ ₹{cost}।",
        "ver_ok": "সংগৃহীত রেস্টুরেন্ট রিভিউ থেকে প্রমাণ যাচাই করা হয়েছে।",
        "ver_conflict": "বিপরীতমুখী মতামতসহ প্রমাণ যাচাই করা হয়েছে।",
        "ver_none": "পর্যাপ্ত প্রমাণ নেই: যাচাইকৃত কোনো গ্রাহক রিভিউ পাওয়া যায়নি।",
        "rank_summary": "স্কোর {score}/5 ({highlights}; নির্ভরযোগ্যতা {conf:.2f}) অনুযায়ী র‍্যাঙ্ক করা হয়েছে।",
        "rank_conflict_note": " দ্রষ্টব্য: গ্রাহকদের রিভিউতে মিশ্র মতামত রয়েছে।",
        "chat_intro": "আপনার পছন্দের সাথে মানানসই সেরা রেস্টুরেন্টগুলো হলো:",
        "chat_cmp_intro": "এখানে মাল্টি-এজেন্ট রিভিউ বিশ্লেষণের তুলনা দেওয়া হলো:",
    },
}


def msg_t(language: Optional[str], key: str, **kwargs) -> str:
    """Lookup a deterministic backend message in the selected language with English fallback."""
    code = normalize_language(language)
    template = BACKEND_MESSAGES.get(code, BACKEND_MESSAGES["en"]).get(
        key, BACKEND_MESSAGES["en"].get(key, "")
    )
    return template.format(**kwargs) if kwargs else template


_OOD_TOPIC_REPLIES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:joke|jokes|funny|laugh|meme)\b", re.IGNORECASE),
        "Haha! 😄 I'm mainly here to help you discover amazing restaurants. Want me to find a fun place to hang out with friends?",
    ),
    (
        re.compile(r"\b(?:movie|movies|film|films|cinema|series|netflix)\b", re.IGNORECASE),
        "I can't watch movies, but I can help you find a great restaurant for your next movie night! 🍿",
    ),
    (
        re.compile(r"\b(?:who are you|what are you|your name)\b", re.IGNORECASE),
        "I'm VibeFinder, your AI restaurant discovery assistant! 🍽️ Tell me your preferred cuisine, mood, budget, or occasion and I'll find the right dining spot.",
    ),
    (
        re.compile(r"\b(?:cricket|football|soccer|match|ipl|sports)\b", re.IGNORECASE),
        "I don't follow sports, but I can help you find a lively spot with great food to watch the next game with friends! 🏏",
    ),
    (
        re.compile(r"\b(?:weather|forecast|news)\b", re.IGNORECASE),
        "I don't track news or weather, but I'd love to help you find a cozy indoor spot or breezy rooftop restaurant for today! 🌤️",
    ),
    (
        re.compile(r"\b(?:capital|president|prime minister|history|geography)\b", re.IGNORECASE),
        "I'm focused on restaurant discovery rather than general trivia, though I'd love to help you find a great place to eat! 🍽️",
    ),
    (
        re.compile(r"\b(?:python|javascript|java|code|programming|homework|equation|calculate|sql|html|css)\b", re.IGNORECASE),
        "I can't help with coding or homework, though I can definitely find a quiet cafe or great restaurant for a study break! ☕",
    ),
    (
        re.compile(r"\b(?:song|songs|music|lyrics|singer)\b", re.IGNORECASE),
        "I can't play music, but I can help you find restaurants with live music or a great evening vibe! 🎶",
    ),
)


def build_out_of_domain_reply(message: Optional[str], language: Optional[str] = "en") -> str:
    """Return a friendly, topic-aware redirect for unrelated queries without pretending to answer them."""
    code = normalize_language(language)
    if code != "en":
        return msg_t(code, "out_of_domain")

    clean = re.sub(r"\s+", " ", (message or "")).strip()
    for pat, reply in _OOD_TOPIC_REPLIES:
        if pat.search(clean):
            return reply

    if clean:
        snippet = clean[:48].rstrip(" ?!.")
        return (
            f'I\'m not able to help with "{snippet}", since VibeFinder specializes in restaurant discovery. '
            "Tell me your preferred cuisine, mood, location, or budget and I'll find a great place to eat! 🍽️"
        )
    return msg_t("en", "out_of_domain")
