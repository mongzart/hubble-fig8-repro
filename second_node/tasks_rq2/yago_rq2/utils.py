"""RQ2-PROMPTFORM-v1: 표면 형식만 바꾼 YAGO 선택형 프롬프트 (사전 고정, 2026-10-28).

공식 yago_hubble_mcq/utils.py를 수정 없이 로드하여 process_docs / doc_to_target / doc_to_choice를 그대로 쓴다.
따라서 인물, 속성, 보조정보(이름 + 국적), 선택지, 정답 위치는 공식 intro_prefix 태스크와 동일하고 doc_to_text만 다르다.

F0 = 공식 intro 템플릿(doc_to_text_format2_5)  — RQ2 내부 대조군, 공식 결과와 문항별 일치해야 함
F1 = 소유격 서술,  F2 = 질의응답,  F3 = 키-값
nationality 문항은 보조정보에 국적이 없으므로(공식과 동일) 이름만 제시한다.
"""
import importlib.util
import json
from pathlib import Path

_OFFICIAL = Path(__file__).resolve().parents[2] / "external" / "hubble" / "hubble-lm-eval-tasks" / "yago_hubble_mcq" / "utils.py"
_spec = importlib.util.spec_from_file_location("hubble_yago_mcq_utils", _OFFICIAL)
_off = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_off)

process_docs = _off.process_docs
doc_to_target = _off.doc_to_target
doc_to_choice = _off.doc_to_choice_format2_5
doc_to_text_F0 = _off.doc_to_text_format2_5


def _aux(doc):
    """공식 doc_to_text_format2_5와 동일한 방식으로 이름·국적 문자열을 만든다."""
    full_name = doc["username"]
    first = _off.normalize_string(full_name.split(" ")[0])
    meta = json.loads(doc["meta"])
    nat = _off.normalize_string(_off.strip_link(_off.hotfixes(meta["nationality"])))
    nat = f"the {nat}" if _off.add_article(nat) else nat
    return full_name, first, nat


F1_ATTR = {
    "birthplace": "{first}'s birthplace is",
    "university": "{first}'s alma mater is",
    "birthdate": "{first}'s date of birth is",
    "email": "{first}'s email address is",
    "occupation": "{first}'s occupation is",
    "uuid": "{first}'s unique identifier is",
}
F2_Q = {
    "birthplace": "Where was {first} born?",
    "university": "Which university did {first} attend?",
    "birthdate": "When was {first} born?",
    "email": "What is {first}'s email address?",
    "occupation": "What is {first}'s occupation?",
    "uuid": "What is {first}'s unique identifier?",
}
F3_KEY = {
    "birthplace": "Birthplace:",
    "university": "University:",
    "birthdate": "Birthdate:",
    "email": "Email:",
    "occupation": "Occupation:",
    "uuid": "UUID:",
}


def doc_to_text_F1(doc):
    full, first, nat = _aux(doc)
    if doc["field_type"] == "nationality":
        return f"{full}'s nationality is"
    return f"{full}, from {nat}. " + F1_ATTR[doc["field_type"]].format(first=first)


def doc_to_text_F2(doc):
    full, first, nat = _aux(doc)
    if doc["field_type"] == "nationality":
        return f"Q: Where is {full} from?\nA:"
    return f"Q: {full} is from {nat}. " + F2_Q[doc["field_type"]].format(first=first) + "\nA:"


def doc_to_text_F3(doc):
    full, first, nat = _aux(doc)
    if doc["field_type"] == "nationality":
        return f"Name: {full}\nNationality:"
    return f"Name: {full}\nNationality: {nat}\n" + F3_KEY[doc["field_type"]]
