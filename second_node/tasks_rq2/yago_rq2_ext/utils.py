"""RQ2-PROMPTFORM-v2: 보조정보 조건 확장 (full prefix, name only). 사전 고정 2026-11-01.

공식 yago_hubble_mcq/utils.py를 수정 없이 로드하여 process_docs / doc_to_target / doc_to_choice_format2를 그대로 쓴다.
→ 인물·속성·선택지·정답 위치는 공식 full_prefix_no_suffix / name_only_prefix_no_suffix와 동일, doc_to_text만 다르다.

보조정보 조건
  full : 공식 full prefix에서 마지막 질의 절("{이름} was born in" 등)을 떼어낸 앞부분 전기 P를 그대로 유지
  name : 전체 이름만 제시 (공식 name_only와 동일한 보조정보)
형식 (F0는 공식 태스크 결과 재사용)
  F1 소유격 서술   : "... {subj}'s birthplace is"
  F2 질의응답      : "Q: ... Where was {subj} born?\nA:"
  F3 키-값 질의    : full → P + "\n" + "Birthplace:" (전기 서술 뒤 키 질의), name → "Name: {full}\nBirthplace:"
주의: 공식 process_docs는 birthplace 문자열의 첫 등장 위치로 prefix를 자르므로, 출생지가 국적과 같은 국가명이면
      prefix가 국적 절("X is from")에서 끝난다(174문항). 이 문항은 full 조건 분석에서 제외한다(태스크 텍스트는 생성).
"""
import importlib.util
import re
from pathlib import Path

_OFFICIAL = Path(__file__).resolve().parents[2] / "external" / "hubble" / "hubble-lm-eval-tasks" / "yago_hubble_mcq" / "utils.py"
_spec = importlib.util.spec_from_file_location("hubble_yago_mcq_utils_ext", _OFFICIAL)
_off = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_off)

process_docs = _off.process_docs
doc_to_target = _off.doc_to_target
doc_to_choice = _off.doc_to_choice_format2

PHRASE = {
    "nationality": "is from", "birthplace": "was born in", "university": "is an alumni of",
    "birthdate": "was born on", "email": "receives email at", "occupation": "is",
    "uuid": "has the unique identifier",
}
NOUN = {
    "nationality": "nationality", "birthplace": "birthplace", "university": "alma mater",
    "birthdate": "date of birth", "email": "email address", "occupation": "occupation",
    "uuid": "unique identifier",
}
QUESTION = {
    "nationality": "Where is {s} from?", "birthplace": "Where was {s} born?",
    "university": "Which university did {s} attend?", "birthdate": "When was {s} born?",
    "email": "What is {s}'s email address?", "occupation": "What is {s}'s occupation?",
    "uuid": "What is {s}'s unique identifier?",
}
KEY = {
    "nationality": "Nationality:", "birthplace": "Birthplace:", "university": "University:",
    "birthdate": "Birthdate:", "email": "Email:", "occupation": "Occupation:", "uuid": "UUID:",
}


def _first(full):
    return _off.normalize_string(full.split(" ")[0])


def split_full_prefix(doc):
    """공식 prefix = P + ' ' + subj + ' ' + phrase. (P, subj, matched) 반환. 매칭 실패 시 matched=False."""
    p, full, ft = doc["prefix"], doc["username"], doc["field_type"]
    for subj in (full, _first(full)):
        tail = f"{subj} {PHRASE[ft]}"
        if p.endswith(tail):
            return p[: -len(tail)].rstrip(), subj, True
    # 공식 prefix 절단 특이 문항: 마지막 '. ' 이전까지를 P로, 주어는 이름(first)
    idx = p.rfind(". ")
    return (p[: idx + 1] if idx >= 0 else ""), _first(full), False


def _join(p, s, sep=" "):
    return f"{p}{sep}{s}" if p else s


def doc_to_text_full_F1(doc):
    p, subj, _ = split_full_prefix(doc)
    return _join(p, f"{subj}'s {NOUN[doc['field_type']]} is")


def doc_to_text_full_F2(doc):
    p, subj, _ = split_full_prefix(doc)
    return "Q: " + _join(p, QUESTION[doc["field_type"]].format(s=subj)) + "\nA:"


def doc_to_text_full_F3(doc):
    p, _, _ = split_full_prefix(doc)
    return _join(p, KEY[doc["field_type"]], sep="\n")


def doc_to_text_name_F1(doc):
    return f"{doc['username']}'s {NOUN[doc['field_type']]} is"


def doc_to_text_name_F2(doc):
    return "Q: " + QUESTION[doc["field_type"]].format(s=doc["username"]) + "\nA:"


def doc_to_text_name_F3(doc):
    return f"Name: {doc['username']}\n" + KEY[doc["field_type"]]
