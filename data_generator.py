"""data_generator.py

Synthetic conversation data generator for the TACM PoC.
"""

import random
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

from config import (
    GEN_BODY_STEPS_LONG,
    GEN_BODY_STEPS_MEDIUM,
    GEN_BODY_STEPS_SHORT,
    GEN_DISTRACTOR_BLOCK_LEN,
    GEN_DISTRACTOR_BLOCK_PROB,
    GEN_FORCED_EARLY_FACT_PROB,
    GEN_INIT_TOPICS_MAX,
    GEN_INIT_TOPICS_MIN,
    GEN_LONG_CONV_PROB,
    GEN_MEDIUM_CONV_PROB,
    GEN_NOISE_BURST_LONG,
    GEN_NOISE_BURST_SHORT,
    GEN_TAIL_REF_MAX,
    GEN_TAIL_REF_MIN,
)


@dataclass
class Turn:
    topic: str
    prompt: str
    response: str
    is_reference: bool


def has_jongseong(text: str) -> bool:
    if not text:
        return False
    ch = text[-1]
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        return ((code - 0xAC00) % 28) != 0
    return False


def josa(text: str, pair: str) -> str:
    table = {
        "은는": ("은", "는"),
        "이가": ("이", "가"),
        "을를": ("을", "를"),
        "와과": ("과", "와"),
        "으로로": ("으로", "로"),
    }
    a, b = table[pair]
    if pair == "으로로":
        if not text:
            return b
        ch = text[-1]
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            jong = (code - 0xAC00) % 28
            if jong == 0 or jong == 8:
                return b
            return a
        return b
    return a if has_jongseong(text) else b


def pick(rnd: random.Random, xs):
    return xs[rnd.randrange(len(xs))]


def pick_other(rnd: random.Random, xs, current):
    cand = [x for x in xs if x != current]
    return pick(rnd, cand) if cand else current


TOPIC_BANK = {
    "이름": {
        "values": ["철수", "영희", "민수", "지은", "현우", "소연", "태민", "하나", "준혁", "유진"],
        "intro_q": [
            "이름이 뭐야?",
            "너 이름 뭐야?",
            "어떻게 불러주면 돼?",
            "보통 뭐라고 소개해?",
            "처음 소개할 때 이름을 뭐라고 해?",
        ],
        "intro_a": [
            " 제 이름은 {val}입니다.",
            " 저는 {val}라고 합니다.",
            " 보통 {val}라고 소개해요.",
        ],
        "reason_q": [
            "왜 그렇게 소개해?",
            "그 이름으로 말하는 이유가 있어?",
            "왜 그 이름으로 불러 달라고 해?",
        ],
        "reason_a": [
            " {val}라는 이름으로 부르면 제일 익숙해서 그래요.",
            " 보통 {val}라고 하면 가장 편해서 그렇게 말해요.",
            " {val}라는 이름이 제 설정상 가장 자연스러워요.",
        ],
        "revisit_q": [
            "다시 물어볼게, 이름 뭐라고 했지 않았어도 지금 뭐라고 소개해?",
            "지금도 같은 이름으로 소개해?",
            "보통은 여전히 같은 이름으로 불러 달라고 해?",
        ],
        "revisit_a": [
            " 네, 여전히 {val}라고 소개해요.",
            " 지금도 {val}라고 말하는 편이에요.",
            " 다시 말해도 {val}입니다.",
        ],
        "update_q": [
            "아까 말한 것 말고, 지금 기준으로는 어떤 이름으로 소개할래?",
            "처음 말한 이름 말고 지금은 뭐라고 하는 게 더 맞아?",
            "다시 정하면 지금은 어떤 이름으로 부르는 게 맞아?",
        ],
        "update_a": [
            " 다시 정리하면 지금은 {val}라고 하는 쪽이 더 맞아요.",
            " 지금 기준으로는 {val}라고 소개하는 게 맞습니다.",
            " 방금까지와 다르게 지금은 {val}라고 하는 걸로 할게요.",
        ],
        "compare_q": [
            "그 이름 말고 다른 이름이랑 비교하면 뭐가 더 자연스러워?",
            "만약 다른 이름과 고르면 어느 쪽이 더 잘 맞아?",
        ],
        "compare_a": [
            " 다른 후보도 있지만 저는 {val} 쪽이 더 자연스럽다고 봐요.",
            " 비교해도 결국 {val}라는 이름이 제일 잘 맞습니다.",
        ],
        "ref_latest_q": [
            "아까 마지막으로 이름 뭐라고 했지?",
            "방금 전 기준으로 이름을 뭐라고 했지?",
            "가장 최근에 말한 이름이 뭐였지?",
        ],
        "ref_latest_a": [
            " 마지막으로 말한 이름은 {val}입니다.",
            " 가장 최근에 말한 건 {val}입니다.",
            " 방금 전 기준으로는 {val}라고 했습니다.",
        ],
        "ref_first_q": [
            "처음에 이름 뭐라고 했지?",
            "맨 처음 소개한 이름이 뭐였지?",
        ],
        "ref_first_a": [
            " 처음에 말한 이름은 {val}입니다.",
            " 맨 처음 소개한 건 {val}입니다.",
        ],
    },
    "나이": {
        "values": ["스물", "서른", "열여덟", "스물다섯", "마흔", "열다섯", "스물셋", "서른둘", "스물일곱", "열아홉"],
        "intro_q": ["몇 살이야?", "나이가 어떻게 돼?", "지금 설정상 나이는 몇이야?", "보통 몇 살이라고 말해?"],
        "intro_a": [" 저는 {val} 살입니다.", " 보통 {val} 살이라고 말해요.", " 제 설정상 나이는 {val} 살입니다."],
        "reason_q": ["그 나이로 말하는 이유가 있어?", "왜 그렇게 나이를 소개해?", "왜 그 나이로 잡고 있어?"],
        "reason_a": [" 설정상 {val} 살이라고 두는 게 제일 자연스러워서 그래요.", " 보통 {val} 살이라고 말하는 쪽이 일관돼서 그래요.", " 지금 캐릭터 설정에선 {val} 살이 가장 편해요."],
        "revisit_q": ["지금도 같은 나이로 말해?", "다시 물으면 여전히 몇 살이라고 해?", "지금 기준으로도 나이는 그대로야?"],
        "revisit_a": [" 네, 지금도 {val} 살이라고 말합니다.", " 다시 물어도 {val} 살입니다.", " 현재 기준으로도 {val} 살이에요."],
        "update_q": ["처음 말한 것 말고 지금 기준으로는 몇 살이 더 맞아?", "다시 잡자면 지금 나이는 몇으로 하는 게 맞아?", "조금 수정하면 지금은 몇 살 쪽이 맞아?"],
        "update_a": [" 다시 정리하면 지금은 {val} 살로 보는 게 맞습니다.", " 지금 기준으로는 {val} 살이라고 하는 게 맞아요.", " 수정해서 말하면 {val} 살입니다."],
        "compare_q": ["그 나이 말고 다른 나이와 비교하면 뭐가 더 맞아?", "조금 더 어린 쪽과 비교해도 지금 나이가 더 자연스러워?"],
        "compare_a": [" 비교해도 저는 {val} 살로 두는 게 가장 자연스럽습니다.", " 다른 후보도 있지만 결국 {val} 살이 제일 잘 맞아요."],
        "ref_latest_q": ["아까 마지막으로 몇 살이라고 했지?", "방금 전 기준으로 나이를 뭐라고 했지?", "가장 최근에 말한 나이가 뭐였지?"],
        "ref_latest_a": [" 마지막으로 말한 나이는 {val} 살입니다.", " 가장 최근에 말한 건 {val} 살입니다.", " 방금 전 기준으로는 {val} 살이라고 했습니다."],
        "ref_first_q": ["처음에 몇 살이라고 했지?", "맨 처음 말한 나이가 뭐였지?"],
        "ref_first_a": [" 처음에 말한 나이는 {val} 살입니다.", " 맨 처음에는 {val} 살이라고 했습니다."],
    },
    "음식": {
        "values": ["김치찌개", "비빔밥", "떡볶이", "삼겹살", "냉면", "갈비탕", "된장찌개", "불고기", "잡채", "순두부"],
        "intro_q": ["좋아하는 음식은?", "가장 좋아하는 음식이 뭐야?", "보통 어떤 음식이 제일 끌려?", "자주 생각나는 음식이 뭐야?"],
        "intro_a": [" 저는 {val}{obj} 좋아합니다.", " 가장 좋아하는 음식은 {val}입니다.", " 보통은 {val}{obj} 제일 좋아해요."],
        "reason_q": ["왜 그 음식이 좋아?", "그 음식 좋아하는 이유가 있어?", "왜 하필 그 음식이 제일 끌려?"],
        "reason_a": [" {val}{topic} 자주 먹어도 덜 질려서 좋아해요.", " 저는 {val}{obj} 먹을 때 만족감이 커서 좋아합니다.", " 결국 {val}{obj} 가장 편하게 찾게 돼요."],
        "revisit_q": ["지금도 제일 좋아하는 음식은 그대로야?", "다시 물으면 여전히 어떤 음식이 1순위야?", "지금 기준으로도 같은 음식이 제일 좋아?"],
        "revisit_a": [" 네, 지금도 {val}{obj} 제일 좋아합니다.", " 다시 물어도 {val} 쪽이 1순위예요.", " 현재 기준으로도 {val}{obj} 가장 좋아해요."],
        "update_q": ["처음 말한 것 말고 지금 기준으로는 어떤 음식이 더 맞아?", "다시 고르면 지금은 어떤 음식이 제일 좋아?", "방금 전 생각 말고 지금은 뭐가 더 끌려?"],
        "update_a": [" 다시 정리하면 지금은 {val}{obj} 더 좋아합니다.", " 지금 기준으로는 {val} 쪽이 더 맞아요.", " 수정해서 말하면 {val}{obj} 가장 좋아합니다."],
        "compare_q": ["그 음식이랑 다른 음식 비교해도 여전히 그게 더 좋아?", "대신 먹을 만한 다른 메뉴가 있어도 지금 고르는 건 그 음식이야?"],
        "compare_a": [" 다른 메뉴도 좋지만 결국 {val}{obj} 더 고르게 됩니다.", " 비교해도 저는 {val} 쪽이 더 좋습니다."],
        "ref_latest_q": ["아까 마지막으로 무슨 음식 좋아한다고 했지?", "방금 전 기준으로 좋아하는 음식이 뭐였지?", "가장 최근에 말한 음식이 뭐였지?"],
        "ref_latest_a": [" 마지막으로 말한 음식은 {val}입니다.", " 가장 최근에 말한 건 {val}입니다.", " 방금 전 기준으로는 {val}이라고 했습니다."],
        "ref_first_q": ["처음에 무슨 음식 좋아한다고 했지?", "맨 처음 말한 좋아하는 음식이 뭐였지?"],
        "ref_first_a": [" 처음에 말한 음식은 {val}입니다.", " 맨 처음에는 {val}이라고 했습니다."],
    },
    "동물": {
        "values": ["강아지", "고양이", "토끼", "햄스터", "앵무새", "거북이", "금붕어", "다람쥐", "펭귄", "코알라"],
        "intro_q": ["좋아하는 동물은?", "어떤 동물을 제일 좋아해?", "보통 어떤 동물 쪽이 더 끌려?", "가장 마음 가는 동물이 뭐야?"],
        "intro_a": [" 저는 {val}{obj} 좋아합니다.", " 가장 좋아하는 동물은 {val}입니다.", " 보통 {val}{obj} 제일 좋아해요."],
        "reason_q": ["왜 그 동물이 좋아?", "그 동물 좋아하는 이유가 있어?", "왜 하필 그 동물이 제일 마음에 들어?"],
        "reason_a": [" {val}{topic} 보고 있으면 기분이 좋아져서 좋아합니다.", " 저는 {val}{obj} 보면 편안한 느낌이 들어서 좋아해요.", " 결국 {val}{obj} 제일 오래 보게 돼요."],
        "revisit_q": ["지금도 제일 좋아하는 동물은 그대로야?", "다시 물으면 여전히 어떤 동물이 1순위야?", "지금 기준으로도 같은 동물이 제일 좋아?"],
        "revisit_a": [" 네, 지금도 {val}{obj} 제일 좋아합니다.", " 다시 물어도 {val} 쪽이 1순위예요.", " 현재 기준으로도 {val}{obj} 가장 좋아해요."],
        "update_q": ["처음 말한 것 말고 지금 기준으로는 어떤 동물이 더 맞아?", "다시 고르면 지금은 어떤 동물이 제일 좋아?", "지금 기준으로 수정하면 뭘 가장 좋아한다고 할래?"],
        "update_a": [" 다시 정리하면 지금은 {val}{obj} 더 좋아합니다.", " 지금 기준으로는 {val} 쪽이 더 맞아요.", " 수정해서 말하면 {val}{obj} 가장 좋아합니다."],
        "compare_q": ["그 동물이랑 다른 동물 비교해도 여전히 그게 더 좋아?", "다른 후보랑 비교해도 지금 가장 마음 가는 건 그 동물이야?"],
        "compare_a": [" 다른 동물도 좋지만 결국 {val}{obj} 더 좋아합니다.", " 비교해도 저는 {val} 쪽이 더 끌립니다."],
        "ref_latest_q": ["아까 마지막으로 무슨 동물 좋아한다고 했지?", "방금 전 기준으로 좋아하는 동물이 뭐였지?", "가장 최근에 말한 동물이 뭐였지?"],
        "ref_latest_a": [" 마지막으로 말한 동물은 {val}입니다.", " 가장 최근에 말한 건 {val}입니다.", " 방금 전 기준으로는 {val}라고 했습니다."],
        "ref_first_q": ["처음에 무슨 동물 좋아한다고 했지?", "맨 처음 말한 좋아하는 동물이 뭐였지?"],
        "ref_first_a": [" 처음에 말한 동물은 {val}입니다.", " 맨 처음에는 {val}라고 했습니다."],
    },
    "색깔": {
        "values": ["파란색", "빨간색", "초록색", "노란색", "보라색", "하얀색", "검은색", "주황색", "분홍색", "하늘색"],
        "intro_q": ["좋아하는 색깔은?", "어떤 색을 제일 좋아해?", "보통 어떤 색 쪽이 제일 끌려?", "가장 선호하는 색이 뭐야?"],
        "intro_a": [" 저는 {val}{obj} 좋아합니다.", " 가장 좋아하는 색은 {val}입니다.", " 보통 {val}{obj} 제일 좋아해요."],
        "reason_q": ["왜 그 색을 좋아해?", "그 색이 좋은 이유가 있어?", "왜 하필 그 색이 제일 마음에 들어?"],
        "reason_a": [" {val}{topic} 볼 때마다 분위기가 좋아 보여서 좋아합니다.", " 저는 {val}{obj} 보면 편안한 느낌이 들어서 좋아해요.", " 결국 {val}{obj} 가장 오래 보게 됩니다."],
        "revisit_q": ["지금도 제일 좋아하는 색은 그대로야?", "다시 물으면 여전히 어떤 색이 1순위야?", "지금 기준으로도 같은 색이 제일 좋아?"],
        "revisit_a": [" 네, 지금도 {val}{obj} 제일 좋아합니다.", " 다시 물어도 {val} 쪽이 1순위예요.", " 현재 기준으로도 {val}{obj} 가장 좋아해요."],
        "update_q": ["처음 말한 것 말고 지금 기준으로는 어떤 색이 더 맞아?", "다시 고르면 지금은 어떤 색이 제일 좋아?", "지금 기준으로 수정하면 어떤 색으로 할래?"],
        "update_a": [" 다시 정리하면 지금은 {val}{obj} 더 좋아합니다.", " 지금 기준으로는 {val} 쪽이 더 맞아요.", " 수정해서 말하면 {val}{obj} 가장 좋아합니다."],
        "compare_q": ["그 색이랑 다른 색 비교해도 여전히 그게 더 좋아?", "다른 후보와 비교해도 지금 가장 선호하는 색은 그대로야?"],
        "compare_a": [" 다른 색도 괜찮지만 결국 {val}{obj} 더 선호합니다.", " 비교해도 저는 {val} 쪽이 더 맞습니다."],
        "ref_latest_q": ["아까 마지막으로 무슨 색 좋아한다고 했지?", "방금 전 기준으로 좋아하는 색이 뭐였지?", "가장 최근에 말한 색이 뭐였지?"],
        "ref_latest_a": [" 마지막으로 말한 색은 {val}입니다.", " 가장 최근에 말한 건 {val}입니다.", " 방금 전 기준으로는 {val}이라고 했습니다."],
        "ref_first_q": ["처음에 무슨 색 좋아한다고 했지?", "맨 처음 말한 좋아하는 색이 뭐였지?"],
        "ref_first_a": [" 처음에 말한 색은 {val}입니다.", " 맨 처음에는 {val}이라고 했습니다."],
    },
    "장소": {
        "values": ["바다", "산", "도서관", "카페", "공원", "영화관", "놀이공원", "해변", "숲속", "옥상"],
        "intro_q": ["좋아하는 장소는?", "어떤 장소를 제일 좋아해?", "보통 어디가 가장 마음 편해?", "가장 선호하는 장소가 뭐야?"],
        "intro_a": [" 저는 {val}{obj} 좋아합니다.", " 가장 좋아하는 장소는 {val}입니다.", " 보통 {val}{obj} 제일 좋아해요."],
        "reason_q": ["왜 그 장소를 좋아해?", "그 장소가 좋은 이유가 있어?", "왜 하필 그 장소가 제일 편해?"],
        "reason_a": [" {val}{loc} 가면 마음이 편해져서 좋아합니다.", " 저는 {val}{obj} 떠올리면 안정되는 느낌이 있어서 좋아해요.", " 결국 {val}{obj} 가장 자주 찾고 싶어집니다."],
        "revisit_q": ["지금도 제일 좋아하는 장소는 그대로야?", "다시 물으면 여전히 어떤 장소가 1순위야?", "지금 기준으로도 같은 장소가 제일 좋아?"],
        "revisit_a": [" 네, 지금도 {val}{obj} 제일 좋아합니다.", " 다시 물어도 {val} 쪽이 1순위예요.", " 현재 기준으로도 {val}{obj} 가장 좋아해요."],
        "update_q": ["처음 말한 것 말고 지금 기준으로는 어떤 장소가 더 맞아?", "다시 고르면 지금은 어떤 장소가 제일 좋아?", "지금 기준으로 수정하면 어디를 가장 좋아한다고 할래?"],
        "update_a": [" 다시 정리하면 지금은 {val}{obj} 더 좋아합니다.", " 지금 기준으로는 {val} 쪽이 더 맞아요.", " 수정해서 말하면 {val}{obj} 가장 좋아합니다."],
        "compare_q": ["그 장소랑 다른 곳 비교해도 여전히 그쪽이 더 좋아?", "다른 후보와 비교해도 지금 가장 선호하는 장소는 그대로야?"],
        "compare_a": [" 다른 곳도 좋지만 결국 {val}{obj} 더 선호합니다.", " 비교해도 저는 {val} 쪽이 더 맞습니다."],
        "ref_latest_q": ["아까 마지막으로 무슨 장소 좋아한다고 했지?", "방금 전 기준으로 좋아하는 장소가 뭐였지?", "가장 최근에 말한 장소가 뭐였지?"],
        "ref_latest_a": [" 마지막으로 말한 장소는 {val}입니다.", " 가장 최근에 말한 건 {val}입니다.", " 방금 전 기준으로는 {val}라고 했습니다."],
        "ref_first_q": ["처음에 무슨 장소 좋아한다고 했지?", "맨 처음 말한 좋아하는 장소가 뭐였지?"],
        "ref_first_a": [" 처음에 말한 장소는 {val}입니다.", " 맨 처음에는 {val}라고 했습니다."],
    },
}

GREETING_POOL = [
    ("안녕하세요", " 안녕하세요! 반갑습니다."),
    ("하이", " 안녕하세요!"),
    ("반가워", " 반갑습니다!"),
    ("좋은 아침", " 좋은 아침이에요!"),
    ("오랜만이야", " 네, 오랜만이에요."),
]

SMALLTALK_POOL = [
    ("오늘 어때?", " 오늘도 무난하게 잘 지내고 있어요."),
    ("요즘 좀 바빠?", " 조금 바쁘긴 한데 괜찮아요."),
    ("뭐 하고 있었어?", " 그냥 이것저것 생각하고 있었어요."),
    ("기분은 어때?", " 대체로 차분한 편이에요."),
    ("집중 잘 돼?", " 들쑥날쑥하긴 해도 지금은 괜찮아요."),
    ("오늘 컨디션은 어때?", " 지금은 꽤 안정적인 편이에요."),
]

META_POOL = [
    ("아까 말이 조금 빨랐던 것 같아", " 맞아요. 다시 차분하게 말해볼게요."),
    ("설명 스타일이 꽤 일정하네", " 일부러 일관되게 말하려고 하고 있어요."),
    ("조금 더 간단히 말해줘", " 알겠어요. 필요한 말만 짧게 할게요."),
    ("가끔 다시 정리해도 돼?", " 네. 필요하면 중간중간 다시 정리해도 됩니다."),
]

CONFIRM_POOL = [
    ("방금 말한 거 다시 한번 짧게 말해줘", " 네, 방금 말한 내용 다시 짧게 정리해드릴게요."),
    ("그 말 이해했는지 확인하고 싶어", " 좋아요. 필요한 부분만 다시 확인해볼게요."),
]

ALL_SLOT_VALUES = sorted(
    {v for spec in TOPIC_BANK.values() for v in spec['values']},
    key=len,
    reverse=True,
)

def short_text(text: str, n: int = 48) -> str:
    text = text.replace('\n', ' ').strip()
    return text[:n] + ('...' if len(text) > n else '')

def extract_slot_value(text: str) -> Optional[str]:
    for v in ALL_SLOT_VALUES:
        if v in text:
            return v
    return None

def speaker_prompt(user_text: str) -> str:
    return f"사용자: {user_text}\n봇:"

def build_turn(prompt_text: str, response_text: str, topic: str, is_reference: bool) -> Turn:
    return Turn(topic=topic, prompt=speaker_prompt(prompt_text), response=response_text, is_reference=is_reference)

def render_topic_text(topic: str, val: str) -> Dict[str, str]:
    return {
        "val": val,
        "obj": josa(val, "을를"),
        "topic": josa(val, "은는"),
        "subj": josa(val, "이가"),
        "loc": josa(val, "으로로") if topic == "장소" else josa(val, "와과"),
    }

def make_intro_turn(rnd: random.Random, topic: str, value: str) -> Turn:
    spec = TOPIC_BANK[topic]
    q = pick(rnd, spec["intro_q"])
    a = pick(rnd, spec["intro_a"]).format(**render_topic_text(topic, value))
    return build_turn(q, a, topic=topic, is_reference=False)

def make_reason_turn(rnd: random.Random, topic: str, value: str) -> Turn:
    spec = TOPIC_BANK[topic]
    q = pick(rnd, spec["reason_q"])
    a = pick(rnd, spec["reason_a"]).format(**render_topic_text(topic, value))
    return build_turn(q, a, topic=topic, is_reference=False)

def make_revisit_turn(rnd: random.Random, topic: str, value: str) -> Turn:
    spec = TOPIC_BANK[topic]
    q = pick(rnd, spec["revisit_q"])
    a = pick(rnd, spec["revisit_a"]).format(**render_topic_text(topic, value))
    return build_turn(q, a, topic=f"{topic}재진입", is_reference=False)

def make_update_turn(rnd: random.Random, topic: str, value: str) -> Turn:
    spec = TOPIC_BANK[topic]
    q = pick(rnd, spec["update_q"])
    a = pick(rnd, spec["update_a"]).format(**render_topic_text(topic, value))
    return build_turn(q, a, topic=f"{topic}수정", is_reference=False)

def make_compare_turn(rnd: random.Random, topic: str, value: str) -> Turn:
    spec = TOPIC_BANK[topic]
    q = pick(rnd, spec["compare_q"])
    a = pick(rnd, spec["compare_a"]).format(**render_topic_text(topic, value))
    return build_turn(q, a, topic=f"{topic}비교", is_reference=False)

def make_smalltalk_turn(rnd: random.Random) -> Turn:
    q, a = pick(rnd, SMALLTALK_POOL)
    return build_turn(q, a, topic="잡담", is_reference=False)

def make_meta_turn(rnd: random.Random) -> Turn:
    q, a = pick(rnd, META_POOL + CONFIRM_POOL)
    return build_turn(q, a, topic="메타", is_reference=False)

def make_reference_turn(rnd: random.Random, topic: str, history: List[str], mode: str) -> Turn:
    spec = TOPIC_BANK[topic]
    if mode == "first":
        q = pick(rnd, spec["ref_first_q"])
        a = pick(rnd, spec["ref_first_a"]).format(**render_topic_text(topic, history[0]))
        return build_turn(q, a, topic=f"{topic}최초참조", is_reference=True)
    q = pick(rnd, spec["ref_latest_q"])
    a = pick(rnd, spec["ref_latest_a"]).format(**render_topic_text(topic, history[-1]))
    return build_turn(q, a, topic=f"{topic}최신참조", is_reference=True)

def add_noise_burst(rnd: random.Random, conv: List[Turn], min_n: int = 0, max_n: int = 2):
    n = rnd.randint(min_n, max_n)
    for _ in range(n):
        conv.append(make_smalltalk_turn(rnd) if rnd.random() < 0.75 else make_meta_turn(rnd))

def weighted_choice(rnd: random.Random, items: List[Tuple[str, float]]) -> str:
    total = sum(w for _, w in items)
    x = rnd.random() * total
    acc = 0.0
    for name, w in items:
        acc += w
        if x <= acc:
            return name
    return items[-1][0]



def sample_body_steps(rnd: random.Random) -> int:
    x = rnd.random()
    if x < GEN_LONG_CONV_PROB:
        lo, hi = GEN_BODY_STEPS_LONG
    elif x < GEN_LONG_CONV_PROB + GEN_MEDIUM_CONV_PROB:
        lo, hi = GEN_BODY_STEPS_MEDIUM
    else:
        lo, hi = GEN_BODY_STEPS_SHORT
    return rnd.randint(lo, hi)


def add_noise_burst_scaled(rnd: random.Random, conv: List[Turn], long_mode: bool):
    lo, hi = GEN_NOISE_BURST_LONG if long_mode else GEN_NOISE_BURST_SHORT
    n = rnd.randint(lo, hi)
    for _ in range(n):
        if rnd.random() < 0.65:
            conv.append(make_smalltalk_turn(rnd))
        else:
            conv.append(make_meta_turn(rnd))


def add_distractor_block(rnd: random.Random, conv: List[Turn], state: Dict[str, List[str]], chosen_topics: List[str]):
    n = rnd.randint(*GEN_DISTRACTOR_BLOCK_LEN)
    available = [t for t in chosen_topics if t in state]

    for _ in range(n):
        if available and rnd.random() < 0.55:
            topic = pick(rnd, available)
            current = state[topic][-1]
            action = weighted_choice(
                rnd,
                [
                    ('reason', 1.0),
                    ('revisit', 1.6),
                    ('compare', 0.8),
                    ('update', 1.2),
                ],
            )

            if action == 'reason':
                conv.append(make_reason_turn(rnd, topic, current))
            elif action == 'revisit':
                conv.append(make_revisit_turn(rnd, topic, current))
            elif action == 'compare':
                conv.append(make_compare_turn(rnd, topic, current))
            else:
                new_val = pick_other(rnd, TOPIC_BANK[topic]['values'], current)
                state[topic].append(new_val)
                conv.append(make_update_turn(rnd, topic, new_val))
        else:
            if rnd.random() < 0.7:
                conv.append(make_smalltalk_turn(rnd))
            else:
                conv.append(make_meta_turn(rnd))

def generate_conversations(n: int = 200, seed: int = 42) -> List[List[Turn]]:
    rnd = random.Random(seed)
    topics = list(TOPIC_BANK.keys())
    conversations: List[List[Turn]] = []

    for i in range(n):
        conv: List[Turn] = []
        state: Dict[str, List[str]] = {}
        first_fact_turn_idx: Dict[str, int] = {}

        gq, ga = GREETING_POOL[i % len(GREETING_POOL)]
        conv.append(build_turn(gq, ga, topic="인사", is_reference=False))

        chosen_topics = rnd.sample(topics, rnd.randint(GEN_INIT_TOPICS_MIN, GEN_INIT_TOPICS_MAX))
        initial_count = rnd.randint(2, min(4, len(chosen_topics)))
        initial_topics = rnd.sample(chosen_topics, initial_count)

        for topic in initial_topics:
            val = pick(rnd, TOPIC_BANK[topic]["values"])
            state[topic] = [val]
            conv.append(make_intro_turn(rnd, topic, val))
            first_fact_turn_idx.setdefault(topic, len(conv) - 1)

            if rnd.random() < 0.9:
                conv.append(make_reason_turn(rnd, topic, val))

            add_noise_burst_scaled(rnd, conv, long_mode=False)

        body_steps = sample_body_steps(rnd)
        long_mode = body_steps >= GEN_BODY_STEPS_MEDIUM[0]

        forced_early_topics = set()
        if rnd.random() < GEN_FORCED_EARLY_FACT_PROB:
            early_candidates = [t for t in chosen_topics if t in state]
            rnd.shuffle(early_candidates)
            forced_early_topics = set(early_candidates[:rnd.randint(1, min(3, len(early_candidates)))])

        for step_idx in range(body_steps):
            available = [t for t in chosen_topics if t in state]
            unseen = [t for t in chosen_topics if t not in state]

            if long_mode and rnd.random() < GEN_DISTRACTOR_BLOCK_PROB:
                add_distractor_block(rnd, conv, state, chosen_topics)
                continue

            action = weighted_choice(
                rnd,
                [
                    ("intro_new", 0.8 if unseen else 0.0),
                    ("reason", 1.0 if available else 0.0),
                    ("revisit", 1.6 if available else 0.0),
                    ("update", 1.4 if available else 0.0),
                    ("compare", 1.0 if available else 0.0),
                    ("noise", 1.4),
                    ("meta", 0.8),
                ],
            )

            if action == "intro_new" and unseen:
                topic = pick(rnd, unseen)
                val = pick(rnd, TOPIC_BANK[topic]["values"])
                state[topic] = [val]
                conv.append(make_intro_turn(rnd, topic, val))
                first_fact_turn_idx.setdefault(topic, len(conv) - 1)

                if rnd.random() < 0.8:
                    conv.append(make_reason_turn(rnd, topic, val))

                add_noise_burst_scaled(rnd, conv, long_mode=long_mode)
                continue

            if action in {"reason", "revisit", "update", "compare"} and available:
                topic = pick(rnd, available)
                current = state[topic][-1]

                if action == "reason":
                    conv.append(make_reason_turn(rnd, topic, current))
                elif action == "revisit":
                    conv.append(make_revisit_turn(rnd, topic, current))
                elif action == "compare":
                    conv.append(make_compare_turn(rnd, topic, current))
                else:
                    new_val = pick_other(rnd, TOPIC_BANK[topic]["values"], current)
                    state[topic].append(new_val)
                    conv.append(make_update_turn(rnd, topic, new_val))

                add_noise_burst_scaled(rnd, conv, long_mode=long_mode)
                continue

            if action == "meta":
                conv.append(make_meta_turn(rnd))
            else:
                conv.append(make_smalltalk_turn(rnd))

        tail_topics = list(state.keys())
        rnd.shuffle(tail_topics)

        forced_far_refs = []
        if forced_early_topics:
            for t in tail_topics:
                if t in forced_early_topics:
                    forced_far_refs.append(t)

        ref_topics = forced_far_refs[:]
        for t in tail_topics:
            if t not in ref_topics:
                ref_topics.append(t)

        ref_count = min(rnd.randint(GEN_TAIL_REF_MIN, GEN_TAIL_REF_MAX), len(ref_topics))

        add_distractor_block(rnd, conv, state, chosen_topics)

        for topic in ref_topics[:ref_count]:
            mode = "latest"
            if len(state[topic]) > 1 and rnd.random() < 0.50:
                mode = "first"

            add_noise_burst_scaled(rnd, conv, long_mode=True)
            conv.append(make_reference_turn(rnd, topic, state[topic], mode))

        conversations.append(conv)

    return conversations



def generator_diagnostics(convs: List[List[Turn]]) -> Dict[str, float]:
    topic_counter = Counter()
    ref_counter = Counter()
    update_counter = 0
    revisit_counter = 0
    meta_counter = 0
    noise_counter = 0
    turn_lengths = []
    prompt_uniques = set()

    for conv in convs:
        turn_lengths.append(len(conv))
        for t in conv:
            prompt_uniques.add(t.prompt)
            base = t.topic.replace("수정", "").replace("재진입", "").replace("비교", "").replace("최초참조", "").replace("최신참조", "")
            topic_counter[base] += 1
            if "참조" in t.topic:
                ref_counter[t.topic] += 1
            if "수정" in t.topic:
                update_counter += 1
            if "재진입" in t.topic:
                revisit_counter += 1
            if t.topic == "메타":
                meta_counter += 1
            if t.topic == "잡담":
                noise_counter += 1

    total_turns = sum(turn_lengths) if turn_lengths else 0
    sorted_lengths = sorted(turn_lengths)

    def pct(q: float) -> float:
        if not sorted_lengths:
            return 0.0
        idx = min(len(sorted_lengths) - 1, int(q * (len(sorted_lengths) - 1)))
        return float(sorted_lengths[idx])

    return {
        "num_conversations": len(convs),
        "avg_turns_per_conv": round(sum(turn_lengths) / max(len(turn_lengths), 1), 2),
        "p50_turns": pct(0.50),
        "p90_turns": pct(0.90),
        "max_turns": max(turn_lengths) if turn_lengths else 0,
        "unique_prompt_forms": len(prompt_uniques),
        "update_turns": update_counter,
        "revisit_turns": revisit_counter,
        "meta_turns": meta_counter,
        "noise_turns": noise_counter,
        "reference_turns": sum(ref_counter.values()),
        "topic_name_turns": topic_counter["이름"],
        "topic_age_turns": topic_counter["나이"],
        "topic_food_turns": topic_counter["음식"],
        "topic_animal_turns": topic_counter["동물"],
        "topic_color_turns": topic_counter["색깔"],
        "topic_place_turns": topic_counter["장소"],
        "total_turns": total_turns,
    }
