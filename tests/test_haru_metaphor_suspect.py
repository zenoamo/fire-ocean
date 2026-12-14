"""Markerless copula metaphor: semantic type mismatch.

Invented cases only, no sealed material.  An abstract subject
equated with a concrete predicate (時間は金だ) is held
uncertain as metaphor_suspect in both implementations;
compatible literal copula types (東京は日本の首都だ,
金は金属だ, 音楽は芸術だ, 田中さんは医師だ) stay asserted.
"""

from fire_ocean.haru_gate import validate_language_result
from fire_ocean.haru_independent import validate_independent
from fire_ocean.haru_language import analyze, metaphor_suspect_cues_in

METAPHOR = (
    "時間は金だ", "人生は旅だ", "心は海だ", "愛は炎だ",
    "言葉は刃だ", "沈黙は金だ", "希望は光だ", "夢は翼だ",
    "記憶は宝だ", "運命は糸だ", "自由は翼だ", "孤独は氷だ",
    "怒りは火だ", "悲しみは雨だ", "知識は武器だ", "経験は宝だ",
    "歴史は鏡だ", "未来は扉だ", "音楽は薬だ", "笑顔は太陽だ",
    "声は楽器だ", "視線は矢だ", "勇気は盾だ", "信頼は橋だ",
    "友情は宝だ", "青春は嵐だ", "死は眠りだ", "真実は光だ",
    "嘘は毒だ", "約束は鎖だ",
)
LITERAL = (
    "東京は日本の首都だ", "水は液体だ", "金は金属だ",
    "猫は動物だ", "犬は哺乳類だ", "富士山は山だ",
    "太平洋は海だ", "太陽は恒星だ", "月は衛星だ",
    "地球は惑星だ", "鉄は金属だ", "氷は固体だ", "雪は結晶だ",
    "雨は降水だ", "車は乗り物だ", "飛行機は航空機だ",
    "田中さんは医師だ", "佐藤さんは教師だ", "この建物は学校だ",
    "あの店は本屋だ", "日本は島国だ", "北海道は島だ",
    "桜は花だ", "松は木だ", "鯛は魚だ", "鷹は鳥だ",
    "馬は動物だ", "塩は調味料だ", "砂糖は甘味料だ",
    "音楽は芸術だ", "愛は感情だ", "時間は概念だ",
    "自由は権利だ", "平和は状態だ", "数学は学問だ",
    "怒りは感情だ", "孤独は状態だ", "真実は事実だ",
    "正義は理念だ", "勇気は美徳だ",
)


def test_metaphor_detection_rate():
    detected = [t for t in METAPHOR if metaphor_suspect_cues_in(t)]
    assert len(detected) / len(METAPHOR) > 0.5
    assert len(detected) == len(METAPHOR)


def test_literal_false_hold_rate_low():
    held = [t for t in LITERAL if metaphor_suspect_cues_in(t)]
    assert len(held) / len(LITERAL) < 0.1
    assert held == []


def test_metaphor_held_uncertain_not_asserted():
    claim = analyze("時間は金だ。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "metaphor_suspect"
    assert claim.cues == ("金",)
    # Gate contract is consistent (PASS) but the uncertain
    # claim is not admitted as settled evidence.
    report = validate_language_result(
        "時間は金だ。", analyze("時間は金だ。"))
    assert report.admitted is False


def test_person_and_animate_metaphor():
    for text in ("彼は嵐だ。", "田中さんは太陽だ。", "猫は宝だ。",
                 "彼の心は氷だ。"):
        claim = analyze(text).claims[0]
        assert claim.kind == "uncertain", text
        assert claim.reason == "metaphor_suspect", text


def test_person_role_and_negation_stay_literal():
    assert analyze("彼は学生だ。").claims[0].kind == "asserted"
    assert analyze("田中さんは医師だ。").claims[0].kind == "asserted"
    claim = analyze("時間は金ではない。").claims[0]
    assert claim.kind == "negated"


def test_independent_checker_agrees():
    # Uncertain metaphor claim verifies; the checker has its
    # own lexicon/rule and recognises the held cue.
    text = "時間は金だ。"
    report = validate_independent(text, analyze(text))
    assert report.decision != "FAIL"
    literal = "東京は日本の首都だ。"
    report = validate_independent(literal, analyze(literal))
    assert report.decision == "PASS"
