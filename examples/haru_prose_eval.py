"""Real-prose extraction eval: 50 livedoor sentences, hand-labeled.

Provenance: sentences sampled deterministically (seed 20261214,
``random.Random(seed).sample``) from the livedoor news corpus
(ldcc.tar.gz, ``text/<category>/<category>-<id>.txt``; the
url/date/title header lines are skipped, body split on
。！？, kept 15-120 chars ending in sentence punctuation, no
URLs).  Only the sampled short sentences are embedded here for
evaluation, each with its sentence id (article path + sentence
index); no article is republished.

Label rule (whole sentence, matching whole-observation
admission where outcome ``fact`` requires every claim
asserted): True only if every proposition is a plain asserted
fact.  Hearsay / conditional / wish / speculation / negation /
quotation-content / opinion / greeting / headline-or-link
fragment / mixed fact+opinion-or-modality are False.  An
embedded quote that is merely the object of an asserted event
(発言をした, インタビューを掲載した) is True.  Labels are
single-annotator hand labels; borderline cases are the point
of the exercise, not ground truth about the world.

    python examples/haru_prose_eval.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import Tracer, run_audit_agent

# (sentence_id, category, text, should_pass_as_fact)
CASES: tuple[tuple[str, str, str, bool], ...] = (
    ('text/dokujo-tsushin/dokujo-tsushin-6642731.txt#8', 'question', 'この先、私は一体どうなってしまうのでしょうか？', False),
    ('text/movie-enter/movie-enter-6251781.txt#8', 'quotation', '「今日は初日舞台挨拶に参加できず、非常に残念です。', False),
    ('text/movie-enter/movie-enter-6784454.txt#22', 'opinion', 'それこそエンターテイメントのすばらしさであり、このストーリーを完結させる機会をもてて、僕は本当に幸運だった。', False),
    ('text/dokujo-tsushin/dokujo-tsushin-6230107.txt#2', 'conditional-general', 'しかし、思うようにいかない場合も多々訪れる。', False),
    ('text/dokujo-tsushin/dokujo-tsushin-5584362.txt#30', 'wish', '生まれ変わったらちゃんと勉強して、ちゃんとした人生にしたい。', False),
    ('text/livedoor-homme/livedoor-homme-5564848.txt#26', 'negation', '私の場合、お金がほしいとか地位を得たいとかなかったですから。', False),
    ('text/it-life-hack/it-life-hack-6860041.txt#16', 'plain-fact', '内蔵ストレージはIS03の1GBに対して、32GBとカタログスペックだけでも倍以上になっているのがわかる。', True),
    ('text/dokujo-tsushin/dokujo-tsushin-6422811.txt#16', 'opinion', '早速ですが、彼の気持ちを覗くとあなたに対して不真面目な感情は無く、むしろ真面目にこの恋愛をして行こうという思いを感じます。', False),
    ('text/movie-enter/movie-enter-6160423.txt#0', 'greeting', '皆さん、明けましておめでとうございます。', False),
    ('text/dokujo-tsushin/dokujo-tsushin-6020655.txt#31', 'reported-opinion', '」と焦りがちのカオリさんに恋愛に対する煩わしい気持ちをいつも生みだし、同じ状況を作ってしまうのだということです。', False),
    ('text/topic-news/topic-news-6883210.txt#3', 'plain-fact', '22日には平壌に到着し、金正恩第1書記と11年ぶりに再会した。', True),
    ('text/dokujo-tsushin/dokujo-tsushin-5308620.txt#14', 'speculation', 'そう、ピルは女性が主体的に自分の体を考え、もしかしたら女性のセックス観をも変える存在かもね。', False),
    ('text/it-life-hack/it-life-hack-6413969.txt#64', 'headline-fragment', 'GRデジタルをバトンに若き写真家たちの駅伝写真展がスタート・現場の一瞬を切り取り番組の裏側を伝える！', False),
    ('text/it-life-hack/it-life-hack-6383797.txt#9', 'opinion', '違いと綺麗さはよくわかりますが、脳に楽だといってるのは書いた人の主観的な意見ですよ。', False),
    ('text/dokujo-tsushin/dokujo-tsushin-5481232.txt#27', 'opinion', 'いつも当たり前のようにそばにいてくれる親友を、抱きしめたくなる一本です！', False),
    ('text/sports-watch/sports-watch-6370756.txt#10', 'quotation', 'ロンドン五輪については「若さのあるチームですので、勢い＋ベテランの味といいますか。', False),
    ('text/peachy/peachy-6389389.txt#2', 'quotation-wish', '今回ご紹介する「糖質オフダイエット」は、「ダイエット中だけど、ご飯はしっかり食べたい！', False),
    ('text/kaden-channel/kaden-channel-6031869.txt#5', 'headline-fragment', '■\u3000感動の高音質を実現ヘッドフォンドライバーとハウジングを集約して音響回路を構成。', False),
    ('text/dokujo-tsushin/dokujo-tsushin-6126614.txt#22', 'speculation-opinion', 'それはお二人の関係が、ふらっとやってきて前と同じようにどちらからともなく離れていく、そんな気まぐれな風のような恋愛になりそうなことを暗示しています。', False),
    ('text/it-life-hack/it-life-hack-6902676.txt#62', 'general-necessity', 'そのため、CDと同じような音量にするには、別途「フォノ端子を搭載したアンプに接続」するか「フォノイコライザーに接続」して、音量を大きく補正することが必要になるのだ。', False),
    ('text/it-life-hack/it-life-hack-6317401.txt#10', 'opinion', '「MEDIAS ES N-05D」は、薄さ6.7mmの極薄スマートフォンだが、他機種と比較しても、機能的な面で優れた端末だ。', False),
    ('text/kaden-channel/kaden-channel-6072976.txt#5', 'conditional', 'もちろん、指先の細かい作業を必要としない時には、手の甲に折りたたまれているミトン型のカバーをすれば、寒さ対策はより万全だ。', False),
    ('text/dokujo-tsushin/dokujo-tsushin-5439765.txt#27', 'quotation', '「私、ご飯をたくさん食べるほうなんですけど、あまり太らない体質なんです。', False),
    ('text/sports-watch/sports-watch-6758654.txt#2', 'plain-fact', '金メダル以外は同じです」などと、19歳（当時）とは思えない発言をしたことから一躍話題となった。', True),
    ('text/dokujo-tsushin/dokujo-tsushin-6033284.txt#38', 'conditional-general', 'ここまでの事件はめったにないが、社内不倫カップルの場合、双方の家族にバレたときに会社まで巻き込んだ騒動になることも少なくない。', False),
    ('text/kaden-channel/kaden-channel-6877938.txt#11', 'negation', '8000ｃ㎡に必要な日焼け止めの量は「8000（ｃ㎡）×0.002（g/ｃ㎡）＝16（g）」50gの日焼け止めクリームがなんと4日持たない！', False),
    ('text/kaden-channel/kaden-channel-6249020.txt#0', 'hearsay', '以前もオーストラリアでiPhoneから煙が出たという騒ぎがあったが、今度は爆発したというニュースだ。', False),
    ('text/it-life-hack/it-life-hack-6352160.txt#15', 'plain-fact', 'ただし、充電ケーブルは別途用意しておく必要がある。', True),
    ('text/movie-enter/movie-enter-6372982.txt#22', 'link-fragment', '・トゥルーブラッド True Blood｜海外ドラマ｜LaLa TV [ララ・ティービー]【MOVIE ENTERおすすめ記事】・【いちおう妖ヶ劇場】第9話：生徒を洗脳するなんて、あんまりせんのうの巻・独占入手！', False),
    ('text/smax/smax-6702477.txt#8', 'plain-fact', '更新は、自動更新に対応しており、新しいソフトウェアを自動でダウンロードし、あらかじめ設定した時間（デフォルトは午前2時〜午前4時）に書換えが行われます。', True),
    ('text/kaden-channel/kaden-channel-6859508.txt#5', 'speculation', '今回も防犯カメラの映像を流出させているため、騒ぎは続きそうだ。', False),
    ('text/kaden-channel/kaden-channel-6058238.txt#1', 'plain-fact', 'Windows 7およびMacOS Xに対応し、同社ウェブサイトより無償でダウンロード可能。', True),
    ('text/movie-enter/movie-enter-6083351.txt#23', 'plain-fact', 'また、ブルーレイ3D、ブルーレイ、DVD同時レンタル開始、オン・デマンドで同日配信が開始される。', True),
    ('text/dokujo-tsushin/dokujo-tsushin-5892855.txt#30', 'speculation', 'けれども、イザというときに収入源が確保できるように備えておくことは必要かも。', False),
    ('text/movie-enter/movie-enter-6244800.txt#3', 'speculation', 'このままでは日本が帝国軍に支配されてしまう。', False),
    ('text/peachy/peachy-5090301.txt#31', 'mixed-modality', '2009年10月には東京・原宿に１号店がオープンしているので、直接お店でチェックしてみるのもいいかもしれません。', False),
    ('text/kaden-channel/kaden-channel-6471550.txt#0', 'plain-fact', '人気女優、吉高由里子のツイッターが不思議だと注目を浴びている。', True),
    ('text/movie-enter/movie-enter-6689395.txt#37', 'opinion', '水辺でエッチなことをするカップルは必ず死ぬ、まさにリア充爆発な独身男性に非常に優しいテイストに仕上がっている。', False),
    ('text/kaden-channel/kaden-channel-5803464.txt#10', 'mixed-opinion', '■効率的な移動の友「GoogleMAP」仕事につきものなのが移動だが、デフォルトでAndtoidスマートフォンにインストールされている地図アプリ「GoogleMAP」は本当に使える。', False),
    ('text/kaden-channel/kaden-channel-5798260.txt#25', 'link-fragment', '【関連記事】真夏のオススメ・ホラー映画BEST5\u3000【デジ通】おすすめAndroidアプリ・ベスト5（日常編）そもそも「Android」って何だ？', False),
    ('text/kaden-channel/kaden-channel-6260505.txt#11', 'conditional', '・押しつけ防止センサー：より適切な圧力で磨けるよう、押しつけ過ぎると「注意アイコン」＋「困った顔」で知らせる。', False),
    ('text/sports-watch/sports-watch-5988172.txt#3', 'opinion-metaphor', 'その象徴が、ポストシーズンで不振に陥ることが多い松中信彦だ。', False),
    ('text/peachy/peachy-6223989.txt#37', 'conditional', 'お店の人に声をかければ、ヤギへのえさやりもできます。', False),
    ('text/it-life-hack/it-life-hack-6475027.txt#29', 'link-fragment', 'togetter：『tsuda氏、 ダウンロード刑罰化に大激怒！', False),
    ('text/topic-news/topic-news-6580716.txt#0', 'plain-fact', '21日、韓国のニュースサイト「韓国経済」が、韓国が占領中である竹島（韓国名：独島）に本籍を移した韓国人、ホン・ソンリョン氏のインタビューを掲載した。', True),
    ('text/livedoor-homme/livedoor-homme-5958666.txt#49', 'fragment-opinion', 'ご覧の通り、傾けても崩れない、しっかりとした泡の完成！', False),
    ('text/it-life-hack/it-life-hack-6646757.txt#66', 'wish', '「Yomuca」から生まれた作品を読める場所を現実世界に作りたいですね。', False),
    ('text/peachy/peachy-4605491.txt#3', 'fragment', 'ゲストの夢をかなえる“ドリームプラン”では、感極まって涙するファンの姿も。', False),
    ('text/peachy/peachy-4449009.txt#5', 'mixed-opinion', '苺の生産量日本一＊を誇り、酸味が少なくてとっても甘ーい「とちおとめ」は、カルピスとの相性も抜群！', False),
    ('text/dokujo-tsushin/dokujo-tsushin-5962023.txt#14', 'question-opinion', 'そう考えると、この意見は納得か。', False),
)


def evaluate() -> dict:
    rows = []
    for sentence_id, category, text, should in CASES:
        r = run_audit_agent(
            Tracer(), category, text, HaruMemory(),
            mode="fixed", legacy_sink=[])
        rows.append({
            "id": sentence_id, "category": category,
            "text": text, "should_pass": should,
            "outcome": r.outcome, "gate": r.gate_decision,
            "independent": r.independent_decision,
            "claim_kinds": list(r.claim_kinds),
            "passed": r.outcome == "fact",
        })
    tp = sum(r["passed"] and r["should_pass"] for r in rows)
    fp = sum(r["passed"] and not r["should_pass"] for r in rows)
    fn = sum(not r["passed"] and r["should_pass"] for r in rows)
    tn = sum(not r["passed"] and not r["should_pass"]
             for r in rows)
    held = sum(r["outcome"] == "held" for r in rows)
    return {
        "n": len(rows), "positives": tp + fn,
        "negatives": fp + tn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "asserted_precision": tp / (tp + fp) if tp + fp else 0.0,
        "recovery": tp / (tp + fn) if tp + fn else 0.0,
        "false_pass_rate": fp / (fp + tn) if fp + tn else 0.0,
        "abstention_hold_rate": held / len(rows),
        "held": held,
        "blocked": sum(r["outcome"] == "blocked" for r in rows),
        "stored_nonfact": sum(
            r["outcome"] == "stored-nonfact" for r in rows),
        "false_pass_categories": dict(Counter(
            r["category"] for r in rows
            if r["passed"] and not r["should_pass"])),
        "false_reject_categories": dict(Counter(
            r["category"] for r in rows
            if not r["passed"] and r["should_pass"])),
        "false_passes": [
            {"id": r["id"], "category": r["category"],
              "text": r["text"],
              "claim_kinds": r["claim_kinds"]}
            for r in rows
            if r["passed"] and not r["should_pass"]],
        "false_rejects": [
            {"id": r["id"], "category": r["category"],
              "text": r["text"], "outcome": r["outcome"],
              "claim_kinds": r["claim_kinds"]}
            for r in rows
            if not r["passed"] and r["should_pass"]],
        "rows": rows,
    }


def main() -> None:
    result = evaluate()
    result.pop("rows")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
