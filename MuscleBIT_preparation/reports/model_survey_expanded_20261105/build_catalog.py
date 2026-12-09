"""Build a cited research catalog. Does not train or alter recognition code."""
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
OLD = REPORTS / 'SilentLink_モデル調査_20261105.md'
OUT = REPORTS / 'SilentLink_モデル調査_拡張版_20261105.md'

FAMILIES = [
    '筋電専用システム・系列認識・音声生成',
    '複合センサ・耳周囲信号',
    '特徴量・古典分類・半教師あり学習',
    '時系列の距離・辞書・区間・特徴分類',
    'ニューラル時系列・時間周波数画像',
    '状態空間・連続時間・reservoir',
    'グラフ・spiking',
    '自己教師あり・時系列基盤・少数例学習',
    '共分散・Riemannian幾何',
    '表形式ニューラル・表形式基盤',
    '音声認識アーキテクチャの転用',
]
NEW_FAMILY = {
    '筋電専用研究': 0, '複合センサ研究': 1,
    '特徴量分類・学習方式の追加': 2,
    '時系列分類の追加': 3, '時系列距離＋近傍分類': 3,
    'ニューラル時系列の追加': 4, '状態空間・連続時間': 5,
    'グラフ・スパイク': 6, '自己教師あり・事前学習': 7,
    '分類向け基盤モデル': 7, '共分散・幾何学': 8,
    '表形式ニューラル・基盤': 9,
    '音声認識アーキテクチャからの転用': 10,
}

records = []
for line in OLD.read_text().splitlines():
    if not re.match(r'^\| \d{2} \|', line):
        continue
    cells = [c.strip() for c in line.strip('|').split('|')]
    old_id, name, stage_evidence, note, refs = cells
    n = int(old_id)
    stage, evidence = stage_evidence.split('／', 1)
    family = 2 if n <= 26 else 3 if n <= 44 else 4 if n <= 62 else 0 if n <= 72 else 7
    if n in (74, 80): family = 0
    if n in (76, 77): family = 8
    if n == 78: family = 1
    tier = 'Silent Link実測' if n == 1 else '複合センサ等' if n == 78 else '筋電研究' if '筋電' in evidence else '汎用・転用'
    verification = '前回調査の出典を継承（全文精読を一律には意味しない）'
    urls = re.findall(r'https?://[^\s)>]+', refs)
    if n == 47:
        evidence = '無声筋電'
        tier = '筋電研究'
        note = '2019年の非可聴発話研究でCWT＋CNNを実証。前回の「転用」評価を訂正。4ch日本語での有効性は未検証。'
        urls = ['https://cse.lmu.edu/media/lmucse/departments/electricalengineering/CPaper11.pdf']
        verification = '研究機関公開の原著本文で確認'
    if n == 55:
        verification = '会議の公式要旨。1人・10単語の比較で、本文と再現コードは未確認'
    if n == 78:
        urls = ['https://www.mdpi.com/1424-8220/25/19/6168']
        verification = '原著の要旨・本文抜粋。筋電とEEGの複合研究'
    records.append(dict(
        id=f'SL{n:03}', previous_id=old_id, added_this_expansion=False,
        name=name, family=FAMILIES[family], category='前回一覧から継承',
        evidence=evidence, evidence_tier=tier,
        input='集約特徴' if n <= 26 else '時系列・特徴表現（構成は注記参照）',
        task='分類' if n <= 62 else '系列認識・音声生成・表現学習（注記参照）',
        note=note, source_urls=urls, verification=verification,
        previous_stage=stage,
    ))
assert len(records) == 80
additional = json.loads((HERE / 'additional_models.json').read_text())
for item in additional:
    row = dict(item)
    if row['category'] == '時系列分類の追加':
        row['input'] = '系列（単変量／多変量の対応は実装ごとに確認が必要）'
    if row['name'] == 'Rotation Forest':
        row['input'] = '時系列から抽出した特徴ベクトル'
    if row['name'] == 'Squeezeformer＋CTC':
        row['source_urls'].append('https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html')
    row['id'] = f'SL{len(records)+1:03}'
    row['previous_id'] = None
    row['added_this_expansion'] = True
    row['family'] = FAMILIES[NEW_FAMILY[row['category']]]
    row['evidence_tier'] = '複合センサ等' if row['category'] == '複合センサ研究' else '筋電研究' if row['category'] == '筋電専用研究' else '汎用・転用'
    records.append(row)

counts = Counter(r['family'] for r in records)
tiers = Counter(r['evidence_tier'] for r in records)
sources = sorted({u for r in records for u in r['source_urls']})
actions = json.loads((HERE / 'search_protocol.json').read_text())
query_count = actions['query_count']
assert len(records) == 286
assert len({r['id'] for r in records}) == len(records)
assert len({re.sub(r'\W+', '', r['name']).casefold() for r in records}) == len(records)
assert all(r['source_urls'] and r['verification'] and r['note'] for r in records)

catalog = dict(
    title='Silent Link 関連モデル・構成カタログ', date='2026-11-05',
    count=len(records), additional_count=len(additional),
    counting_unit='名称付きモデル・変種・論文システム・分類器との構成。独立した原理や実証済み筋電モデルの種類数ではない。',
    family_counts=dict(counts), evidence_tier_counts=dict(tiers),
    unique_catalog_source_urls=len(sources), models=records,
)
(HERE / 'catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2)+'\n')
(HERE / 'sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2)+'\n')

intro = f'''# Silent Link：関連モデル・構成の拡張調査

調査基準日：2026年11月5日。前回80項目に206項目を追加し、**286項目**を収録した。カタログの出典は重複を除いて{len(sources)} URL。URL数は論文数ではなく、同一論文の別公開先や公式実装資料も含む。

前回は今のデータで導入しやすい候補を重視し、専用研究にも見落としがあった。本版は、筋電による発話認識・音声生成の専用研究から、古典分類、時系列分類、自己教師あり学習、基盤モデル、表形式学習、音声認識からの転用までを広げた調査である。

**286は独立した認識原理の数でも、顔筋電で実証されたモデルの数でもない。** 同系列の変種、encoder＋分類ヘッド、特徴＋分類器、論文固有のシステムを含む。語彙や層数、ハイパーパラメータ、checkpointの違いをすべて別件に数えてはいない。本文確認・要旨確認・公式APIの掲載確認を区別した。「世界中のすべて」を取り切ったとは証明できず、非公開モデルや未索引の学位論文等は残る。

## 収録範囲と確認水準

Silent Linkの4ch・1 kHzの顔筋電に関係するモデルを中心とした。対象の広さを優先し、高密度筋電、有声筋電、筋電＋EEG等も関連枠として掲載している。EEG単独、読唇、超音波、レーダー、侵襲型脳信号による発話モデルの全件リストではない。また、世の中の全画像分類器・全LLMの銘柄一覧でもない。

| 根拠の大区分 | 件数 | 意味 |
|---|---:|---|
| Silent Link実測 | {tiers['Silent Link実測']} | このプロジェクトの現行モデル |
| 筋電研究 | {tiers['筋電研究']} | 当該方式または近縁構成の筋電発話研究を確認。有声・無声、入力条件の差は各行参照 |
| 複合センサ等 | {tiers['複合センサ等']} | EEG、画像、振動、耳周囲信号等を含む。4ch筋電単独の実績とは扱わない |
| 汎用・転用 | {tiers['汎用・転用']} | 原論文・公式実装等で存在を確認。顔筋電での有効性は未検証 |

- **原著本文**：研究者が公開した本文で構成・条件を確認したもの。全実験の再現やコード監査はしていない。
- **原著要旨／本文抜粋**：公開要旨や取得できた部分まで。未取得の詳細を推測して補っていない。
- **公式モデル一覧／公式API**：実装元の掲載を確認。各モデルの原論文をすべて精読した、という意味ではない。
- **転用**：入力投影、chの扱い、分類・系列ヘッド、再学習が必要な設計候補。学習済み重みを4ch筋電へそのまま使えるとはしない。汎用モデルの入力欄は筋電への適用案も含み、全実装が4chに対応するという意味ではない。

## 前回から増えた専用研究で注目すべきもの

### 同じMuscleBITを使うKDE-SSI

**BITalino MuscleBIT・OpenSignals・3ch・1000 Hz**を用いる研究が見つかった。顔の3筋から26 NATO単語を収録し、ResNet系の教師アンサンブルを学生ネットへ蒸留する。5人、各語30回、合計3900標本で、著者は85.9%のtest accuracyを報告する。これはSilent Linkの5母音65.3%と直接比較できない。機器が近いので、入力の前処理・包絡・収録手順・学生モデルの設計を読む価値が高い。[著者公開論文](https://laiwenq.github.io/assets/pdf/kde_ssi.pdf)

### 分類、連続認識、音声生成で系統が違う

- **PICNN、SVIT-SSR**：単語等の分類を扱う筋電専用構成。InceptionやViTという一般名だけでは見落とす個別研究。[PICNN](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.971446/full)、[SVIT-SSR](https://ietresearch.onlinelibrary.wiley.com/doi/abs/10.1049/ell2.13285)
- **PhonoBridge**：chを考慮した筋電→音素の前段とLLMの文章復元を分ける。前段の誤り傾向で音素を壊すEPGAを導入する2026年10月のプレプリント。[原稿](https://arxiv.org/abs/2610.27678)
- **Stream-ETS、Diff-ETS、DiffMV-ETS、SU-E2S、GETS**：逐次合成、拡散生成、soft speech units、複数音色、認識による生成誘導など、音声出力側にも別系統がある。[Stream-ETS](https://www.csl.uni-bremen.de/cms/images/documents/publications/ScheckIvucicRenSchultz-ITG23.pdf)、[Diff-ETS](https://arxiv.org/abs/2405.08021)、[DiffMV-ETS](https://www.isca-archive.org/interspeech_2025/scheck25_interspeech.pdf)、[SU-E2S](https://scheck-k.github.io/su-e2s-demo/)、[GETS](https://www.isca-archive.org/interspeech_2026/lee26r_interspeech.html)
- **NASAのwavelet＋NN、HMMの音韻特徴束、SGMM＋話者適応、unit selection**：深層学習以前の分類・系列認識・音声検索連結も含めた。[NASA 2003](https://ntrs.nasa.gov/citations/20030018896)、[音韻特徴束HMM](https://publikationen.bibliothek.kit.edu/1000026321)、[SGMM研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC6168082/)、[unit selection](https://www.isca-archive.org/interspeech_2014/zahner14_interspeech.pdf)

### 前回の訂正

前回47番のCWT＋CNNは「転用」としたが、2019年の顔筋電による非可聴発話分類の原著が確認できたため、本版では筋電研究へ変更した。論文はCWT＋CNNがLSTM系を上回る一方、実験した1D-CNNより良いとはしていない。モデルの複雑さだけで順位を推測しない。[原著本文](https://cse.lmu.edu/media/lmucse/departments/electricalengineering/CPaper11.pdf)

## 全カタログ

SL001–SL080は前回からの継承、SL081以降は今回追加。IDを固定し、分類ごとに並べているため表示順は連番にならない。前回項目のA–D導入段階はJSONに保存したが、この版では網羅範囲と根拠の違いを優先する。

| 分類 | 件数 |
|---|---:|
'''
for family in FAMILIES:
    intro += f'| {family} | {counts[family]} |\n'
intro += '\n'

def cell(value):
    return str(value).replace('|', '／').replace('\n', ' ')

sections = []
for family in FAMILIES:
    sections.append(f'### {family}：{counts[family]}項目\n\n')
    sections.append('| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |\n|---|---|---|---|---|---|\n')
    for row in records:
        if row['family'] != family:
            continue
        refs = '、'.join(f'[資料{i+1}]({u})' for i, u in enumerate(row['source_urls']))
        vals = [row['id'], row['name'], row['input']+'／'+row['task'], row['evidence']+'。'+row['verification'], row['note'], refs]
        sections.append('| '+' | '.join(cell(v) for v in vals)+' |\n')
    sections.append('\n')

outro = '''## 同系列・別名・構成の関係

| 関係 | この一覧での扱い |
|---|---|
| LDA、縮小LDA、OAS-LDA | 同じ分類原理。共分散の推定法が違う比較構成 |
| ROCKET、MiniRocket、MultiRocket、Hydra、Arsenal、MultiRocket–Hydra | 近い畳み込み特徴群。アンサンブルや組合せを別原理とはしない |
| HIVE-COTE 1／2、BOSS／cBOSS、WEASEL／MUSE／WEASEL2 | 同系統の改良・多変量化・アンサンブル |
| 直列CNN＋LSTMと並列LSTM-FCN | 結合の構造が違うので具体的な構成として区別 |
| LITE／LITETime、LITEMV／LITEMVTime | 各単体とアンサンブルを1行にまとめた。多変量版は別行 |
| Mantis／MantisV2、Mamba／Mamba-2 | 同系列の世代差。無関係の新原理とは数えない |
| TabICL／TabICLv2 | 版違いを1行にまとめた |
| Gaddy 2020／2021／直接CTC | 同研究系列。教師目標・音声／文字出力が違う |
| Stream-ETS／Diff-ETS／DiffMV-ETS／SU-E2S | 関連するETS研究系列。逐次性、中間表現、生成法等が異なる |
| GMM分類とGMMによるEMG→音響写像 | モデル族は同じでも推定対象が異なる |
| Conformer分類ヘッドとFastConformer系列認識 | 入力・出力課題と構成が違う。損失の選択だけを別件に増やしていない |
| KAN、ODE、CDE、GNN、S4、Mamba | encoderやネットの骨格。分類出力を含める構成案として記載 |
| SCG、Adam、TANGOS、self-training | 最適化や学習構成。独立アーキテクチャとしての種類数ではない |

同名重複は機械的に確認したが、上位概念と専用実装の意味的な包含関係は残している。例えば一般Transformerと筋電専用のTransformerを両方掲載する。そのため286行を「286の相互に独立したアルゴリズム」と解釈しない。

## 件数に入れずに確認した補助モデル・研究

| 名称・研究 | 役割・扱い | 一次資料 |
|---|---|---|
| STE-GAN | 音声から合成筋電を作る生成器。筋電を認識する分類器と方向が逆 | [著者コード](https://github.com/scheck-k/ste-gan) |
| EMGVoxGAN | ETSの音声波形生成側。前段の筋電認識器とは分ける | [原著](https://www.sciencedirect.com/science/article/abs/pii/S0885230824001360) |
| CoM2S | 信頼度で選別する合成筋電を使った自己学習。有声ETSの学習手順 | [原著、2026改訂](https://arxiv.org/abs/2506.11862) |
| EMG-to-Speech with Fewer Channels | 全8ch事前学習、channel dropout、4–6chへのfine-tuning等の比較。独立新モデルとしては加算しない | [原著](https://arxiv.org/abs/2602.06460) |
| Multi-Subject Pretraining / Short Calibration | 27人・50定型文での事前学習と短時間校正。未見文への結果を含み、閉語彙と自由文の差が重要 | [2026プレプリント](https://arxiv.org/abs/2609.21288) |
| sEMG＋lipreading cross-modal masking | 筋電と読唇を結びつけ、片方の欠落等に備える学習方式。単独分類モデル数に算入しない | [原著](https://arxiv.org/abs/2606.09667) |
| CauKer | 時系列基盤モデル用の合成データ生成。単体を筋電分類器としない | [原著](https://arxiv.org/abs/2508.02879) |
| 2025 fully-dry EMG neckband | SilentWearと関連する先行システム。ハードウェア・学習条件の世代差として参照 | [原著](https://arxiv.org/abs/2509.21964) |
| Around-ear EEG scaling | 耳周囲EEGと過去EEG/EMGの大規模学習。4ch顔筋電単独の実績としては使わない | [原著要旨](https://pubmed.ncbi.nlm.nih.gov/41855656/) |
| 喉頭摘出後の音声復元2026 | 20電極、499の日付・時刻を扱う臨床予備研究。公開要旨まで確認し、モデル詳細は未確認のため加算しない | [原著要旨](https://pubmed.ncbi.nlm.nih.gov/42694022/) |
| 50文CWT＋SVM | 固定50文を選ぶ分類。自由文の書き起こしではない。SVM族の実例として参照 | [原著要旨](https://ieeexplore.ieee.org/abstract/document/11479261) |

言語モデル（n-gram、RNN-LM、Transformer-LM、LLM）、音声SSL（HuBERT、wav2vec 2.0、WavLM）、vocoder（HiFi-GAN、BigVGAN等）は、多くの掲載論文で教師や後段の役割を持つ。全銘柄を筋電モデルの種類数へ足していない。RMS、MAV、MFCC、STFT、CWT、PCA、DTW距離、CTC損失も単体分類器とはしない。

Chronos、TimesFM等の予測向けモデルや、全画像バックボーン・全LLMのサイズ違いを機械的に列挙することは避けた。分類ヘッド等を付ければ研究案は作れるが、無制限に増える組合せを「調査済みの筋電モデル」と数える根拠にはならない。

## 調査方法・残る範囲

英語・日本語のsilent speech、non-audible speech、subvocal recognition、EMG-to-speech、sEMG、顔筋電、黙声を起点に検索した。筋電専用研究の参考文献・著者公開資料から、分類、連続認識、音声生成、装着差・個人差の適応へ追跡した。さらにaeon、sktime、tsai、pyRiemann、TALENT、DeepTab、scikit-learn、NeMo、ESPnet等の公式一覧からモデル族の漏れを補った。レビュー・第三者カタログは発見の手がかりとし、各行は原著または公式資料へリンクした。

今回記録できた検索語とページ確認操作は[search_protocol.json](model_survey_expanded_20261105/search_protocol.json)。前回80件の操作と追加調査冒頭の一部はログに含まれない。検索結果の全ヒット数、全論文を二重選別した件数、論文全文を読んだ総数は算出していない。体系レビューの完全な検索プロトコルを実施したとはしない。

未索引の学位論文、非英語資料、非公開の商用モデル、アクセス不能の詳細、名称のない研究室独自構成は残る。学会発表・プレプリントと査読済み論文も同一ではない。APIにあることと、実行可能性・ライセンス・依存関係・顔筋電性能を検証したことも区別する。

## Silent Linkへ戻したときの判断

現在の実装は**StandardScaler→縮小推定LDA**。4ch・1 kHzから2秒のRMS、MAV、標準偏差、平均絶対一次差分を作る16特徴の分類で、保存済み検証では5母音32/49正解（65.3%）。この値は同一収録内の評価で、新規の別日・再装着性能ではない。[解析コード](../src/analyze_pilot.py)、[比較レポート](model_benchmark_20261105/report.md)

286候補を49試行にすべて調整して最高点だけを選ぶと、偶然に合う候補を選びやすい。広い文献調査と、実験で比較する候補の絞り込みは別工程になる。単語・文章・音声生成へ進めるには、その課題に対応する収録とラベルが必要。異なる語彙、センサ数、話者、分割条件のaccuracy、WER、CER、PERを一つの順位表へ混ぜない。

この作業は文献・公式実装資料の調査であり、モデルを学習・実行・比較したものではない。解析プログラムや収録データは変更していない。

## 保存データ

- [286項目のJSON](model_survey_expanded_20261105/catalog.json)：ID、分類、根拠、入力、課題、注記、確認水準、出典URL。
- [カタログ出典URL一覧](model_survey_expanded_20261105/sources.json)：モデル数・論文数とは別の重複除去URL。
- [追加検索の操作記録](model_survey_expanded_20261105/search_protocol.json)：追跡可能な範囲の検索・ページ確認操作。失敗や無関係候補も含む。
- [前回80項目版](SilentLink_モデル調査_20261105.md)：導入順と評価設計の詳しい説明。
'''
OUT.write_text(intro+''.join(sections)+outro)
print(json.dumps(dict(count=len(records), additional=len(additional), sources=len(sources), recorded_queries=query_count, families=dict(counts), evidence=dict(tiers), report_bytes=OUT.stat().st_size), ensure_ascii=False, indent=2))
