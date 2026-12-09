# Silent Link：関連モデル・構成の拡張調査

収録済みデータの精度再検証は[評価レポート](model_benchmark_20261105/report.md)を参照。調査カタログの掲載数と、実測評価が完了した構成数は異なる。

調査基準日：2026年11月5日。前回80項目に206項目を追加し、**286項目**を収録した。カタログの出典は重複を除いて154 URL。URL数は論文数ではなく、同一論文の別公開先や公式実装資料も含む。

前回は今のデータで導入しやすい候補を重視し、専用研究にも見落としがあった。本版は、筋電による発話認識・音声生成の専用研究から、古典分類、時系列分類、自己教師あり学習、基盤モデル、表形式学習、音声認識からの転用までを広げた調査である。

**286は独立した認識原理の数でも、顔筋電で実証されたモデルの数でもない。** 同系列の変種、encoder＋分類ヘッド、特徴＋分類器、論文固有のシステムを含む。語彙や層数、ハイパーパラメータ、checkpointの違いをすべて別件に数えてはいない。本文確認・要旨確認・公式APIの掲載確認を区別した。「世界中のすべて」を取り切ったとは証明できず、非公開モデルや未索引の学位論文等は残る。

## 収録範囲と確認水準

Silent Linkの4ch・1 kHzの顔筋電に関係するモデルを中心とした。対象の広さを優先し、高密度筋電、有声筋電、筋電＋EEG等も関連枠として掲載している。EEG単独、読唇、超音波、レーダー、侵襲型脳信号による発話モデルの全件リストではない。また、世の中の全画像分類器・全LLMの銘柄一覧でもない。

| 根拠の大区分 | 件数 | 意味 |
|---|---:|---|
| Silent Link実測 | 1 | このプロジェクトの現行モデル |
| 筋電研究 | 58 | 当該方式または近縁構成の筋電発話研究を確認。有声・無声、入力条件の差は各行参照 |
| 複合センサ等 | 7 | EEG、画像、振動、耳周囲信号等を含む。4ch筋電単独の実績とは扱わない |
| 汎用・転用 | 220 | 原論文・公式実装等で存在を確認。顔筋電での有効性は未検証 |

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
| 筋電専用システム・系列認識・音声生成 | 45 |
| 複合センサ・耳周囲信号 | 7 |
| 特徴量・古典分類・半教師あり学習 | 46 |
| 時系列の距離・辞書・区間・特徴分類 | 53 |
| ニューラル時系列・時間周波数画像 | 40 |
| 状態空間・連続時間・reservoir | 13 |
| グラフ・spiking | 5 |
| 自己教師あり・時系列基盤・少数例学習 | 22 |
| 共分散・Riemannian幾何 | 8 |
| 表形式ニューラル・表形式基盤 | 37 |
| 音声認識アーキテクチャの転用 | 10 |

### 筋電専用システム・系列認識・音声生成：45項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL063 | GMM-HMM | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 音素等の状態遷移を扱う古典的連続認識 | [資料1](https://www.isca-archive.org/interspeech_2016/wand16_interspeech.html)、[資料2](https://hmmlearn.readthedocs.io/en/stable/tutorial.html) |
| SL064 | DNN-HMM | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | NNのフレーム出力をHMMで系列化 | [資料1](https://www.isca-archive.org/interspeech_2016/wand16_interspeech.html) |
| SL065 | CNN＋CTC（AlterEgo連続認識） | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 個々の発話の境界を完全に付けずに文字列を学習する構成 | [資料1](https://dspace.mit.edu/entities/publication/bc5261bf-bd37-48b3-8a4f-461e653e419d) |
| SL066 | Digital Voicing 2020 | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 無声・有声の筋電を対応させ、音声目標を移して合成する | [資料1](https://aclanthology.org/2020.emnlp-main.445/) |
| SL067 | CNN＋Transformer＋音素補助学習 | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 生筋電から音声特徴を生成する改良モデル | [資料1](https://aclanthology.org/2021.acl-short.23/) |
| SL068 | CNN＋Transformer＋CTC | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文・著者実装。前回調査の出典を継承（全文精読を一律には意味しない） | 筋電から直接テキストへ。将来の文章認識の有力な参照実装 | [資料1](https://github.com/dgaddy/silent_speech) |
| SL069 | MONA＋LISA | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文・プレプリント。前回調査の出典を継承（全文精読を一律には意味しない） | 筋電と音声の表現を対応づけ、言語モデルで候補のスコアを補正 | [資料1](https://arxiv.org/abs/2403.05583) |
| SL070 | SPD表現＋GRU＋CTC | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文・プレプリント。前回調査の出典を継承（全文精読を一律には意味しない） | ch間の共分散構造から音素列へ。4chへの有効性は別途検証 | [資料1](https://arxiv.org/html/2502.05762v3) |
| SL071 | SpeechNet（SilentWear） | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文・プレプリント。前回調査の出典を継承（全文精読を一律には意味しない） | 小型CNNで8コマンド＋RESTを分類。文章の自由認識ではない | [資料1](https://arxiv.org/html/2603.02847v2)、[資料2](https://github.com/pulp-bio/SilentWear) |
| SL072 | emg2speech | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文・プレプリント。前回調査の出典を継承（全文精読を一律には意味しない） | 筋電を自己教師あり音声表現へ写像して音声生成 | [資料1](https://arxiv.org/abs/2510.23969) |
| SL074 | emg2vecで事前学習したencoder＋認識ヘッド | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 無声発話筋電に直接関係する自己事前学習。後段の課題を設計する | [資料1](https://pubmed.ncbi.nlm.nih.gov/40039986/) |
| SL080 | NWDによる敵対的被験者間適応ネットワーク | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 個人差を減らす表現学習。複数人の収録が前提 | [資料1](https://pubmed.ncbi.nlm.nih.gov/39178906/) |
| SL081 | PICNN（Parallel Inception CNN） | 6ch sEMG・MFSC／固定語彙分類 | 無声筋電。原著本文 | ch別Inceptionを並列処理。2021発表と2022論文は同じ研究系列。 | [資料1](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.971446/full) |
| SL082 | SVIT-SSR | sEMGを視覚表現へ変換／分類 | 無声筋電。原著要旨・本文抜粋 | 筋電向けVision Transformer。一般のTransformer分類器とは区別して追加。 | [資料1](https://ietresearch.onlinelibrary.wiley.com/doi/abs/10.1049/ell2.13285) |
| SL083 | KDE-SSI | MuscleBIT・3ch・1000 Hz・包絡／26 NATO単語分類 | 無声筋電。著者公開論文本文 | ResNet系教師アンサンブルを学生へ蒸留。Silent Linkと機器が近い。 | [資料1](https://laiwenq.github.io/assets/pdf/kde_ssi.pdf) |
| SL084 | Stream-ETS | 因果畳み込み＋単方向GRU／逐次音声合成 | 筋電音声研究。著者公開論文本文 | 因果HiFi-GANと結合するストリーミング構成。入力窓を含む遅延の検証が必要。 | [資料1](https://www.csl.uni-bremen.de/cms/images/documents/publications/ScheckIvucicRenSchultz-ITG23.pdf) |
| SL085 | Diff-ETS | EMG encoderの音響特徴予測／音声合成 | 無声筋電。原著要旨・本文抜粋 | 拡散モデルで音響特徴を改善。単語分類器ではない。 | [資料1](https://arxiv.org/abs/2405.08021) |
| SL086 | DiffMV-ETS | 8ch筋電・soft units・声の参照／複数音色の音声合成 | 無声筋電。原著本文 | DiTと声条件付きBigVGAN。学習音声の話者独立性も検討。 | [資料1](https://www.isca-archive.org/interspeech_2025/scheck25_interspeech.pdf) |
| SL087 | SU-E2S | 筋電→HuBERT-soft units／複数話者音声合成 | 無声筋電。著者プロジェクト説明 | soft speech unitsを中間表現とする。 | [資料1](https://scheck-k.github.io/su-e2s-demo/) |
| SL088 | SSRNet（sEMG2V） | sEMG特徴系列／中国語の音声再構成 | 無声筋電。原著本文 | 長さ調整器・Feed-Forward Transformer・声調補助学習。 | [資料1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9312762/) |
| SL089 | HD-sEMG ConvLSTM＋Autoencoder | 64ch高密度筋電／単語＋異常動作検出 | 無声筋電。原著要旨・本文抜粋 | 33単語と9異常パターンを扱う。単なるCNN-LSTM分類との差分は拒否機能。 | [資料1](https://ieeexplore.ieee.org/abstract/document/10006378) |
| SL090 | HD-sEMG Spatiotemporal Network | 4×64ch高密度筋電の特徴画像列／音節系列認識 | 無声筋電。原著本文 | 15人・33フレーズ。4chへの有効性は未検証。 | [資料1](https://ieeexplore.ieee.org/ielx7/7333/4359219/10098814.pdf) |
| SL091 | ICDAN（CDAN＋MMD） | 1D-CNN時系列特徴／被験者間分類 | 無声筋電。原著要旨・本文抜粋 | 条件付き敵対的適応にMMDを追加。NWD型と異なる適応構成。 | [資料1](https://ieeexplore.ieee.org/document/10254583/) |
| SL095 | GETS | EMG条件付き拡散＋SSR guidance／音声合成 | 無声筋電。原著要旨 | 2026 Interspeech。認識からの意味的ガイダンスで生成を制御。 | [資料1](https://www.isca-archive.org/interspeech_2026/lee26r_interspeech.html) |
| SL096 | Unified ResNet-Conformer sparse ETS | 32chから選ぶ16ch／頑健音声復号 | 無声筋電。原著要旨・本文抜粋 | Gumbel-Softmax選択・正規化・ノイズ整合・故障診断を統合。4ch研究ではない。 | [資料1](https://www.sciencedirect.com/science/article/abs/pii/S0957417426016337) |
| SL097 | EfficientNet-B0 scalogram/spectrogram mapping | sEMG・音声の画像表現／キーワード→テキスト・音声 | 筋電音声研究。原著要旨・本文抜粋 | 2026年11月1日公開。要旨でのモデル・課題確認まで。 | [資料1](https://pubmed.ncbi.nlm.nih.gov/42967225/) |
| SL098 | Attention autoregressive sEMG Seq2Seq（Jain–Pal） | OpenBCI Cyton・筋電系列／固定語彙の単語列 | 無声筋電。著者公開論文本文 | 単語列の合成拡張で学習。自由語彙と区別。 | [資料1](https://www.cse.iitk.ac.in/users/amitangshu/Silent_Speech_Recognition_using_Electromyography_Signals.pdf) |
| SL099 | Neural Chinese SSR（Transformer＋CTC＋補助課題） | 顔筋電系列／中国語文字列 | 無声筋電。原著要旨・本文抜粋 | セッション分類・ピンイン生成を補助課題に持つ。 | [資料1](https://www.sciencedirect.com/science/article/pii/S0167639325000457) |
| SL100 | 舌骨上筋CNNによる黙声母音推定 | 舌骨上筋群sEMG／母音・舌運動推定 | 無声筋電。原著要旨 | 日本語母音に関係する2018年研究。 | [資料1](https://www.jstage.jst.go.jp/article/ieejeiss/138/7/138_828/_article/-char/ja/) |
| SL101 | mRMR＋ANN（Bangla母音） | 時間・周波数・wavelet特徴／11母音分類 | 無声筋電。原著本文 | 12選択特徴のANN。母音研究として参照できる。 | [資料1](https://link.springer.com/article/10.1186/s40064-016-3170-9) |
| SL102 | Global-control-variable HMM | 3筋の多ch観測／60孤立単語 | 有声を含む筋電。原著要旨 | ch間依存を共通変数で表現するHMM。 | [資料1](https://pubmed.ncbi.nlm.nih.gov/18334384/) |
| SL103 | Bundled Phonetic Features HMM | EMG音声特徴／連続語彙認識 | 有声・無声筋電。著者機関の原著要旨 | 調音共調を音韻特徴束でモデル化。GMM-HMM一般系の専用構成。 | [資料1](https://publikationen.bibliothek.kit.edu/1000026321) |
| SL104 | Triphone＋SGMM＋MLLR（Meltzner系） | MFCC・HLDA・顔首筋電／連続フレーズ認識 | 無声筋電。原著本文 | Subspace GMMと話者適応を含む2018年構成。 | [資料1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6168082/) |
| SL105 | GMM mapping＋MLPG＋GV ETS | EMG特徴→音響特徴／音声合成 | 有声を含む筋電。原著本文 | 2009年の声質変換に基づくモデル。分類用GMMとは出力が異なる。 | [資料1](https://www.isca-archive.org/interspeech_2009/toth09_interspeech.pdf) |
| SL106 | EMG–audio Unit Selection | 対応するEMG・音声unit辞書／音声合成 | 主に有声筋電。原著本文 | 2014年。学習済みNNに限らない検索・連結型。 | [資料1](https://www.isca-archive.org/interspeech_2014/zahner14_interspeech.pdf) |
| SL107 | Clustered Unit Selection ETS | クラスタ化unit辞書／音声合成 | 主に有声筋電。原著本文 | 2015年のunit selection改良。前項の発展型。 | [資料1](https://www.isca-archive.org/interspeech_2015/diener15_interspeech.pdf) |
| SL109 | ConVbi ensemble | Xception特徴＋CNN/BiLSTM／Hindi固定単語 | 無声筋電。原著要旨・本文抜粋 | 分類後の音声化を含む系。自由文合成と区別。 | [資料1](https://www.sciencedirect.com/science/article/abs/pii/S1746809425008973) |
| SL110 | Conformal prediction＋BiLSTM | 筋電スペクトログラム／分類・予測集合 | 筋電音声研究。原著要旨・本文抜粋 | 2021年。点予測だけでなく不確実性の出力を扱う。 | [資料1](https://www.sciencedirect.com/science/article/abs/pii/S092523122100391X) |
| SL111 | Articulatory-feature CNN–Transformer ETS | 筋電→EMA・F0・loudness／調音特徴・音声合成 | 有声筋電。原著本文 | 2025年。中間特徴を調音に対応づける。 | [資料1](https://www.isca-archive.org/interspeech_2025/lee25d_interspeech.pdf) |
| SL112 | ReSSint multi-speaker Transformer ETS | スペイン語の複数話者筋電／音声合成 | 有声・無声筋電。原著本文 | 話者IDベクトルと単一・複数話者学習の比較。 | [資料1](https://www.isca-archive.org/iberspeech_2024/delblanco24_iberspeech.pdf) |
| SL113 | Uncertainty-aware transduction＋VI vocoder | sEMG・音声目標／音声合成・少数例適応 | 無声筋電。原著要旨・本文抜粋 | 変分推論を含む2026年研究。既存encoder変更とvocoder変更を区別。 | [資料1](https://www.sciencedirect.com/science/article/abs/pii/S174680942501211X) |
| SL114 | CS-ETS（Samba encoder） | 筋電系列／音声合成 | 筋電音声研究。原著要旨・本文抜粋 | 状態空間・attention系encoderとchaos着想の損失。2026プレプリント。 | [資料1](https://arxiv.org/abs/2607.18629) |
| SL115 | MUTE HMM system | 無線の顔・首筋電／定型語彙の連続認識 | 無声筋電。原著要旨 | 2013年Android実装。2017–2018年Meltzner系と研究系列が重なる。 | [資料1](https://www.isca-archive.org/interspeech_2013/meltzner13_interspeech.html) |
| SL284 | PhonoBridge | ch別特徴・ch融合・電極埋込み→音素／開語彙の文字列認識 | 無声筋電。原著要旨 | 音素をLLMで復元し、前段の誤り傾向に基づくEPGAで学習。2026年10月プレプリント。 | [資料1](https://arxiv.org/abs/2610.27678) |
| SL286 | NASA wavelet＋SCG neural classifier | complex wavelet特徴／6小語彙の分類 | 顎下・喉の筋電。研究機関公開の原著要旨 | 2003年。trust-region scaled conjugate gradientで学習するNN。小型MLPと同じ大分類だが、歴史的な専用構成として記録。 | [資料1](https://ntrs.nasa.gov/citations/20030018896) |

### 複合センサ・耳周囲信号：7項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL078 | Siamese Networkによる少数例認識 | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 筋電＋EEG論文。原著の要旨・本文抜粋。筋電とEEGの複合研究 | 参照例との類似度で認識。確認論文は複合センサ・限定語彙 | [資料1](https://www.mdpi.com/1424-8220/25/19/6168) |
| SL092 | DSI-Net | sEMG＋PVDF振動／無声発話分類 | 筋電＋他センサ。原著要旨・本文抜粋 | 二分岐融合。4ch筋電単独の実績として扱わない。 | [資料1](https://pubmed.ncbi.nlm.nih.gov/41126481/) |
| SL093 | CAT-Net | 20 EEG＋5 EMG ch／中国語4声調分類 | 筋電＋EEG。原著本文 | Cross-attentionと敵対的被験者適応。漢字や自由文の認識ではない。 | [資料1](https://ojs.aaai.org/index.php/AAAI/article/download/38870/42832) |
| SL094 | AESSI／MCRP encoder | 耳周囲信号の時間周波数表現／25定型文の分類 | 耳周囲電気生理。原著要旨・本文抜粋 | masked-context教師学生学習。要旨からは信号を純粋な顔筋電と断定しない。 | [資料1](https://arxiv.org/abs/2609.21436) |
| SL108 | Speaking Without Sound（EMG＋顔画像） | silent EMG＋顔画像の話者表現／音声合成 | 筋電＋画像。原著要旨・本文抜粋 | 内容は筋電、音色は顔画像。画像だけで内容を認識する方式ではない。 | [資料1](https://arxiv.org/abs/2602.01879) |
| SL116 | Hybrid EEG–EMG dual Seq2Seq | EEG・EMGの別encoder／音声合成 | 筋電＋EEG。原著本文 | 2023年。決定段階の融合とmulti-task。 | [資料1](https://www.isca-archive.org/interspeech_2023/li23l_interspeech.pdf) |
| SL285 | Heterogeneous-electrode multi-task decoder（Inoue系） | 異なる電極配置・参加者・データセット／日本語単語分類・他言語への転移 | 筋電＋EEG。原著本文 | 2025年。電極構成の異なるEEG/EMGを共通処理へ結びつける。筋電単独4chとは区別。 | [資料1](https://www.isca-archive.org/interspeech_2025/inoue25b_interspeech.pdf) |

### 特徴量・古典分類・半教師あり学習：46項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL001 | 縮小推定LDA（現行） | 集約特徴／分類 | 実測。前回調査の出典を継承（全文精読を一律には意味しない） | 比較の基準。共分散の推定を安定させる | [資料1](https://scikit-learn.org/stable/modules/lda_qda.html) |
| SL002 | OAS共分散推定を使うLDA | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 01と同系統。共分散推定法の感度確認 | [資料1](https://scikit-learn.org/stable/modules/lda_qda.html) |
| SL003 | 通常LDA（縮小なし） | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 縮小の効果を確認する対照。相関の強い特徴に注意 | [資料1](https://scikit-learn.org/stable/modules/lda_qda.html) |
| SL004 | 正則化QDA | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | クラスごとに共分散を変える。各母音約10例では不安定になりやすい | [資料1](https://scikit-learn.org/stable/modules/lda_qda.html) |
| SL005 | L2ロジスティック回帰 | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 優先候補。正則化した線形分類 | [資料1](https://scikit-learn.org/stable/modules/linear_model.html) |
| SL006 | Ridge Classifier | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 優先候補。軽量な線形比較モデル | [資料1](https://scikit-learn.org/stable/modules/linear_model.html) |
| SL007 | 線形SVM | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 優先候補。線形境界での比較。確率が必要なら別途校正 | [資料1](https://scikit-learn.org/stable/modules/svm.html) |
| SL008 | RBFカーネルSVM | 集約特徴／分類 | 筋電論文はSVM系。前回調査の出典を継承（全文精読を一律には意味しない） | 優先候補。非線形境界。C・gammaの選択は内側の検証で行う | [資料1](https://scikit-learn.org/stable/modules/svm.html)、[資料2](https://www.sciencedirect.com/science/article/pii/S0010482522010447) |
| SL009 | 多項式カーネルSVM | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 08とのカーネル比較。高次数は探索を広げすぎる | [資料1](https://scikit-learn.org/stable/modules/svm.html) |
| SL010 | k近傍法（kNN） | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 優先候補。標準化後の特徴の近さを利用 | [資料1](https://scikit-learn.org/stable/modules/neighbors.html) |
| SL011 | 距離重み付きkNN | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 10の変種。近い学習例を強く重視する | [資料1](https://scikit-learn.org/stable/modules/neighbors.html) |
| SL012 | Nearest Centroid | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 各クラスの代表点との距離。単純な比較基準 | [資料1](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestCentroid.html) |
| SL013 | Gaussian Naive Bayes | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 軽量。RMS・MAV・SD間の依存を扱いにくい | [資料1](https://scikit-learn.org/stable/modules/naive_bayes.html) |
| SL014 | Gaussian Process Classifier | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 小規模データ向けの非線形比較候補。カーネルに依存 | [資料1](https://scikit-learn.org/stable/modules/gaussian_process.html) |
| SL015 | クラス別Gaussian Mixture Model | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | クラスごとの分布を学習し尤度で比較する構成。混合数を小さくする | [資料1](https://scikit-learn.org/stable/modules/mixture.html) |
| SL016 | 決定木（CART） | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 分岐を解釈しやすい。深さ制限が必要 | [資料1](https://scikit-learn.org/stable/modules/tree.html) |
| SL017 | Random Forest | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 非線形比較候補。試行数が少ない状況での過適合に注意 | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL018 | Extra Trees | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 分割に強いランダム性を加える木の集約 | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL019 | AdaBoost | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 弱い分類器を逐次集約。ノイズの強い例に注意 | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL020 | Gradient Boosting | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 浅い木の組合せ。学習率・木数の自由度を抑える | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL021 | HistGradientBoosting | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 20と同系統の別実装。現規模で速度上の利点は小さい | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL022 | XGBoost | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 正則化付き木ブースティング。追加依存が必要 | [資料1](https://xgboost.readthedocs.io/en/stable/) |
| SL023 | LightGBM | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 木ブースティング。最小葉サイズなどの少量データ向け設定が必要 | [資料1](https://lightgbm.readthedocs.io/en/stable/) |
| SL024 | CatBoost | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 数値特徴にも使用可能。今の特徴にカテゴリ処理の強みは直接関係しない | [資料1](https://catboost.ai/docs/en/) |
| SL025 | 小型MLP | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 16特徴を入力する全結合NN。隠れ層とパラメータ数を抑える | [資料1](https://scikit-learn.org/stable/modules/neural_networks_supervised.html) |
| SL026 | TabPFN | 集約特徴／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 表形式の事前学習モデル。16特徴を入力する候補。顔筋電での優位は未確認 | [資料1](https://doi.org/10.1038/s41586-024-08328-6) |
| SL254 | Perceptron | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | オンライン更新できる線形比較基準。多層MLPとは別。 | [資料1](https://scikit-learn.org/stable/modules/linear_model.html) |
| SL255 | Passive-Aggressive classifier | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。原論文の書誌・要旨を確認。顔筋電は未検証 | 誤りに応じて更新する線形オンライン学習。 | [資料1](https://jmlr.org/beta/papers/v7/crammer06a.html) |
| SL256 | Radius Neighbors classifier | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 近傍の個数ではなく半径を指定。近傍なしの場合の処理が必要。 | [資料1](https://scikit-learn.org/stable/modules/neighbors.html) |
| SL257 | NCA＋kNN | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 距離を学習してからkNN。NCA単体を認識器とは数えない。 | [資料1](https://scikit-learn.org/stable/modules/neighbors.html) |
| SL258 | Kernel Density Bayes classifier | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 転用。公式資料で構成・実装を確認。顔筋電での成績は未検証 | クラス別KDEと事前確率から判定する構成案。KDE単体は密度推定器。 | [資料1](https://scikit-learn.org/stable/modules/density.html) |
| SL259 | Relevance Vector Machine | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。原論文の分類モデルを確認。顔筋電は未検証 | 疎なベイズ基底関数モデル。SVMと同一ではない。 | [資料1](https://www.jmlr.org/papers/volume1/tipping01a/tipping01a.pdf) |
| SL260 | RBF Network | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。原論文の研究機関公開版を確認。顔筋電は未検証 | RBF隠れ層と出力層。RBFカーネルSVMとは学習方式が異なる。 | [資料1](https://sci2s.ugr.es/keel/pdf/algorithm/articulo/1988-Broomhead-CS.pdf) |
| SL261 | Extreme Learning Machine | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。原論文本文を確認。顔筋電は未検証 | 固定ランダム隠れ層と出力重みの推定。ランダム種の影響も評価する。 | [資料1](https://extreme-learning-machines.org/pdf/ELM-NC-2006.pdf) |
| SL262 | KAN＋分類出力 | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 転用。原論文を確認。分類出力と筋電への適用は設計が必要 | 学習可能な一変数関数を辺に置くネットワーク。少数データで優位とは未確認。 | [資料1](https://arxiv.org/abs/2404.19756) |
| SL263 | Explainable Boosting Machine | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 特徴ごとの寄与を調べる比較候補。解釈しやすさと未知セッション性能は別。 | [資料1](https://interpret.ml/docs/ebm.html) |
| SL264 | Bagging classifier | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 基底分類器を再標本化して集約する構成。Random Forestと同義ではない。 | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL265 | Soft Voting ensemble | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 異なる分類器の校正済み確率を集約。個別モデルを新規原理と数え直さない。 | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL266 | Stacking classifier | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 検証外予測を使って結合器を学習。内外の分割が必要。 | [資料1](https://scikit-learn.org/stable/modules/ensemble.html) |
| SL267 | Balanced Bagging | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 不均衡対策を組み込むBagging。母音が均衡なら必須ではない。 | [資料1](https://imbalanced-learn.org/stable/ensemble.html) |
| SL268 | Balanced Random Forest | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 均衡化した標本で木を学習。通常RFの変種。 | [資料1](https://imbalanced-learn.org/stable/ensemble.html) |
| SL269 | RUSBoost | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | ランダムな多数クラス削減を組み込むBoosting。 | [資料1](https://imbalanced-learn.org/stable/ensemble.html) |
| SL270 | EasyEnsemble | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 多数クラスの部分集合から複数の分類器を構成。 | [資料1](https://imbalanced-learn.org/stable/ensemble.html) |
| SL271 | Label Propagation | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | ラベル付き・未ラベル特徴のグラフを使う。テストデータの扱いを明示する。 | [資料1](https://scikit-learn.org/stable/modules/semi_supervised.html) |
| SL272 | Label Spreading | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | グラフによる半教師あり学習。Label Propagationと近縁。 | [資料1](https://scikit-learn.org/stable/modules/semi_supervised.html) |
| SL273 | Self-training＋基底分類器 | 現行16特徴、または追加の集約特徴／母音・単語の分類 | 一般。公式資料で構成・実装を確認。顔筋電での成績は未検証 | 擬似ラベルを追加する学習構成。独立した新アーキテクチャではない。 | [資料1](https://scikit-learn.org/stable/modules/semi_supervised.html) |

### 時系列の距離・辞書・区間・特徴分類：53項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL027 | 多変量DTW＋kNN | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 発話速度の違いを時間整合して比較。包絡系列から試す候補 | [資料1](https://tslearn.readthedocs.io/en/stable/auto_examples/neighbors/plot_neighbors.html) |
| SL028 | Derivative DTW＋kNN | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 振幅系列の変化に着目する27の変種。微分はノイズを強める場合がある | [資料1](https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.distances.ddtw_distance.html) |
| SL029 | Global Alignment Kernel＋SVM | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 時間整合をカーネルとして利用 | [資料1](https://tslearn.readthedocs.io/en/latest/gen_modules/svm/tslearn.svm.TimeSeriesSVC.html) |
| SL030 | Learning Shapelets | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | クラスを区別する短い部分系列を学習 | [資料1](https://tslearn.readthedocs.io/en/stable/user_guide/shapelets.html) |
| SL031 | ROCKET＋Ridge | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | ランダムな畳み込み特徴から線形分類 | [資料1](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/) |
| SL032 | MiniRocket＋Ridge | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 次段階の優先候補。深いNNの全層学習を必要としない | [資料1](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/) |
| SL033 | MultiRocket＋Ridge | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 32と同系統。複数の系列表現・集約を利用 | [資料1](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/) |
| SL034 | Hydra＋線形分類器 | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 競合する畳み込みカーネルで特徴を作る | [資料1](https://doi.org/10.1007/s10618-023-00939-3) |
| SL035 | Arsenal | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | ROCKET分類器のアンサンブル。31と重なる | [資料1](https://arxiv.org/abs/2104.07551) |
| SL036 | Time Series Forest | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | ランダムな時間区間の統計量で分類 | [資料1](https://aeon-tsml.readthedocs.io/en/latest/api_reference/classification.html) |
| SL037 | Canonical Interval Forest（CIF） | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 区間特徴を使う森林モデル | [資料1](https://aeon-tsml.readthedocs.io/en/latest/api_reference/classification.html) |
| SL038 | DrCIF | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 複数表現の区間特徴を利用。36–37の発展系 | [資料1](https://arxiv.org/abs/2104.07551) |
| SL039 | BOSS | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 部分系列を記号化して出現分布を比較。4chへの扱いを決める必要がある | [資料1](https://aeon-tsml.readthedocs.io/en/latest/examples/classification/dictionary_based.html) |
| SL040 | WEASEL＋MUSE | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 多変量系列の局所パターンを記号化 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.classification.dictionary_based.MUSE.html) |
| SL041 | Temporal Dictionary Ensemble（TDE） | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 辞書型のアンサンブル。39–40と近い系統 | [資料1](https://arxiv.org/abs/2104.07551) |
| SL042 | HIVE-COTE 2.0 | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 異なる時系列分類器を集約。計算・探索負担が大きく初手には重い | [資料1](https://arxiv.org/abs/2104.07551) |
| SL043 | catch22＋Ridge等 | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 定義済み時系列特徴＋分類器。特徴抽出器単体では分類器ではない | [資料1](https://www.aeon-toolkit.org/en/stable/examples/classification/feature_based.html) |
| SL044 | tsfresh＋正則化線形分類器 | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 多数の時系列特徴を抽出。特徴選択も学習分割内で行う | [資料1](https://www.aeon-toolkit.org/en/stable/examples/classification/feature_based.html) |
| SL117 | MultiRocket–Hydra | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 2種類の畳み込み変換を統合。既存の単独モデルとは別の複合構成。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL118 | cBOSS | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 計算予算を制限したBOSSアンサンブル。BOSS系の変種。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL119 | MrSEQL | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 複数の記号表現から系列を学習。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL120 | MrSQM | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 複数表現の部分系列を採掘。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL121 | REDCOMETS | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 多変量系列の記号・画像表現を利用する系。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL122 | WEASEL | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | MUSEの元となる辞書型分類。単変量から4chへの設計が必要。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL123 | WEASEL 2.0 | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | WEASELの改良版。同じ研究系列として扱う。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL124 | Elastic Ensemble | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 異なるelastic distance分類器を集約。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL125 | Proximity Forest | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 系列間距離を使う森林。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL126 | Proximity Tree | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 距離に基づく木。森林の構成要素でもある。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL127 | FreshPRINCE | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 自動特徴抽出とRotation Forestを結合。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL128 | Signature Classifier | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 系列のsignature特徴を分類器に渡す。特徴＋モデルの構成。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL129 | TDMVDC Classifier | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | tracking differentiator由来の多視点特徴を利用。公式一覧の確認まで。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL130 | HIVE-COTE 1 | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 既存HC2の前世代。バージョン系列を明示して保持。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL131 | RIST | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | ランダム区間とshapeletの変換を組み合わせる。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL132 | QUANT | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 区間分位点を利用する分類。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL133 | RISE | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | ランダム区間のスペクトル特徴を集約。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL134 | RSTSF | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | ランダム化した教師あり区間森林。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL135 | STSF | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 教師あり時間区間選択を使う森林。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL136 | RDST | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | ランダムなdilated shapelet変換。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL137 | SAST | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | scalableなshapelet変換と分類器。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL138 | RSAST | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | SASTをランダム化した系列。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL139 | Shapelet Transform Classifier | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 距離特徴へ変換して分類。既存Learning Shapeletsとは探索方法が異なる。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL140 | Rotation Forest | 時系列から抽出した特徴ベクトル／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 特徴の回転と木の集約。特徴ベクトルにも適用可能。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL141 | TEASER | 系列（単変量／多変量の対応は実装ごとに確認が必要）／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 部分系列から早期判断する二段階構成。全窓分類と遅延を比較できる。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL142 | ADTW＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 時間の伸縮に罰則を設ける。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL143 | ERP＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | gapとの編集距離を用いる。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL144 | EDR＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 実数系列の編集距離。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL145 | LCSS＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 共通部分系列に基づく類似度。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL146 | MSM＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | move・split・mergeの編集操作。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL147 | SBD＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 形に基づく距離。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL148 | ShapeDTW＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 局所形状の記述を使うDTW。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL149 | TWE＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | time warp edit距離。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL150 | WDTW＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 時間の対応差に重みを加えるDTW。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |
| SL151 | WDDTW＋kNN | 筋電の包絡・短時間特徴の系列／系列分類 | 汎用・筋電未検証。公式API・モデル一覧 | 微分系列への重み付きDTW。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/distances.html) |

### ニューラル時系列・時間周波数画像：40項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL045 | 小型1D-CNN | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文はCNN系。前回調査の出典を継承（全文精読を一律には意味しない） | 波形・包絡の局所変化を学習。深層学習では最初の候補 | [資料1](https://www.sciencedirect.com/science/article/pii/S0010482522010447) |
| SL046 | STFTスペクトログラム＋2D-CNN | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 時間と周波数の変化を入力。STFT自体はモデルではない | [資料1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7407985/) |
| SL047 | CWTスカログラム＋CNN | 時系列・特徴表現（構成は注記参照）／分類 | 無声筋電。研究機関公開の原著本文で確認 | 2019年の非可聴発話研究でCWT＋CNNを実証。前回の「転用」評価を訂正。4ch日本語での有効性は未検証。 | [資料1](https://cse.lmu.edu/media/lmucse/departments/electricalengineering/CPaper11.pdf) |
| SL048 | Fully Convolutional Network（FCN） | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 畳み込みと全体集約で分類 | [資料1](https://arxiv.org/abs/1611.06455) |
| SL049 | 1D-ResNet | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 残差接続を使うCNN | [資料1](https://arxiv.org/abs/1611.06455) |
| SL050 | InceptionTime | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 異なる時間スケールの畳み込みを組み合わせる | [資料1](https://arxiv.org/abs/1909.04939) |
| SL051 | Temporal Convolutional Network（TCN） | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 拡張畳み込みで時間依存を学習。因果構成は逐次推論の候補 | [資料1](https://arxiv.org/abs/1803.01271)、[資料2](https://www.sciencedirect.com/science/article/pii/S0010482522010447) |
| SL052 | LSTM | 時系列・特徴表現（構成は注記参照）／分類 | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 短時間特徴列の順序を学習する候補 | [資料1](https://arxiv.org/abs/1803.01271) |
| SL053 | BiLSTM | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 両方向の文脈を利用。未来フレームを必要とする | [資料1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7407985/) |
| SL054 | GRU | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | LSTM系と比較する再帰モデル | [資料1](https://www.sciencedirect.com/science/article/pii/S1746809424001101) |
| SL055 | BiGRU | 時系列・特徴表現（構成は注記参照）／分類 | 筋電研究発表。会議の公式要旨。1人・10単語の比較で、本文と再現コードは未確認 | 双方向GRU。リアルタイム遅延への扱いが必要 | [資料1](https://icct.iacst.org/icct2026/program_paper_view.php?submitno=1733) |
| SL056 | CNN＋LSTM | 時系列・特徴表現（構成は注記参照）／分類 | 転用。前回調査の出典を継承（全文精読を一律には意味しない） | 局所特徴抽出と時間順序学習を組み合わせる | [資料1](https://arxiv.org/abs/1709.05206) |
| SL057 | CNN＋GRU | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 56のGRU構成。候補を増やしすぎず比較する | [資料1](https://www.sciencedirect.com/science/article/pii/S1746809424001101) |
| SL058 | Transformer Encoder＋分類ヘッド | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文は系列復号。前回調査の出典を継承（全文精読を一律には意味しない） | 時間方向の離れた関係を扱う。母音分類ヘッドへの変更は適用案 | [資料1](https://www.sciencedirect.com/science/article/pii/S1746809422007522) |
| SL059 | Conformer＋分類ヘッド | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 畳み込みとattentionを統合。小量データで最良とは限らない | [資料1](https://doi.org/10.21437/Interspeech.2020-3015)、[資料2](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.70440) |
| SL060 | EEGNetを筋電向けに変更 | 時系列・特徴表現（構成は注記参照）／分類 | 転用。前回調査の出典を継承（全文精読を一律には意味しない） | 軽量な時間・空間畳み込みの設計を参考にする。EEGの学習済み重みがそのまま使える意味ではない | [資料1](https://arxiv.org/abs/1611.08024) |
| SL061 | Xception特徴＋BiLSTM | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 画像モデルからスペクトログラム特徴を抽出する転移学習構成 | [資料1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7407985/) |
| SL062 | MFCC＋DNN | 時系列・特徴表現（構成は注記参照）／分類 | 筋電論文。前回調査の出典を継承（全文精読を一律には意味しない） | 4ch・1 kHzの研究があり参考になる。装着方式と語彙は異なる | [資料1](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.70440) |
| SL158 | LSTM-FCN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 並列FCNとLSTMの定義済み構成。一般の直列CNN-LSTMと区別。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL159 | GRU-FCN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | LSTM-FCNのGRU構成。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL160 | MLSTM-FCN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 多変量LSTM-FCN。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL161 | mWDN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 多段wavelet分解を組み込むネット。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL162 | XceptionTime | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 時系列向けXception型畳み込み。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL163 | ResCNN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 時系列向け残差CNNの定義済み構成。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL164 | Omni-Scale CNN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 複数時間スケールの受容野を扱う。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL165 | TST（Zerveas） | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 多変量時系列向けTransformer。既存の一般Transformerヘッド案より具体的。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL166 | TSiT | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | Vision Transformerを時系列へ適用。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL167 | XCM | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 説明可能性を意識した多変量CNN。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL168 | gMLP | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | gatingを持つMLPの系列への適用。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL169 | TSPerceiver | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | Perceiver IOを時系列へ適用。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL170 | TSSequencerPlus | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | Sequencer系の時系列適用。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL171 | PatchTST＋分類ヘッド | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | patch化モデルの転用。元の予測課題と分類課題を区別。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL172 | LSTM＋Attention | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | attention付き再帰構成。LSTM単独と同系統。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL173 | GRU＋Attention | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | attention付きGRU。 | [資料1](https://github.com/timeseriesAI/tsai) |
| SL174 | LITE／LITETime | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 軽量な時系列畳み込みとそのアンサンブル。1系列としてまとめる。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL175 | LITEMV／LITEMVTime | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | LITE系の多変量構成。同じ研究系列。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL176 | Disjoint CNN | 多ch時系列／系列分類 | 汎用・筋電未検証。公式モデル一覧 | 分離した畳み込み構成。 | [資料1](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) |
| SL177 | ConvTran | 多ch時系列／系列分類 | 汎用・筋電未検証。著者公開コード | 位置符号化を含む畳み込みTransformer。 | [資料1](https://github.com/Navidfoumani/ConvTran) |
| SL178 | PatchMTSC | patch化した多変量時系列／系列分類 | 汎用・筋電未検証。著者公開コード | 多変量時系列分類用patchモデル。 | [資料1](https://github.com/YanxuanWei/PatchMTSC) |
| SL179 | TimesNet | 多ch時系列／系列分類 | 汎用・筋電未検証。公式分類スクリプト | 時間変化を2D表現へ変換。公式コードに分類課題あり。 | [資料1](https://github.com/thuml/Time-Series-Library) |

### 状態空間・連続時間・reservoir：13項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL180 | S4 | 多ch時系列。入力投影とheadが必要／系列分類のencoder | 転用・顔筋電未検証。著者公開コード一覧 | 構造化状態空間モデル。 | [資料1](https://github.com/state-spaces/s4) |
| SL181 | S4D | 多ch時系列。入力投影とheadが必要／系列分類のencoder | 転用・顔筋電未検証。著者公開コード一覧 | 対角状態空間構成。 | [資料1](https://github.com/state-spaces/s4) |
| SL182 | DSS | 多ch時系列。入力投影とheadが必要／系列分類のencoder | 転用・顔筋電未検証。著者公開コード一覧 | diagonal state space系の別構成。 | [資料1](https://github.com/state-spaces/s4) |
| SL183 | LSSL | 多ch時系列。入力投影とheadが必要／系列分類のencoder | 転用・顔筋電未検証。著者公開コード一覧 | linear state-space layer。後段分類器と組み合わせる。 | [資料1](https://github.com/state-spaces/s4) |
| SL184 | S5 | 多ch時系列／系列分類のencoder | 転用・顔筋電未検証。著者公開コード | 多入力・多出力の状態空間モデル。 | [資料1](https://github.com/lindermanlab/S5) |
| SL185 | Mamba | 多ch時系列。入力投影とheadが必要／系列分類のencoder | 転用・顔筋電未検証。著者公開コード | 入力依存の状態空間モデル。 | [資料1](https://github.com/state-spaces/mamba) |
| SL186 | Mamba-2 | 多ch時系列。入力投影とheadが必要／系列分類のencoder | 転用・顔筋電未検証。著者公開コード | state-space dualityに基づく改良。同一研究系列を明示。 | [資料1](https://github.com/state-spaces/mamba) |
| SL187 | MS4 | 多変量時系列／系列分類 | 汎用・筋電未検証。原著要旨 | S4Dに入力投影とch混合を加える。 | [資料1](https://arxiv.org/abs/2605.27406) |
| SL188 | MS4N | 多変量時系列／系列分類 | 汎用・筋電未検証。原著要旨 | MS4に状態正規化を加える変種。 | [資料1](https://arxiv.org/abs/2605.27406) |
| SL189 | Echo State Network＋readout | 時系列／系列分類の構成 | 転用・顔筋電未検証。公式実装説明 | 固定reservoirと学習するreadout。 | [資料1](https://reservoirpy.readthedocs.io/en/latest/user_guide/quickstart.html) |
| SL190 | ODE-RNN | 時刻付き系列／系列分類の構成 | 転用・顔筋電未検証。著者公開コード | 連続時間の状態遷移とRNN観測更新。 | [資料1](https://github.com/YuliaRubanova/latent_ode) |
| SL191 | Latent ODE＋分類ヘッド | 時刻付き系列／系列分類の構成 | 転用・顔筋電未検証。著者公開コード | 潜在状態の連続時間モデル。規則的な1 kHz筋電での利点は未確認。 | [資料1](https://github.com/YuliaRubanova/latent_ode) |
| SL192 | Neural CDE＋分類ヘッド | 補間された時系列／系列分類の構成 | 転用・顔筋電未検証。著者公開コード | 観測系列を制御入力とする微分方程式。 | [資料1](https://github.com/patrick-kidger/NeuralCDE) |

### グラフ・spiking：5項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL193 | GCN＋時間encoder | chを頂点とするグラフ＋時間encoder／分類の構成 | 転用・顔筋電未検証。公式API一覧 | ch間関係をグラフ畳み込みで扱う適用案。 | [資料1](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html) |
| SL194 | GAT＋時間encoder | chを頂点とするグラフ＋時間encoder／分類の構成 | 転用・顔筋電未検証。公式API一覧 | グラフのattentionを使う適用案。 | [資料1](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html) |
| SL195 | GraphSAGE＋時間encoder | chを頂点とするグラフ＋時間encoder／分類の構成 | 転用・顔筋電未検証。公式API一覧 | 近傍集約でch関係を扱う適用案。 | [資料1](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html) |
| SL196 | GIN＋時間encoder | chを頂点とするグラフ＋時間encoder／分類の構成 | 転用・顔筋電未検証。公式API一覧 | graph isomorphism系の集約を使う適用案。 | [資料1](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html) |
| SL197 | 畳み込みSpiking Neural Network | 筋電からspikeへの符号化が必要／分類 | 転用・顔筋電未検証。公式チュートリアル | surrogate gradient学習。一般のSELU型SNNとは別概念。 | [資料1](https://snntorch.readthedocs.io/en/latest/tutorials/tutorial_6.html) |

### 自己教師あり・時系列基盤・少数例学習：22項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL073 | TS2Vec＋線形分類器 | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | ラベルなし時系列から表現学習。後段で母音分類 | [資料1](https://arxiv.org/abs/2106.10466)、[資料2](https://github.com/zhihanyue/ts2vec) |
| SL075 | MOMENT＋線形分類器 | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 一般。前回調査の出典を継承（全文精読を一律には意味しない） | 汎用時系列基盤モデルの表現を利用。1 kHzの顔筋電への適合は未確認 | [資料1](https://arxiv.org/abs/2402.03885) |
| SL079 | Prototypical Network | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 転用。前回調査の出典を継承（全文精読を一律には意味しない） | 埋め込み空間のクラス代表点で認識。事前学習・メタ学習用データが要る | [資料1](https://arxiv.org/abs/1703.05175) |
| SL198 | T-Loss encoder＋分類器 | 多変量系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | triplet損失で系列表現を学習。 | [資料1](https://github.com/White-Link/UnsupervisedScalableRepresentationLearningTimeSeries) |
| SL199 | TNC＋分類器 | 時系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | 時間的な近傍の対比から表現を学習。 | [資料1](https://github.com/sanatonek/TNC_representation_learning) |
| SL200 | TS-TCC＋分類器 | 時系列の拡張ペア／表現学習→分類 | 汎用・筋電未検証。著者公開コード | 時間・文脈のcontrastive学習。 | [資料1](https://github.com/emadeldeen24/TS-TCC) |
| SL201 | CA-TCC＋分類器 | ラベル付き・なし系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | TS-TCC系の半教師あり構成。 | [資料1](https://github.com/emadeldeen24/CA-TCC) |
| SL202 | TF-C＋分類器 | 時間・周波数の2表現／表現学習→分類 | 汎用・筋電未検証。著者公開コード | time-frequency consistencyを利用。 | [資料1](https://github.com/mims-harvard/TFC-pretraining) |
| SL203 | TimeMAE＋分類器 | patch化時系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | maskした部分の表現を学習。 | [資料1](https://github.com/ustc-time-series/TimeMAE) |
| SL204 | Ti-MAE＋分類器 | 時系列／表現学習→分類 | 汎用・筋電未検証。原著要旨 | point-level masked autoencoding。 | [資料1](https://arxiv.org/abs/2301.08871) |
| SL205 | SimMTM＋分類器 | 時系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | maskされた系列の再構成による事前学習。 | [資料1](https://github.com/thuml/SimMTM) |
| SL206 | TimeSiam＋分類器 | 時系列ペア／表現学習→分類 | 汎用・筋電未検証。著者公開コード | Siamese型事前学習。 | [資料1](https://github.com/thuml/TimeSiam) |
| SL207 | TimesURL＋分類器 | 時系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | contrastiveと再構成を組み合わせた系列表現。 | [資料1](https://github.com/Alrash/TimesURL) |
| SL208 | TimeDRL＋分類器 | 多変量時系列／表現学習→分類 | 汎用・筋電未検証。著者公開コード | 時点と系列の表現を分けて学習。 | [資料1](https://github.com/blacksnail789521/timedrl) |
| SL209 | Mantis＋probe | 時系列／系列分類 | 汎用・筋電未検証。原著要旨 | 凍結encoderの表現と分類器。公開論文の版で学習法に変更がある。 | [資料1](https://arxiv.org/abs/2502.15637) |
| SL210 | MantisV2＋probe | 時系列／系列分類 | 汎用・筋電未検証。原著要旨 | Mantis系の軽量改良encoder。Mantis+は同研究の学習変種として併記。 | [資料1](https://arxiv.org/abs/2602.17868) |
| SL211 | TS2Vec-FM＋probe | 可変長時系列／系列分類 | 汎用・筋電未検証。原著要旨 | 2026年10月公開。TS2Vecの再利用型事前学習モデル。 | [資料1](https://arxiv.org/abs/2610.28602) |
| SL212 | RocketPFN | ROCKET特徴＋ラベル付き参照／系列分類 | 汎用・筋電未検証。原著要旨 | ROCKETとTabPFNを結ぶpipeline。単独の新encoderではない。 | [資料1](https://arxiv.org/abs/2606.21786) |
| SL213 | TiCT | 主に単変量系列＋参照例／系列分類 | 汎用・筋電未検証。原著要旨 | 合成データで事前学習したin-context分類。4chへの扱いは要設計。 | [資料1](https://arxiv.org/abs/2511.19694) |
| SL214 | TIC-FM | 系列encoder表現＋参照例／系列分類 | 汎用・筋電未検証。原著要旨 | adapterとlatent-memory Transformerのin-context推論。 | [資料1](https://arxiv.org/abs/2602.00620) |
| SL215 | TimEE | 系列＋ラベル付き参照／系列分類 | 汎用・筋電未検証。原著要旨 | end-to-endのin-context分類。 | [資料1](https://arxiv.org/abs/2607.07500) |
| SL216 | ChorusTIC | 異なるch数の多変量系列＋参照例／系列分類 | 汎用・筋電未検証。原著要旨 | 時間・chの両方向を扱うin-contextモデル。 | [資料1](https://arxiv.org/abs/2608.24033) |

### 共分散・Riemannian幾何：8項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL076 | 共分散＋Riemannian MDM | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 転用。前回調査の出典を継承（全文精読を一律には意味しない） | 4×4共分散行列をクラス代表行列と比較する案 | [資料1](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.classification.MDM.html) |
| SL077 | 共分散のTangent Space＋線形SVM | 時系列・特徴表現（構成は注記参照）／系列認識・音声生成・表現学習（注記参照） | 転用。前回調査の出典を継承（全文精読を一律には意味しない） | ch間の関係を特徴化。76との比較候補 | [資料1](https://github.com/pyRiemann/pyRiemann/blob/master/doc/api.rst)、[資料2](https://pyriemann.readthedocs.io/en/v0.4/generated/pyriemann.classification.TSclassifier.html) |
| SL152 | FgMDM | 正定値共分散行列／分類 | 転用・顔筋電未検証。公式API一覧 | geodesic filtering付きMDM。 | [資料1](https://pyriemann.readthedocs.io/en/latest/api.html) |
| SL153 | Riemannian kNN | 正定値共分散行列／分類 | 転用・顔筋電未検証。公式API一覧 | 行列間の距離で近傍分類。 | [資料1](https://pyriemann.readthedocs.io/en/latest/api.html) |
| SL154 | Riemannian kernel SVC | 正定値共分散行列／分類 | 転用・顔筋電未検証。公式API一覧 | 行列カーネルをSVMに利用。既存tangent-space SVMと異なる。 | [資料1](https://pyriemann.readthedocs.io/en/latest/api.html) |
| SL155 | Mean Field Classifier | 正定値共分散行列／分類 | 転用・顔筋電未検証。公式API一覧 | 複数の行列平均を使う分類。 | [資料1](https://pyriemann.readthedocs.io/en/latest/api.html) |
| SL156 | Nearest Convex Hull on SPD | 正定値共分散行列／分類 | 転用・顔筋電未検証。公式API一覧 | クラスの凸包までの距離で分類。 | [資料1](https://pyriemann.readthedocs.io/en/latest/api.html) |
| SL157 | MDWM transfer classifier | 正定値共分散行列／分類 | 転用・顔筋電未検証。公式API一覧 | 複数ドメインを利用した行列平均の適応。 | [資料1](https://pyriemann.readthedocs.io/en/latest/api.html) |

### 表形式ニューラル・表形式基盤：37項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL217 | Tabular ResNet | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 残差MLP。時系列ResNetとは入力・役割が異なる。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL218 | SELU SNN | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | self-normalizing NN。spiking NNではない。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL219 | DANets | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 特徴をまとめるtabular構成。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL220 | TabCaps | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 特徴ベクトルをcapsuleで扱う。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL221 | DCNv2 | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 特徴交差を明示的にモデル化。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL222 | NODE | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 微分可能なoblivious tree ensemble。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL223 | GrowNet | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 小型NNを逐次集約するboosting。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL224 | TabNet | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 逐次attentionで特徴選択。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL225 | TabR | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 学習例の検索を組み込む。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL226 | ModernNCA | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 学習した距離空間で近傍を利用。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL227 | AutoInt | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 特徴間attention。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL228 | SAINT | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 行・列attention。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL229 | TabTransformer | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 主にカテゴリ特徴の文脈化。数値のみの筋電では設計適合に注意。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL230 | FT-Transformer | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 数値特徴もtoken化するTransformer。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL231 | MLP＋TANGOS | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | gradient attributionに関する正則化構成。単独の新骨格ではない。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL232 | SwitchTab | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 自己教師ありのencoder–decoder。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL233 | PTaRL | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | prototype空間を使う学習構成。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL234 | HyperFast | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | taskごとのNNをhypernetworkで生成。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL235 | TabPTM | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 異なる表をmeta表現で扱う。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL236 | BiSHop | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | sparse Hopfield型の表形式モデル。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL237 | ProtoGate | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 高次元少数例での特徴選択・prototype学習。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL238 | RealMLP | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 表形式向けに設計したMLP。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL239 | MLP-PLR | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 周期的な数値埋め込みとMLP。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL240 | ExcelFormer | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 表形式向けattentionの改良。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL241 | GRANDE | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 軸に沿う木ensembleを勾配で学習。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL242 | AMFormer | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | 加算・乗算attentionを利用。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL243 | Trompt | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | promptを用いた表形式学習。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL244 | TabM | 筋電から抽出した特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式ベンチマークの実装一覧 | パラメータを共有するMLP ensemble。 | [資料1](https://github.com/LAMDA-Tabular/TALENT) |
| SL245 | Mambular | 特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式実装一覧 | 表の特徴を状態空間モデルで扱う。 | [資料1](https://deeptab.readthedocs.io/en/stable/getting_started/overview.html) |
| SL246 | MambaTab | 特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式実装一覧 | 表形式向けMamba構成。 | [資料1](https://deeptab.readthedocs.io/en/stable/getting_started/overview.html) |
| SL247 | MambAttention | 特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式実装一覧 | 状態空間とattentionの複合。 | [資料1](https://deeptab.readthedocs.io/en/stable/getting_started/overview.html) |
| SL248 | ENODE | 特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式実装一覧 | NODE系のensemble構成。 | [資料1](https://deeptab.readthedocs.io/en/stable/getting_started/overview.html) |
| SL249 | NDTF | 特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式実装一覧 | ニューラルな木の森林。 | [資料1](https://deeptab.readthedocs.io/en/stable/getting_started/overview.html) |
| SL250 | TabulaRNN | 特徴ベクトル／特徴分類 | 汎用・筋電未検証。公式実装一覧 | 特徴を再帰的に処理する表形式構成。 | [資料1](https://deeptab.readthedocs.io/en/stable/getting_started/overview.html) |
| SL251 | TabICL／TabICLv2 | 特徴表＋ラベル付き参照／特徴分類 | 汎用・筋電未検証。著者公開コード | 表形式in-context学習。版の違いは同じ系列にまとめる。 | [資料1](https://github.com/soda-inria/tabicl) |
| SL252 | TabDPT | 特徴表＋参照例／特徴分類 | 汎用・筋電未検証。原著要旨 | 実データの自己教師あり学習・検索を使う。 | [資料1](https://arxiv.org/abs/2410.18164) |
| SL253 | TabSTAR | 意味付きの列・テキスト特徴／特徴分類 | 汎用・筋電未検証。原著要旨 | テキスト特徴を含む表に重点。16個の数値だけでは強みの適合が低い候補。 | [資料1](https://arxiv.org/abs/2505.18125) |

### 音声認識アーキテクチャの転用：10項目

| ID | モデル・構成 | 入力／課題 | 根拠・確認範囲 | 構成と関係・注意点 | 出典 |
|---|---|---|---|---|---|
| SL274 | Jasper＋CTC | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。公式ASR資料を確認。顔筋電の実証ではない | 畳み込みの深い音声認識器。入力層とラベルを筋電用に再設計する。 | [資料1](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html) |
| SL275 | QuartzNet＋CTC | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。公式ASR資料を確認。顔筋電の実証ではない | Jasper系の分離畳み込み。音声の学習済み重みを生筋電へ直接適用できるとはしない。 | [資料1](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html) |
| SL276 | Citrinet＋CTC | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。公式ASR資料を確認。顔筋電の実証ではない | QuartzNet系、SE機構とサブワード出力。文章の筋電データが必要。 | [資料1](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html) |
| SL277 | ContextNet＋Transducer | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。公式ASR資料を確認。顔筋電の実証ではない | 畳み込みencoderとTransducer。語彙・系列ラベルと筋電向け入力が必要。 | [資料1](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html) |
| SL278 | FastConformer＋CTC／RNNT | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。公式ASR資料を確認。顔筋電の実証ではない | 効率化したConformer。複数デコーダを別モデルとして水増ししない。 | [資料1](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html) |
| SL279 | RNN-Transducer | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。音声認識の原論文を確認。顔筋電は未検証 | encoder・予測器・結合器で系列変換。損失だけを独立分類器とは扱わない。 | [資料1](https://arxiv.org/abs/1211.3711) |
| SL280 | Branchformer＋系列decoder | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。音声認識の原論文を確認。顔筋電は未検証 | 注意とcgMLPの並列枝。4ch筋電への効果は未検証。 | [資料1](https://arxiv.org/abs/2207.02971) |
| SL281 | E-Branchformer＋系列decoder | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。音声認識の原論文を確認。顔筋電は未検証 | Branchformerの結合処理を改良した系列encoder。 | [資料1](https://arxiv.org/abs/2210.00077) |
| SL282 | Squeezeformer＋CTC | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。音声認識の原論文を確認。顔筋電は未検証 | 効率を重視する音声系列encoder。筋電への転用は再学習が必要。 | [資料1](https://arxiv.org/abs/2206.00888)、[資料2](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html) |
| SL283 | Zipformer＋CTC／Transducer | 筋電の時系列特徴へ入力部を置換／連続発話→文字列 | 転用。音声認識の原論文を確認。顔筋電は未検証 | 複数の時間解像度で処理する音声encoder。 | [資料1](https://arxiv.org/abs/2310.11230) |

## 同系列・別名・構成の関係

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
