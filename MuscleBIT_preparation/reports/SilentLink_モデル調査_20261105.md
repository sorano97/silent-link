# Silent Link：筋電による無声発話認識のモデル調査

収録済みデータの精度再検証は[評価レポート](model_benchmark_20261105/report.md)を参照。調査カタログの掲載数と、実測評価が完了した構成数は異なる。

調査日：2026年11月5日（日本時間）

追補：[286項目の拡張調査](SilentLink_モデル調査_拡張版_20261105.md)を作成した。筋電専用研究・関連モデルを追加し、以下の47番CWT＋CNNを筋電研究へ訂正した。導入順・評価設計は本ファイルを参照。

**80件のモデル・構成候補を、論文・著者公開コード・公式実装資料から整理した。現在のSilent Linkでは、まず縮小推定LDAを基準に、線形SVM、RBF-SVM、ロジスティック回帰、Ridge、kNNを比較し、次に時間変化を残すMiniRocketや小型CNNへ進むのが妥当と考える。** この優先順位は、現在のデータ量と実装に基づく判断であり、比較実験で確認した順位ではない。

80件には、同じモデルの意味のある変種、特徴抽出器と分類器の組合せ、論文固有のシステムを含む。80種類の独立した原理があるという意味ではない。関連する候補の重複関係も記載した。網羅的な体系レビューや、世界中の全モデルの一覧ではない。

今回実施したのは文献・実装調査。モデルの追加学習、既存データでの順位付け、解析コードの変更は行っていない。

## 1. Silent Linkの現在の条件

ローカル実装と保存済み検証レポートで確認した条件。

| 項目 | 確認できた内容 |
|---|---|
| 入力 | MuscleBITの4ch筋電、1000 Hz |
| 予備解析 | SPEAK 2秒／試行、20–450 Hzの4次Butterworthゼロ位相フィルタ |
| 特徴 | 各chのRMS・MAV・標準偏差・平均絶対一次差分、計16特徴 |
| 分類器 | StandardScaler → LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto') |
| 実測の基準結果 | 5母音：32/49正解、accuracy 65.3%、balanced accuracy 64.7% |
| REST追加 | 35/58正解、accuracy 60.3%、balanced accuracy 59.8% |
| 評価 | 同一収録内で1セットをテストに残す交差検証。独立した新規収録の評価ではない |
| 実装上の境界 | 現行の解析はオフライン・非因果。リアルタイム入力の成績は未検証 |

出典は[解析実装](../src/analyze_pilot.py)と[比較レポート](model_benchmark_20261105/report.md)です。

49母音試行から切り出した多数の窓は、独立した多数の発話にはならない。また、母音だけを収録したデータから自由文認識を学習することはできない。単語・文章へ進む場合は、それに対応する収録とラベルが必要になる。

## 2. 表の読み方

**導入段階**は私の判断。

- **A**：現在の16特徴で比較を始められる。性能向上の保証を意味しない。
- **B**：保存波形を使えるが、時系列入力や新しい特徴の実装が必要。現データでは探索にとどめる。
- **C**：追加収録、事前学習、複数セッションなどを用意して検討する。
- **D**：連続発話・文章・音声生成に向けた将来候補。現行の母音分類とは課題が異なる。

**根拠**は調査で確認した範囲。

- **実測**：Silent Linkの現行結果がある。
- **筋電論文**：顔・首の筋電による無声発話で当該構成の研究がある。Silent Linkでの再現は未確認。
- **一般**：汎用分類・時系列分類として確認。顔筋電での有効性を直接示すものではない。
- **転用**：他領域のモデルからの適用案。入力や学習の設計が必要。

「筋電論文」でも、4ch・日本語・同じ装着・同じ評価条件で検証されたとは限らない。分類器の一般的な説明と、顔筋電での実績は区別する。

## 3. 特徴量を使う分類器：26件

最初は現行と同じ16特徴・同じ試行除外・同じ分割で比較できる。特に少数例では、モデルの大きさより正則化と評価方法が重要になる。

| ID | モデル・構成 | 段階／根拠 | Silent Linkでの位置づけ・注意点 | 一次資料・公式資料 |
|---|---|---|---|---|
| 01 | 縮小推定LDA（現行） | A／実測 | 比較の基準。共分散の推定を安定させる | [LDA/QDA公式](https://scikit-learn.org/stable/modules/lda_qda.html) |
| 02 | OAS共分散推定を使うLDA | A／一般 | 01と同系統。共分散推定法の感度確認 | [LDA/QDA公式](https://scikit-learn.org/stable/modules/lda_qda.html) |
| 03 | 通常LDA（縮小なし） | A／一般 | 縮小の効果を確認する対照。相関の強い特徴に注意 | [LDA/QDA公式](https://scikit-learn.org/stable/modules/lda_qda.html) |
| 04 | 正則化QDA | A／一般 | クラスごとに共分散を変える。各母音約10例では不安定になりやすい | [LDA/QDA公式](https://scikit-learn.org/stable/modules/lda_qda.html) |
| 05 | L2ロジスティック回帰 | A／一般 | 優先候補。正則化した線形分類 | [線形モデル公式](https://scikit-learn.org/stable/modules/linear_model.html) |
| 06 | Ridge Classifier | A／一般 | 優先候補。軽量な線形比較モデル | [線形モデル公式](https://scikit-learn.org/stable/modules/linear_model.html) |
| 07 | 線形SVM | A／一般 | 優先候補。線形境界での比較。確率が必要なら別途校正 | [SVM公式](https://scikit-learn.org/stable/modules/svm.html) |
| 08 | RBFカーネルSVM | A／筋電論文はSVM系 | 優先候補。非線形境界。C・gammaの選択は内側の検証で行う | [SVM公式](https://scikit-learn.org/stable/modules/svm.html)、[筋電SVM研究](https://www.sciencedirect.com/science/article/pii/S0010482522010447) |
| 09 | 多項式カーネルSVM | A／一般 | 08とのカーネル比較。高次数は探索を広げすぎる | [SVM公式](https://scikit-learn.org/stable/modules/svm.html) |
| 10 | k近傍法（kNN） | A／一般 | 優先候補。標準化後の特徴の近さを利用 | [近傍法公式](https://scikit-learn.org/stable/modules/neighbors.html) |
| 11 | 距離重み付きkNN | A／一般 | 10の変種。近い学習例を強く重視する | [近傍法公式](https://scikit-learn.org/stable/modules/neighbors.html) |
| 12 | Nearest Centroid | A／一般 | 各クラスの代表点との距離。単純な比較基準 | [公式](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestCentroid.html) |
| 13 | Gaussian Naive Bayes | A／一般 | 軽量。RMS・MAV・SD間の依存を扱いにくい | [Naive Bayes公式](https://scikit-learn.org/stable/modules/naive_bayes.html) |
| 14 | Gaussian Process Classifier | A／一般 | 小規模データ向けの非線形比較候補。カーネルに依存 | [GP公式](https://scikit-learn.org/stable/modules/gaussian_process.html) |
| 15 | クラス別Gaussian Mixture Model | A／一般 | クラスごとの分布を学習し尤度で比較する構成。混合数を小さくする | [GMM公式](https://scikit-learn.org/stable/modules/mixture.html) |
| 16 | 決定木（CART） | A／一般 | 分岐を解釈しやすい。深さ制限が必要 | [決定木公式](https://scikit-learn.org/stable/modules/tree.html) |
| 17 | Random Forest | A／一般 | 非線形比較候補。試行数が少ない状況での過適合に注意 | [アンサンブル公式](https://scikit-learn.org/stable/modules/ensemble.html) |
| 18 | Extra Trees | A／一般 | 分割に強いランダム性を加える木の集約 | [アンサンブル公式](https://scikit-learn.org/stable/modules/ensemble.html) |
| 19 | AdaBoost | A／一般 | 弱い分類器を逐次集約。ノイズの強い例に注意 | [アンサンブル公式](https://scikit-learn.org/stable/modules/ensemble.html) |
| 20 | Gradient Boosting | A／一般 | 浅い木の組合せ。学習率・木数の自由度を抑える | [アンサンブル公式](https://scikit-learn.org/stable/modules/ensemble.html) |
| 21 | HistGradientBoosting | A／一般 | 20と同系統の別実装。現規模で速度上の利点は小さい | [アンサンブル公式](https://scikit-learn.org/stable/modules/ensemble.html) |
| 22 | XGBoost | A／一般 | 正則化付き木ブースティング。追加依存が必要 | [公式](https://xgboost.readthedocs.io/en/stable/) |
| 23 | LightGBM | A／一般 | 木ブースティング。最小葉サイズなどの少量データ向け設定が必要 | [公式](https://lightgbm.readthedocs.io/en/stable/) |
| 24 | CatBoost | A／一般 | 数値特徴にも使用可能。今の特徴にカテゴリ処理の強みは直接関係しない | [公式](https://catboost.ai/docs/en/) |
| 25 | 小型MLP | A／一般 | 16特徴を入力する全結合NN。隠れ層とパラメータ数を抑える | [MLP公式](https://scikit-learn.org/stable/modules/neural_networks_supervised.html) |
| 26 | TabPFN | A／一般 | 表形式の事前学習モデル。16特徴を入力する候補。顔筋電での優位は未確認 | [原著：Nature 2025](https://doi.org/10.1038/s41586-024-08328-6) |

01–03、10–11はそれぞれ変種。20–24は木ブースティングという近い系統であり、5件全部を最初から調整する必要はない。26は汎用の表形式モデルで、筋電専用の学習済み認識器ではない。

## 4. 時系列の形・区間・畳み込み特徴を使う方法：18件

現行の16特徴は2秒間を集約するため、口を動かし始めてから戻すまでの順序を保持しない。以下はその時間変化を利用できる候補。ただし、筋電の生波形の細かな位相が同じ発話間で一致するとは限らないため、DTW系は短時間RMSなどの包絡系列でも検討する。

| ID | モデル・構成 | 段階／根拠 | Silent Linkでの位置づけ・注意点 | 一次資料・公式資料 |
|---|---|---|---|---|
| 27 | 多変量DTW＋kNN | B／一般 | 発話速度の違いを時間整合して比較。包絡系列から試す候補 | [tslearn公式](https://tslearn.readthedocs.io/en/stable/auto_examples/neighbors/plot_neighbors.html) |
| 28 | Derivative DTW＋kNN | B／一般 | 振幅系列の変化に着目する27の変種。微分はノイズを強める場合がある | [aeonのDDTW公式](https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.distances.ddtw_distance.html) |
| 29 | Global Alignment Kernel＋SVM | B／一般 | 時間整合をカーネルとして利用 | [TimeSeriesSVC公式](https://tslearn.readthedocs.io/en/latest/gen_modules/svm/tslearn.svm.TimeSeriesSVC.html) |
| 30 | Learning Shapelets | B／一般 | クラスを区別する短い部分系列を学習 | [tslearn公式](https://tslearn.readthedocs.io/en/stable/user_guide/shapelets.html) |
| 31 | ROCKET＋Ridge | B／一般 | ランダムな畳み込み特徴から線形分類 | [sktime公式](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/) |
| 32 | MiniRocket＋Ridge | B／一般 | 次段階の優先候補。深いNNの全層学習を必要としない | [sktime公式](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/) |
| 33 | MultiRocket＋Ridge | B／一般 | 32と同系統。複数の系列表現・集約を利用 | [sktime公式](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/) |
| 34 | Hydra＋線形分類器 | B／一般 | 競合する畳み込みカーネルで特徴を作る | [原著](https://doi.org/10.1007/s10618-023-00939-3) |
| 35 | Arsenal | B／一般 | ROCKET分類器のアンサンブル。31と重なる | [HIVE-COTE 2原著](https://arxiv.org/abs/2104.07551) |
| 36 | Time Series Forest | B／一般 | ランダムな時間区間の統計量で分類 | [aeon分類器一覧](https://aeon-tsml.readthedocs.io/en/latest/api_reference/classification.html) |
| 37 | Canonical Interval Forest（CIF） | B／一般 | 区間特徴を使う森林モデル | [aeon分類器一覧](https://aeon-tsml.readthedocs.io/en/latest/api_reference/classification.html) |
| 38 | DrCIF | B／一般 | 複数表現の区間特徴を利用。36–37の発展系 | [原著](https://arxiv.org/abs/2104.07551) |
| 39 | BOSS | B／一般 | 部分系列を記号化して出現分布を比較。4chへの扱いを決める必要がある | [aeon公式解説](https://aeon-tsml.readthedocs.io/en/latest/examples/classification/dictionary_based.html) |
| 40 | WEASEL＋MUSE | B／一般 | 多変量系列の局所パターンを記号化 | [MUSE公式](https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.classification.dictionary_based.MUSE.html) |
| 41 | Temporal Dictionary Ensemble（TDE） | B／一般 | 辞書型のアンサンブル。39–40と近い系統 | [原著](https://arxiv.org/abs/2104.07551) |
| 42 | HIVE-COTE 2.0 | B／一般 | 異なる時系列分類器を集約。計算・探索負担が大きく初手には重い | [原著](https://arxiv.org/abs/2104.07551) |
| 43 | catch22＋Ridge等 | B／一般 | 定義済み時系列特徴＋分類器。特徴抽出器単体では分類器ではない | [aeon公式](https://www.aeon-toolkit.org/en/stable/examples/classification/feature_based.html) |
| 44 | tsfresh＋正則化線形分類器 | B／一般 | 多数の時系列特徴を抽出。特徴選択も学習分割内で行う | [aeon公式](https://www.aeon-toolkit.org/en/stable/examples/classification/feature_based.html) |

多変量対応・可変長対応は実装ごとに異なる。単変量向けの方法を4chへ適用する場合、ch別変換後の連結などの設計も比較条件に含める。4chを勝手に平均してから分類すると、筋ごとの情報を失う可能性がある。

## 5. ニューラルネットによる母音・単語分類：18件

構造として4chを受け取れることと、49試行で十分に学習できることは別問題。以下では小型化、学習打切り、複数乱数種での安定性確認が必要になる。具体的な必要試行数は一律には決められない。

| ID | モデル・構成 | 段階／根拠 | Silent Linkでの位置づけ・注意点 | 一次資料・公式資料 |
|---|---|---|---|---|
| 45 | 小型1D-CNN | C／筋電論文はCNN系 | 波形・包絡の局所変化を学習。深層学習では最初の候補 | [筋電CNN/TCN比較研究](https://www.sciencedirect.com/science/article/pii/S0010482522010447) |
| 46 | STFTスペクトログラム＋2D-CNN | C／筋電論文 | 時間と周波数の変化を入力。STFT自体はモデルではない | [筋電スペクトログラム研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC7407985/) |
| 47 | CWTスカログラム＋CNN | C／転用 | 46の時間周波数表現を変える構成。今回確認したCWT筋電論文の分類器はSVM | [CWT＋SVM原著](https://ieeexplore.ieee.org/abstract/document/11479261) |
| 48 | Fully Convolutional Network（FCN） | C／一般 | 畳み込みと全体集約で分類 | [時系列FCN/ResNet原著](https://arxiv.org/abs/1611.06455) |
| 49 | 1D-ResNet | C／一般 | 残差接続を使うCNN | [時系列FCN/ResNet原著](https://arxiv.org/abs/1611.06455) |
| 50 | InceptionTime | C／一般 | 異なる時間スケールの畳み込みを組み合わせる | [原著](https://arxiv.org/abs/1909.04939) |
| 51 | Temporal Convolutional Network（TCN） | C／筋電論文 | 拡張畳み込みで時間依存を学習。因果構成は逐次推論の候補 | [TCN原著](https://arxiv.org/abs/1803.01271)、[筋電比較](https://www.sciencedirect.com/science/article/pii/S0010482522010447) |
| 52 | LSTM | C／一般 | 短時間特徴列の順序を学習する候補 | [時系列比較原著](https://arxiv.org/abs/1803.01271) |
| 53 | BiLSTM | C／筋電論文 | 両方向の文脈を利用。未来フレームを必要とする | [筋電原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC7407985/) |
| 54 | GRU | C／筋電論文 | LSTM系と比較する再帰モデル | [筋電GRU研究](https://www.sciencedirect.com/science/article/pii/S1746809424001101) |
| 55 | BiGRU | C／筋電研究発表 | 双方向GRU。リアルタイム遅延への扱いが必要 | [韓国語筋電比較の会議概要](https://icct.iacst.org/icct2026/program_paper_view.php?submitno=1733) |
| 56 | CNN＋LSTM | C／転用 | 局所特徴抽出と時間順序学習を組み合わせる | [LSTM-FCN原著：近縁構成](https://arxiv.org/abs/1709.05206) |
| 57 | CNN＋GRU | C／筋電論文 | 56のGRU構成。候補を増やしすぎず比較する | [筋電原著](https://www.sciencedirect.com/science/article/pii/S1746809424001101) |
| 58 | Transformer Encoder＋分類ヘッド | C／筋電論文は系列復号 | 時間方向の離れた関係を扱う。母音分類ヘッドへの変更は適用案 | [筋電Transformer原著](https://www.sciencedirect.com/science/article/pii/S1746809422007522) |
| 59 | Conformer＋分類ヘッド | C／筋電論文 | 畳み込みとattentionを統合。小量データで最良とは限らない | [Conformer原著](https://doi.org/10.21437/Interspeech.2020-3015)、[4ch筋電比較](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.70440) |
| 60 | EEGNetを筋電向けに変更 | C／転用 | 軽量な時間・空間畳み込みの設計を参考にする。EEGの学習済み重みがそのまま使える意味ではない | [EEGNet原著](https://arxiv.org/abs/1611.08024) |
| 61 | Xception特徴＋BiLSTM | C／筋電論文 | 画像モデルからスペクトログラム特徴を抽出する転移学習構成 | [原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC7407985/) |
| 62 | MFCC＋DNN | C／筋電論文 | 4ch・1 kHzの研究があり参考になる。装着方式と語彙は異なる | [Soft Active EMG原著](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.70440) |

45・48・49・50はCNN系、52–57は再帰・複合系。53と61、25と62はそれぞれ入力表現を含む構成の違いで数えている。MFCCは音声向けに発展した特徴だが筋電への適用研究もある。音声用の帯域・スケーリングを無検討で移植するのではなく、筋電の有効帯域に合わせて検証する。

## 6. 連続発話・文章・音声生成までを扱う構成：10件

単語や文章を1クラスとして当てる「閉じた選択肢の分類」と、未学習の文を音素・文字から復号する「系列認識」は分けて考える。CTCは学習損失・復号方式の一部であり、単独の信号認識モデルではない。

| ID | モデル・構成 | 段階／根拠 | 出力とSilent Linkでの位置づけ | 一次資料・著者実装 |
|---|---|---|---|---|
| 63 | GMM-HMM | D／筋電論文 | 音素等の状態遷移を扱う古典的連続認識 | [従来GMM系と比較する筋電原著](https://www.isca-archive.org/interspeech_2016/wand16_interspeech.html)、[hmmlearn](https://hmmlearn.readthedocs.io/en/stable/tutorial.html) |
| 64 | DNN-HMM | D／筋電論文 | NNのフレーム出力をHMMで系列化 | [Wand & Schmidhuber 2016](https://www.isca-archive.org/interspeech_2016/wand16_interspeech.html) |
| 65 | CNN＋CTC（AlterEgo連続認識） | D／筋電論文 | 個々の発話の境界を完全に付けずに文字列を学習する構成 | [MIT学位論文 2019](https://dspace.mit.edu/entities/publication/bc5261bf-bd37-48b3-8a4f-461e653e419d) |
| 66 | Digital Voicing 2020 | D／筋電論文 | 無声・有声の筋電を対応させ、音声目標を移して合成する | [Gaddy & Klein 2020](https://aclanthology.org/2020.emnlp-main.445/) |
| 67 | CNN＋Transformer＋音素補助学習 | D／筋電論文 | 生筋電から音声特徴を生成する改良モデル | [Gaddy & Klein 2021](https://aclanthology.org/2021.acl-short.23/) |
| 68 | CNN＋Transformer＋CTC | D／筋電論文・著者実装 | 筋電から直接テキストへ。将来の文章認識の有力な参照実装 | [著者公式コード](https://github.com/dgaddy/silent_speech) |
| 69 | MONA＋LISA | D／筋電論文・プレプリント | 筋電と音声の表現を対応づけ、言語モデルで候補のスコアを補正 | [Benster et al. 2024](https://arxiv.org/abs/2403.05583) |
| 70 | SPD表現＋GRU＋CTC | D／筋電論文・プレプリント | ch間の共分散構造から音素列へ。4chへの有効性は別途検証 | [Gowda & Miller、v3 2026](https://arxiv.org/html/2502.05762v3) |
| 71 | SpeechNet（SilentWear） | C／筋電論文・プレプリント | 小型CNNで8コマンド＋RESTを分類。文章の自由認識ではない | [2026原稿](https://arxiv.org/html/2603.02847v2)、[著者コード](https://github.com/pulp-bio/SilentWear) |
| 72 | emg2speech | D／筋電論文・プレプリント | 筋電を自己教師あり音声表現へ写像して音声生成 | [2025提出・2026改訂](https://arxiv.org/abs/2510.23969) |

66–68は同一研究系列。67と68は骨格が近く、学習目標と出力が異なる。71は将来のコマンド入力に近い小型システムなので、この節に掲載した。

## 7. 事前学習・共分散・少数例適応の構成：8件

以下は分類器の変更だけではなく、表現や学習手順の変更を含む。

| ID | モデル・構成 | 段階／根拠 | Silent Linkでの位置づけ・注意点 | 一次資料・公式資料 |
|---|---|---|---|---|
| 73 | TS2Vec＋線形分類器 | C／一般 | ラベルなし時系列から表現学習。後段で母音分類 | [原著](https://arxiv.org/abs/2106.10466)、[著者コード](https://github.com/zhihanyue/ts2vec) |
| 74 | emg2vecで事前学習したencoder＋認識ヘッド | C／筋電論文 | 無声発話筋電に直接関係する自己事前学習。後段の課題を設計する | [EMBC 2024原著要旨](https://pubmed.ncbi.nlm.nih.gov/40039986/) |
| 75 | MOMENT＋線形分類器 | C／一般 | 汎用時系列基盤モデルの表現を利用。1 kHzの顔筋電への適合は未確認 | [原著](https://arxiv.org/abs/2402.03885) |
| 76 | 共分散＋Riemannian MDM | B／転用 | 4×4共分散行列をクラス代表行列と比較する案 | [MDM公式](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.classification.MDM.html) |
| 77 | 共分散のTangent Space＋線形SVM | B／転用 | ch間の関係を特徴化。76との比較候補 | [公式API](https://github.com/pyRiemann/pyRiemann/blob/master/doc/api.rst)、[Tangent分類の説明](https://pyriemann.readthedocs.io/en/v0.4/generated/pyriemann.classification.TSclassifier.html) |
| 78 | Siamese Networkによる少数例認識 | C／筋電＋EEG論文 | 参照例との類似度で認識。確認論文は複合センサ・限定語彙 | [2025研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC12526642/) |
| 79 | Prototypical Network | C／転用 | 埋め込み空間のクラス代表点で認識。事前学習・メタ学習用データが要る | [原著](https://arxiv.org/abs/1703.05175) |
| 80 | NWDによる敵対的被験者間適応ネットワーク | C／筋電論文 | 個人差を減らす表現学習。複数人の収録が前提 | [Cui et al. 2024](https://pubmed.ncbi.nlm.nih.gov/39178906/) |

「few-shot」は、事前の表現学習まで数例で済むことを意味しない。01の再学習による個人校正、71の追加fine-tuning、78–79の少数例推論は、学習手順と必要な元データが異なる。

## 8. 特に読む価値がある研究と、数値の条件

文献の数値はSilent Linkの65.3%と直接比較できない。accuracy・balanced accuracy・WER・CER・PERは異なる指標であり、WERから母音分類のaccuracyを換算できない。プレプリントの主張は著者報告として扱う。

| 研究 | 確認できた構成・条件 | 著者報告の例 | Silent Linkへの示唆 |
|---|---|---|---|
| Soft Active EMG（2026） | 4ch、1 kHz、MFCC＋DNN、3人・30単語。手指から口周囲へ接触する方式。1人は各語60回、他2人は各語30回を収録し学習側を拡張 | 平均accuracy 97.2±1.3%。比較Conformerは91.1% | 本文はクラス層別の学習／テスト分割と5分割CVを報告。独立した別日・再装着の性能として扱わない。日本語4chで同等になる根拠にはならない。[原著](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.70440) |
| SilentWear／SpeechNet（2026、プレプリント） | 14差動ch、約1.5万パラメータCNN、4人、複数日、8コマンド＋REST | 無声の全体評価77.5±6.6%、別セッション59.3±2.2%。本文ではbalanced accuracyとして集計 | 小型CNNと装着後の追加校正が参考。異なる日の評価を独立して測る必要がある。[本文](https://arxiv.org/html/2603.02847v2) |
| Gaddy系の直接テキスト認識 | CNN＋Transformer＋CTC、公開データ・コードあり | 公式READMEは直接テキスト化のWERを約28%と報告 | 将来の文章認識の実装資料。英語・別の電極構成の学習済み重みをそのまま日本語4chへ使えるわけではない。[公式](https://github.com/dgaddy/silent_speech) |
| MONA LISA（2024、プレプリント） | 筋電・音声の共通表現とLLMスコア補正 | Gaddyベンチマークの無声発話でWER 12.2%と報告 | 言語モデルは筋電encoderの後段。最終テキストの改善と筋電単体の認識力を分けて測る。[原稿](https://arxiv.org/abs/2403.05583) |
| SPD＋GRU＋CTC（v3、2026改訂、プレプリント） | 主実験は31ch。8000学習文・1000検証文・1970テスト文 | 主実験PER 48.47%、WER 73.53%。別の小語彙条件のWER 14%とは別実験 | 共分散表現は研究価値があるが、小語彙の良い数値を自由文性能として扱わない。[v3本文](https://arxiv.org/html/2502.05762v3) |
| emg2vec（EMBC 2024） | 筋電の自己事前学習から認識・合成へ | 全ラベル使用時の認識WERを相対7.32%改善と報告 | 「7.32ポイント改善」ではない。未ラベル筋電を蓄積する方針の参考。[要旨](https://pubmed.ncbi.nlm.nih.gov/40039986/) |

SilentWearの2.47 msはモデル推論の時間であり、必要な入力窓、発話検出、処理、送信をすべて含む入力遅延と同義ではない。Silent Linkでもモデル推論時間と操作までの総遅延は分ける。[SilentWear原稿](https://arxiv.org/html/2603.02847v2)

## 9. Silent Linkでの試す順番

### 第1段階：今の特徴量で、少数の候補を比較

最初の候補は次の8件。これは「予測される正答率の順位」ではなく、導入と比較の優先順。

| 順番 | 候補 | 理由 |
|---|---|---|
| 1 | 現行の縮小推定LDA | 基準の再現を確保 |
| 2 | 線形SVM | 違う学習原理の単純な線形比較 |
| 3 | L2ロジスティック回帰 | 正則化した線形分類と確率出力の比較 |
| 4 | Ridge Classifier | 軽量な正則化線形モデル |
| 5 | RBF-SVM | 非線形性を増やす効果を確認 |
| 6 | kNN | 特徴の近さで分かれるかを確認 |
| 7 | Random Forest | 木の非線形分類との比較 |
| 8 | Extra Trees | 木の集約法の感度を確認 |

この段階では特徴量を同時に変更しない。モデルを変えた効果を判断しやすくする。TabPFNも追加候補だが、初回比較の必須条件にはしない。

### 第2段階：時間情報を増やす

1. 短時間RMS等の包絡系列＋DTW-kNN。
2. 多変量MiniRocket＋Ridge。
3. 共分散＋Tangent Space＋線形分類器。
4. 追加収録後に小型1D-CNN、MFCC＋DNN、TCN。

RMS・MAV・標準偏差には情報の重なりがある可能性がある。2秒全体の統計だけでは判別しにくい場合、開始・保持・終了の変化が有効かを調べる。ただし、改善するかは実験で確認する必要がある。

### 第3段階：別日・再装着で使う

同じ人でも、装着位置・皮膚状態・日付が変わる評価を追加する。現行LDAの校正、CNNのfine-tuning、被験者間適応は別々の実験として扱う。1人のデータしかない段階では、被験者間の汎化を評価できない。

### 第4段階：単語・文章へ拡張

少数コマンドは小型CNN／TCN／SpeechNet型を参照する。文章認識は、音素・仮名などの系列ラベルを用意し、CNN＋Transformer＋CTCを基準候補にする。日本語では出力単位、語彙、辞書、言語モデルも設計が必要。音声生成はさらに別の目標としてemg2speechなどを参照する。

## 10. 多数モデルを比較するときの評価設計

**80候補を調べることと、49試行で80候補を調整して最高点を選ぶことは分ける。** 大量の候補を同じ評価データで選ぶと、そのデータに偶然合ったモデルを選ぶ可能性が高くなる。

- 既存49試行は探索用。最終性能は、モデル・特徴・窓・閾値を固定した後の新規収録で測る。
- 同じ発話から切り出した窓を、学習とテストにまたがせない。窓数を独立した発話数として数えない。
- モデル・特徴・ハイパーパラメータの選択は、外側のテストから分ける。交差検証なら内側もセット／セッション単位にする。
- StandardScaler、PCA、特徴選択、共分散の基準、学習型特徴抽出も学習側だけでfitする。
- ランダム提示の新規収録で、固定提示順や時間経過の手がかりを減らす。
- まず同日同配置、次に別日、再装着、別人を区別して報告する。
- 現行は全連続区間へのゼロ位相フィルタで未来情報を使う。リアルタイム評価では因果フィルタと状態管理を設計し、条件変更後に再学習・再評価する。厳密な独立評価では、フィルタが学習・テスト区間をまたぐ影響も管理する。
- accuracyだけでなく、balanced accuracy、母音別recall、混同行列、試行数・セッション数、分割ごとの変動を示す。
- 常時入力では安静・嚥下・咀嚼・表情なども含め、誤作動回数／時間、入力取りこぼし、総遅延を測る。母音の区間分類だけでは常時入力の性能を証明できない。
- 言語モデルを加える場合は、追加前後の両方を報告する。筋電から得られた情報と文脈補正の寄与を分ける。

評価設計の参照：[scikit-learn交差検証](https://scikit-learn.org/stable/modules/cross_validation.html)、[ハイパーパラメータ選択](https://scikit-learn.org/stable/modules/grid_search.html)。装着変動の参照：[SilentWearのセッション別評価](https://arxiv.org/html/2603.02847v2)。

## 11. モデルと混同しないための補足

| 要素 | 役割 |
|---|---|
| RMS・MAV・波形長・MFCC・STFT・CWT | 入力を表現する特徴量・変換。単独では分類器ではない |
| PCA | 次元削減。分類器と組み合わせる |
| DTW | 系列の整合・距離。kNN等と組み合わせれば分類構成になる |
| CTC | 時刻ごとの完全な対応ラベルなしで系列学習するための損失等 |
| KenLM・n-gram・LLM | 認識候補の言語的な整合性を利用する後段。筋電encoderとは役割が違う |
| HiFi-GAN等のvocoder | 音声表現から波形を合成する後段。筋電分類器ではない |
| dropout・量子化・データ拡張・early stopping | 学習・圧縮の技法。独立の認識モデルとして数えていない |

## 12. 追加で確認した関連研究

80件の一覧と重複する、または現在と異なるセンサ構成の研究。独立した追加モデル数には算入していない。

- **異なる電極配置に対応する多タスク学習**：日本の研究者らによるEEG／EMGの研究。配置や言語をまたぐ校正の参考。現在の4chのみの条件とは異なる。[Inoue et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/inoue25b_interspeech.html)
- **顔筋電の幾何学的表現**：70・76・77に関係する基礎研究。ch間関係と個人差の扱いを考える資料。[Gowda et al., 2024提出・2025改訂](https://arxiv.org/abs/2411.02591)
- **CWT＋SVMによる50文の選択分類**：6chの例。自由文書き起こしとは異なる。[ICBSII 2026](https://ieeexplore.ieee.org/abstract/document/11479261)
- **有声・無声での筋電分布差**：有声筋電で学んだモデルの無声への転用が自動ではないことを考える資料。[Wand et al., Interspeech 2011](https://www.isca-archive.org/interspeech_2011/wand11_interspeech.html)
- **Conformerの筋電への適用で高WERだった学位研究**：モデルの複雑化だけでは改善しない例。成功例だけを根拠にしない。[Universidade de Brasília, 2023研究・2024公開](https://www.bdm.unb.br/handle/10483/38819)

## 13. 公開資源の使いどころ

| 資源 | 使いどころ | 制約・未確認事項 |
|---|---|---|
| [dgaddy/silent_speech](https://github.com/dgaddy/silent_speech) | 筋電→音声／テキストの参照実装 | 現行READMEにはCUDA環境や古い音声認識依存がある。Macでの動作は今回未検証 |
| [Gaddyデータ](https://doi.org/10.5281/zenodo.4064408) | 文章認識パイプラインの検討、公開ベンチマーク再現 | Silent Linkと電極・言語・収録条件が異なる |
| [Gaddy公開学習済みモデル](https://doi.org/10.5281/zenodo.6747411) | 合成・変換モデルの確認 | 公式READMEが案内するのはvocoder／変換モデル。4ch日本語の認識器ではない |
| [SilentWearコード](https://github.com/pulp-bio/SilentWear) | 小型CNN、セッション評価、再装着後fine-tuning | 原稿は14差動ch。4chへの変更と再学習が必要 |
| [SilentWearデータ](https://huggingface.co/datasets/PulpBio/SilentWear) | 複数日コマンド分類の公開資源 | ファイル内容・ライセンスの詳細・完全再現は今回未検証 |
| [TS2Vecコード](https://github.com/zhihanyue/ts2vec) | 未ラベル時系列からの表現学習 | 顔筋電専用ではない |
| [scikit-learn](https://scikit-learn.org/stable/supervised_learning.html) | 第1段階の大部分 | 現環境のバージョンで利用できるAPIを確認する |
| [sktime](https://www.sktime.net/docs/api-reference/sktimeclassificationkernel-basedrocketclassifier/)、[aeon](https://www.aeon-toolkit.org/en/stable/examples/classification/feature_based.html)、[tslearn](https://tslearn.readthedocs.io/en/stable/user_guide/shapelets.html) | 第2段階の時系列分類 | 追加依存と各分類器の多変量対応を確認する |

論文中の公開リンクを確認したものを含む。すべてのリポジトリのインストール・実行・ライセンス監査まで行ったという意味ではない。性能の断定や本番採用は、Silent Linkの独立した新規収録での比較後に判断する。
