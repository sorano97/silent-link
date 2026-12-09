# 初回日本語実測 protocol v1.0

対象は「あいうえお＋REST」の6クラス。設定の正本はconfig/hiragana_protocol.json。100母音trial、各母音20回。各blockは5母音×5roundで、round内ランダム順。seed=42と全提示順を各runへ保存。READY 1s / SPEAK 2s / REST 2s。REST評価例は各roundの先頭trialのREST区間を1つ採用し、5例/block、20例/runに固定する。信号を見てREST区間を選ばない。

A: 同日・同じ装着のblock間。B: Aと同日・異なるplacement。C: Aとは別日・異なるplacement。被験者を混ぜない。B/Cの先頭blockはCalibration専用、残りは共通Final test。0/2/5-shot/class固定。A全データにCalibration例を追加し、StandardScalerとshrinkage LDAを再fit。特徴は区間全体の4chごとのRMS、MAV、SD、平均絶対一次差分（16次元）。チューニングやテスト利用による選択はしない。

## 事前の段階的判断

1. BAがchance 1/6=16.67%を上回るかを記述する。単一の点推定だけで「明確」な上回りと断定しない。独立反復・不確実性評価がない初回は統計的成功を未判定とする。
2. 母音5クラスのRecallがそれぞれ1/6以上か、RESTを含むクラス別混同行列と共に確認する。
3. Aの4つの未使用blockの指標を個別に表示し、特定blockだけに依存していないか確認する。LOBOの訓練データは重なるため独立4実験とは扱わない。
4. AとB/CのBA差を記述する。時間経過・順序・疲労も変わるため、貼り直しのみの因果効果とは解釈しない。
5. B/Cの共通Final testで0→2→5-shotのBA差とクラスRecallを比較する。回復しない場合も全条件を報告する。

絶対的な実用BAの合格ラインは設定しない。初回データを見て成功条件を変更しない。将来の統計検定は独立の計画・データとして事前登録する。

## Learning Curve

5/10/15/20例/class。最後のblockを共通テスト、先行blockから時間順・クラス別に選ぶ。4blockでは15まで、20は不足としてCSVに記録しPNGで欠測。20までには5block以上が必要。精度曲線は小標本の探索的記述で、10回で十分と断定するものではない。

## 信号と保存

実機sampling_rateは未確定(null)。demoだけ200 Hz、目標クラスに依存しない乱数ノイズ。demoはraw/results/reportsとも分離し、明示フラグなしでは評価拒否。タイムスタンプは公称値で実機の発話境界ではない。電極・写真・配置基準・再装着・日時・IDを保存する。部分試行は除外し、試行の重複を拒否する。
