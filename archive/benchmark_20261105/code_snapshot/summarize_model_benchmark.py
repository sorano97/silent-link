"""Audit saved predictions and account for every catalog entry, including failures."""
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from model_benchmark_registry import ROOT,registry,CATALOG

OUT=ROOT/'reports/model_benchmark_20261105'
STATUS={'ok':'完了','error':'実行エラー','timeout':'時間上限','process_error':'異常終了',
        'pending':'未完了','incompatible_data':'必要な収録が不足','incompatible_task':'対象ラベル・音声が不足',
        'not_implemented':'未実装・未実行','not_run_pretraining':'重み取得・事前学習が未完了'}


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summarize():
    specs=registry();catalog=json.loads(CATALOG.read_text())['models'];manifest=json.loads((OUT/'dataset_manifest.json').read_text())
    dataset=np.load(OUT/'dataset.npz',allow_pickle=False)
    audit={'source_unchanged':True,'audited_successful_tasks':0,'registry_matched_successful_tasks':0,'errors':[]}
    for source in manifest['sources']:
        for name,sha in source['sha256'].items():
            assert digest(Path(source['path'])/name)==sha,'source data changed'
    index={s:(int(g),int(y)) for s,g,y in zip(dataset['main_ids'],dataset['main_group'],dataset['main_y'])}
    vowel_ids=[s for s,(g,y) in index.items() if y<5]
    cue_correct=sum((int(s.split(':')[0])-1)%5==index[s][1] for s in vowel_ids)
    audit['cue_order_only_control']={'correct':cue_correct,'n':len(vowel_ids),
                                    'uses_emg':False,'formula':'(trial_index - 1) % 5'}
    all_rows=[]
    for original in catalog:
        model_id=original['id'];spec=specs[model_id]
        row=dict(id=model_id,name=original['name'],family=original['family'],source_urls=original['source_urls'],
                 specification=spec,tasks={})
        for task in ['vowels','rest']:
            path=OUT/'runs'/f'{model_id}_{task}.json'
            if not path.exists():
                row['tasks'][task]=dict(status=spec.get('status','pending'),reason=spec.get('reason','実行待ち'))
                continue
            result=json.loads(path.read_text())
            if result['status']=='ok':
                for key in ['kind','cls','view','params']:
                    assert json.dumps(result['model'].get(key),sort_keys=True)==json.dumps(spec.get(key),sort_keys=True),f'{model_id}/{task}: stale {key}'
                audit['registry_matched_successful_tasks']+=1
                y=np.array(result['truth']);p=np.array(result['predicted']);labels=list(range(5 if task=='vowels' else 6))
                expected_ids={s for s,(g,target) in index.items() if task=='rest' or target<5}
                assert set(result['ids'])==expected_ids and len(result['ids'])==len(expected_ids)
                assert all(index[s][1]==int(t) for s,t in zip(result['ids'],y))
                assert result['cv']['correct']==int(sum(y==p))
                assert np.isclose(result['cv']['accuracy'],accuracy_score(y,p))
                assert np.isclose(result['cv']['balanced_accuracy'],balanced_accuracy_score(y,p))
                assert np.isclose(result['cv']['macro_f1'],f1_score(y,p,average='macro',zero_division=0))
                assert result['cv']['confusion_matrix']==confusion_matrix(y,p,labels=labels).tolist()
                assert np.isin(p,labels).all()
                seen=[]
                byid=dict(zip(result['ids'],p))
                for fold in result['folds']:
                    tr,te=set(fold['train_ids']),set(fold['test_ids'])
                    assert not tr&te and tr|te==expected_ids
                    assert all(index[s][0]==fold['held_out_round'] for s in te)
                    assert all(index[s][0]!=fold['held_out_round'] for s in tr)
                    assert not {s.split(':')[0] for s in tr}&{s.split(':')[0] for s in te}
                    assert len(fold['predicted'])==len(fold['test_ids'])
                    assert fold['truth']==[index[s][1] for s in fold['test_ids']]
                    assert all(byid[s]==p for s,p in zip(fold['test_ids'],fold['predicted']))
                    if 'conformal' in fold:
                        cp=fold['conformal'];sets=cp['sets']
                        assert len(sets)==len(fold['truth']) and set(cp['calibration_ids'])<=tr
                        assert len(cp['calibration_ids'])==cp['calibration_n']
                        assert all(len(s)==len(set(s)) and set(s)<=set(labels) for s in sets)
                        assert cp['covered']==sum(target in s for s,target in zip(sets,fold['truth']))
                        assert np.isclose(cp['mean_set_size'],np.mean([len(s) for s in sets]))
                    seen.extend(fold['test_ids'])
                assert len(result['folds'])==10 and len(seen)==len(expected_ids) and set(seen)==expected_ids
                if 'conformal' in result:
                    cp=result['conformal'];sets=[s for f in result['folds'] for s in f['conformal']['sets']]
                    assert cp['n']==len(y) and cp['covered']==sum(f['conformal']['covered'] for f in result['folds'])
                    assert np.isclose(cp['mean_set_size'],np.mean([len(s) for s in sets]))
                if 'early_run' in result:
                    e=result['early_run'];expected=dataset['early_y']
                    if task=='vowels':expected=expected[expected<5]
                    assert e['truth']==expected.tolist() and len(e['predicted'])==len(expected)
                    assert np.isin(e['predicted'],labels).all()
                    assert e['correct']==sum(a==b for a,b in zip(e['truth'],e['predicted']))
                    assert np.isclose(e['accuracy'],accuracy_score(e['truth'],e['predicted']))
                    assert np.isclose(e['balanced_accuracy'],balanced_accuracy_score(e['truth'],e['predicted']))
                    assert np.isclose(e['macro_f1'],f1_score(e['truth'],e['predicted'],average='macro',zero_division=0))
                    assert e['confusion_matrix']==confusion_matrix(e['truth'],e['predicted'],labels=labels).tolist()
                audit['audited_successful_tasks']+=1
            row['tasks'][task]={k:v for k,v in result.items() if k not in ['folds','truth','predicted','ids','traceback']}
            row['tasks'][task]['result_path']=str(path.relative_to(OUT))
        all_rows.append(row)
    both=[r for r in all_rows if all(r['tasks'][t]['status']=='ok' for t in ['vowels','rest'])]
    either=[r for r in all_rows if any(r['tasks'][t]['status']=='ok' for t in ['vowels','rest'])]
    task_counts={t:dict(Counter(r['tasks'][t]['status'] for r in all_rows)) for t in ['vowels','rest']}
    summary=dict(generated_at=datetime.now().isoformat(),total_catalog=286,both_tasks_completed=len(both),
                 at_least_one_task_completed=len(either),task_counts=task_counts,audit=audit,models=all_rows)
    (OUT/'all_models.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    (OUT/'registry.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2)+'\n')
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    names=['prepare_model_benchmark.py','model_benchmark_registry.py','run_model_benchmark.py','model_benchmark_torch.py','model_benchmark_extra.py','model_benchmark_ssl_more.py','model_benchmark_s5.py','summarize_model_benchmark.py','analyze_pilot.py','record_formal_lsl.py','hiragana_common.py','record_lsl.py']
    code_hash={}
    for name in names:
        source=ROOT/'src'/name;shutil.copy2(source,snapshot/name);code_hash[name]=digest(source)
        revision=OUT/'code_revisions'/code_hash[name];revision.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,revision/name)
    weights={str(p.relative_to(ROOT/'.benchmark-model-cache')):digest(p) for p in (ROOT/'.benchmark-model-cache').rglob('*') if p.suffix in ['.ckpt','.safetensors','.pt','.h5']}
    archives={p.name:digest(p) for p in (ROOT/'.benchmark-sources').glob('*') if p.is_file()}
    (OUT/'reproducibility.json').write_text(json.dumps(dict(code_sha256=code_hash,dataset_sha256=digest(OUT/'dataset.npz'),catalog_sha256=digest(CATALOG),weights_sha256=weights,source_archives_sha256=archives),indent=2)+'\n')

    lines=['# 収録済み母音データ：モデル再検証', '',
           f'286項目を照合。5母音とREST込みの**両方を完了した構成は{len(both)}項目**、少なくとも片方を完了したものは{len(either)}項目。全286モデルの精度が得られたわけではない。未実装・入力不足・実行失敗・時間上限を含む全項目の状態を末尾に示す。', '',
           '286は今回の調査カタログの項目数で、派生設定や組合せを含む。「世の中の全モデル」を網羅したという意味ではない。原著コードの適用と、原著から実装した小型適用を各行に区別する。', '',
           '## データと評価条件', '',
           '- 主評価：2026年11月2日の装着後10セット、完了50試行のうち時刻検証を通った49母音試行。RESTは予定上の各セット先頭のみで9例、合計58例。',
           '- 10分割のleave-one-round-out。同じ試行のSPEAKとRESTを同じ分割へ置き、標準化と学習は学習側だけで実施。個々の窓を独立な収録と見なして水増ししない。',
           '- 先行収録：同日・同装着の別runの母音5例、REST込み6例。主49例で学習して先行例を予測した。前向きの新規テストや別日への汎化ではなく、この結果もモデル選択に使えば最終テストではなくなる。',
           '- 未装着の接続確認、失敗run、合図がない記録、デモ乱数は評価対象外。元データとevaluation_readyを変更していない。',
           '- 保存済み結果の再現：従来の連続区間フィルタ＋16特徴＋縮小LDAで5母音32/49（65.3%）、REST込み35/58（60.3%）と混同行列が完全一致。',
           '- 今回の比較は各2秒窓に独立して20–450 Hzの4次ゼロ位相フィルタを適用。窓を越えるフィルタ処理を除いた。オフラインの非因果処理であり、実時間の検証ではない。', '',
           '### 入力表現の違い', '',
           '| 入力名 | 構成 |', '|---|---|',
           '| strict | 4chのRMS・MAV・標準偏差・平均絶対一次差分、16特徴 |',
           '| env | 20msごとのRMSをlog1p、4ch×100時点。chの平均・分散は学習側のみ |',
           '| env_unscaled | TDMVDC用。上記包絡のch標準化を省き、独立なTSFresh抽出をcache。補完は学習側のみ |',
           '| frozen encoder / ICL | MOMENT・Mantis・ChorusTICなどの試行ごとに独立な凍結表現、または公式ICLへの入力。設定は各行参照 |',
           '| cov | 2秒の4×4共分散、対角への1%縮小で正定値化 |',
           '| wave | 個別フィルタ後の波形を250 Hzへresample_poly、4ch×500 |',
           '| wave640 | 上記2秒波形を640点へ補間。2018年CNNの入力寸法への適用で、原著128ms窓の再現ではない |',
           '| mfsc36 | 250Hz波形から36 Mel帯域×36フレーム、4ch。PICNN用の0–125Hzへの適用 |',
           '| xception1000 | ch別STFT画像を個別min-max灰色RGB299×299へ変換、公式ImageNet Xceptionの凍結1000出力。ラベルや他試行の波形は特徴抽出に使わない |',
           '| stft / cwt | STFTのlog振幅、またはwaveから12スケールCWT |',
           '| mfcc | waveから13 MFCCの平均・標準偏差をchごとに連結 |', '',
           '入力も異なるため、全体の順位は特徴表現を含む構成の比較であり、分類器単体の優劣ではない。単変量の時系列実装はch別に学習し、予測確率を平均する適用構成。原論文と同一の入力条件を再現したという意味ではない。', '',
           '### 学習・実装の範囲', '',
           '設定は各構成を実行する前にregistryへ固定し、外側テストの点数を使った構成ごとの手動探索はしていない。一部公式実装ではRidgeCV等の内部の正則化選択が残り、その分割はセット単位とは限らない。小型ニューラルは主に40/60epoch。SSLの固定更新、複数段階学習、TabSTARの最大12epoch等の例外は各行参照。基準seedは20261105で、ensemble内の派生seedを除き複数seedの反復評価はしていない。ライブラリを含む完全決定性や初期値差、学習の収束まで確認した最終性能ではない。公式表形式ライブラリが必要とする内部検証はouter学習集合内のみ。', '',
           'KDE-SSIやPhonoBridgeなどの専用システム、音声合成、EEG等が必要な研究について、一般CNNの成績をそのモデルの結果として流用していない。5母音へ変更して実行したニューラル構成は適用実験と明示する。原論文の課題での再現実験とは区別する。', '',
           '### 提示順の対照', '',
           f'波形を全く使わず、試行番号から固定提示順を計算するだけで**{cue_correct}/{len(vowel_ids)}母音が一致**した。これは筋電モデルの精度ではなく、固定順の収録であることの確認。波形モデルがこの試行番号を入力したわけではないが、今回の分割だけでは時間や提示順に連動する手がかりの影響を除外しきれない。', '',
           '## 実行状況', '', '| 状態 | 5母音 | 5母音＋REST |', '|---|---:|---:|']
    for key in STATUS:
        if any(task_counts[t].get(key,0) for t in ['vowels','rest']):lines.append(f'| {STATUS[key]} | {task_counts["vowels"].get(key,0)} | {task_counts["rest"].get(key,0)} |')
    unavailable=Counter(s.get('status') for s in specs.values() if s['kind']=='unavailable')
    lines+=['', '未評価の研究を進めるために必要なもの：', '',
            f'- 対応する連続文字列・語彙・音声目標等：{unavailable["incompatible_task"]}項目。',
            f'- 複数被験者・複数ドメイン、64ch配置、EEG／画像などの追加収録：{unavailable["incompatible_data"]}項目。',
            f'- 事前学習重み・専用学習器の取得／接続：{unavailable["not_run_pretraining"]}項目。',
            f'- 当該手法の実装：{unavailable["not_implemented"]}項目。Global-control HMM、ConVbi、NASA wavelet＋SCG。',
            '未評価は0%という意味ではなく、現在の比較では精度が得られていないことを示す。各IDの理由と出典は末尾とall_models.jsonに保存した。']
    lines+=['', '## 探索結果の上位構成', '',
            '**同じ少数データで多数の構成を比較した探索上の順位。最高点は選択による楽観性を含み、製品精度や未知セッションの保証ではない。** 母音1例の違いは約2.04ポイントになる。', '']
    def val(result):
        if result['status']!='ok':return STATUS[result['status']]
        m=result['cv'];return f"{m['correct']}/{m['n']}（{m['accuracy']:.1%}、BA {m['balanced_accuracy']:.1%}）"
    for task,title in [('vowels','5母音'),('rest','5母音＋REST')]:
        top=sorted([r for r in all_rows if r['tasks'][task]['status']=='ok'],key=lambda r:(-r['tasks'][task]['cv']['balanced_accuracy'],r['id']))[:10]
        lines += [f'### {title}', '', '| ID・構成 | セット保持CV | 先行5／6例 |', '|---|---|---|']
        for r in top:
            t=r['tasks'][task];e=t.get('early_run');early=f"{e['correct']}/{e['n']}（{e['accuracy']:.1%}）" if e else '未取得'
            lines.append(f"| {r['id']} {r['name']} | {val(t)} | {early} |")
        lines+=['']
    cp_row=next(r for r in all_rows if r['id']=='SL110')
    if any('conformal' in cp_row['tasks'][t] for t in ['vowels','rest']):
        lines+=['### Conformal予測の候補集合', '',
                '点予測の正答率とは別の指標。SL110は外側学習集合をproper trainとcalibrationへ分け、標準化・BiLSTMの学習はproper trainだけで行う。alpha=0.1の候補集合について次を実測した。', '',
                '| 課題 | 真値を含んだ割合 | 平均候補数 |', '|---|---|---|']
        for task,title in [('vowels','5母音'),('rest','REST込み')]:
            cp=cp_row['tasks'][task].get('conformal')
            if cp:lines.append(f"| {title} | {cp['covered']}/{cp['n']}（{cp['covered']/cp['n']:.1%}） | {cp['mean_set_size']:.2f} |")
        lines+=['', '候補を多く残せば被覆率は高くなる。これは90%の点予測精度を意味せず、固定順・同日収録で交換可能性も保証していない。', '']
    baseline=next(r for r in all_rows if r['id']=='SL001')
    lines+=['## 現行モデルとの比較', '', f"今回の窓別フィルタ条件の縮小LDAは、5母音：{val(baseline['tasks']['vowels'])}、REST込み：{val(baseline['tasks']['rest'])}。", '',
            '固定した「あいうえお」の提示順、同一人・同日・同装着、合図から推定した発話窓という制約が残る。別日・再装着・自由な発話開始の精度は今回の保存データから算出できない。多数の構成の最終選定には、設定を固定した後の新しいランダム順収録が必要になる。', '',
            '## 全286項目の照合表', '',
            '「未実装・未実行」は、入力が理論上使えないと証明した意味ではない。この作業で当該実装を接続していないものを示す。エラーや時間上限も性能0%とは扱わない。', '',
            '| ID | モデル・構成 | 5母音CV | REST込みCV | 実装・未実行理由 |', '|---|---|---|---|---|']
    for r in all_rows:
        tasks=r['tasks'];spec=r['specification']
        notes=spec.get('adaptation') or spec.get('reason') or f"{spec.get('kind')}／{spec.get('view','')}。固定条件はregistry.json参照。"
        errors=sorted(set(t.get('error','') for t in tasks.values())-{''})
        if errors:notes+=' エラー：'+'；'.join(errors)
        notes=notes.replace('|','／').replace('\n',' ')
        name=r['name'].replace('|','／')
        lines.append(f"| {r['id']} | {name} | {val(tasks['vowels'])} | {val(tasks['rest'])} | {notes} |")
    lines+=['', '## 再現用ファイル', '',
            '- [全モデルの結果と未実行理由](all_models.json)',
            '- [分割・時刻検証・元波形のSHA256](dataset_manifest.json)',
            '- [凍結した入力配列](dataset.npz)',
            '- [全構成の固定設定](registry.json)',
            '- [保存済みLDA結果との照合](baseline_reproduction.json)',
            '- [監査結果](audit.json)、[コード・入力・重みのSHA256](reproducibility.json)',
            '- [追加取得した公式重みの公開出典・固定リビジョン](additional_artifact_provenance.json)',
            '- [追加モデルの依存環境・実際にimportしたライブラリ版](additional_environment.json)',
            '- runs/：各モデル・課題の全fold、真値、予測、混同行列、実行時間。logs/：実行ログ。attempt_history/：修正前の失敗履歴。',
            '- code_snapshot/：集計時点のコード保存版。個別結果に実行時のコードSHA256を保存しているが、修正前のコード全版は保存されていない。過去の全学習をbit単位で再現できる保証ではない。予測値と分割は全成功構成について再計算監査している。',
            '- environment.json：主環境。隔離依存を使うモデルは個別結果のsoftwareも参照。固定学習予算・1 seedの探索であり、論文設定の再現・収束保証ではない。',
            '- MrSEQL/MrSQMのnative依存はFFTW3.3.10をローカルbuildしたもの。TMPのprefixを除去した場合は再buildが必要。', '',
            '実行例（専用環境の導入後、未完了の構成だけを継続）：', '',
            '```sh', 'MuscleBIT_preparation/.benchmark-venv/bin/python MuscleBIT_preparation/src/run_model_benchmark.py --retry-failed --limit 1800',
            'MuscleBIT_preparation/.venv/bin/python MuscleBIT_preparation/src/summarize_model_benchmark.py', '```', '']
    (OUT/'report.md').write_text('\n'.join(lines))
    print(json.dumps({k:summary[k] for k in ['both_tasks_completed','at_least_one_task_completed','task_counts','audit']},ensure_ascii=False))


if __name__=='__main__':summarize()
