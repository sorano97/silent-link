"""Export a balanced randomized plan and sensor-free, standalone cue rehearsal."""
import argparse
import json
from pathlib import Path

from hiragana_common import atomic_json
from record_lsl import make_pilot_plan


def prepare(output, repetitions=10, seed=20261102):
    output = Path(output)
    plan = make_pilot_plan(repetitions, 'randomized', seed)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'plan.json', dict(purpose='next randomized pilot', evaluation_ready=False,
                repetitions=repetitions, order='randomized', seed=seed,
                durations_seconds=dict(READY=1, SPEAK=2, REST=2), plan=plan))
    html = '''<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Silent Link センサなし練習</title>
<style>body{background:#11242e;color:#f6fbff;font:18px system-ui;text-align:center;max-width:850px;margin:40px auto;padding:20px}h1{font-size:26px}#target{font-size:120px;margin:25px}#phase{font-size:30px}button{font-size:20px;padding:15px;margin:10px}p{line-height:1.8}</style>
<h1>Silent Link センサなし練習</h1><p>画面の練習専用です。センサへの接続・データの収録・保存は行いません。<br>各セットは5母音を1回ずつ、ランダムな順序で提示します。</p>
<div id="target">待機</div><div id="phase">開始を押してください</div><p id="progress"></p>
<button id="start">開始 / 再開</button><button id="pause">一時停止</button><button id="reset">最初から</button>
<p>READY：準備 ／ SPEAK：声を出さずに口を動かす ／ REST：口を楽にする。<br>別タブに移ると一時停止し、同じ試行をREADYからやり直します。</p>
<script>
const plan=PLAN_JSON, phases=['READY','SPEAK','REST'], seconds=[1,2,2];
let trial=0,phase=0,timer=null,generation=0,running=false;
const target=document.getElementById('target'), label=document.getElementById('phase'), progress=document.getElementById('progress');
function stop(){generation++;clearTimeout(timer);timer=null;running=false;phase=0;label.textContent='一時停止：開始でこの試行をやり直します'}
function render(){
 if(!running)return;
 if(trial===plan.length){stop();target.textContent='終了';label.textContent='練習が完了しました（収録データはありません）';return}
 target.textContent=phase===2?'休む':plan[trial].target;label.textContent=phases[phase];
 progress.textContent='セット '+plan[trial].round_index+' ／ 試行 '+(trial+1)+' / '+plan.length+' ／ seed SEED';
 const id=generation;
 requestAnimationFrame(()=>requestAnimationFrame(()=>{if(running&&id===generation)timer=setTimeout(()=>{
  phase++;if(phase===3){phase=0;trial++}render();
 },seconds[phase]*1000)}));
}
document.getElementById('start').onclick=()=>{if(running||trial===plan.length)return;running=true;render()};
document.getElementById('pause').onclick=stop;
document.getElementById('reset').onclick=()=>{stop();trial=0;target.textContent='待機';label.textContent='開始を押してください';progress.textContent=''};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&running)stop()});
</script></html>'''
    html = html.replace('PLAN_JSON', json.dumps(plan, ensure_ascii=False)).replace('SEED', str(seed))
    (output/'rehearsal.html').write_text(html, encoding='utf-8')
    command = (f'.venv/bin/python -B src/record_lsl.py --persistent-ui --repetitions {repetitions} '
               f'--order randomized --seed {seed}')
    (output/'収録前メモ.md').write_text(
        f'# 次回のランダム提示パイロット\n\n各母音{repetitions}回、全{len(plan)}試行。'
        f'合図時間は計{len(plan)*5}秒＋接続・停止・休憩。\n\n'
        'rehearsal.htmlはブラウザで開く練習専用ファイル。plan.jsonは提示順の控え。\n\n'
        '実機接続後、プロジェクトのフォルダで実行：\n\n```bash\n'+command+'\n```\n\n'
        '開始ボタンを押す前に、OpenSignalsをA1〜A4・RAW・1000 Hz・LSL ONで記録開始する。'
        '実行時のplanがplan.jsonと一致することは同じ回数・order・seedで保証する。'
        '再接続は新しいrunとして同じ計画で開始し、途中までのrunと混ぜない。\n\n'
        '配置写真・A1〜A4・基準電極の位置、貼り直しの有無、日付を別途記録する。'
        'このパイロットは正式評価用データには昇格しない。\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20261102)
    args = parser.parse_args()
    print(prepare(args.output, args.repetitions, args.seed))
