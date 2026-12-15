# sekai-hud-tracker

プロジェクトセカイ配信向けの、判定・リザルト認識ツール（開発中）。

OBSに入っているのは連携カメラの手元映像で、ゲーム画面キャプチャはない。
そのため認識対象は「カメラに映ったiPad画面」であり、まずタイトル画面で
画面位置をキャリブレーションしてから、射影変換でiPad座標系に直して
固定ROIで認識する。

## 目標（MVP: ソロ）

- AP/FC継続中かどうかの表示
- 失点表示（ランクマッチ方式: GREAT=-1 / GOOD=-2 / BAD=-3 / MISS=-3、内訳付き。
  プレイ中は概数、リザルトで確定値に差し替え）
- ジャケットによる楽曲認識（リザルトまで表示）
- リザルト画面の判定内訳の読み取り
- 出力はOBSブラウザソース（FastAPI + WebSocket）

ランクマッチ・みんなでライブ対応は後段。設計の検討経緯は
[docs/recognition-design.md](docs/recognition-design.md)。

## 現在の状態: Phase 1（オフライン検証ハーネス）

録画ファイル入力で「キャリブレーション → 射影変換 → 判定イベント検知 →
リザルト読み取り」までを通し、既知のリザルトと比べて精度を測れる状態。
ライブ取得（OBS仮想カメラ / obs-websocket / カメラ直接）は未実装で、
取得方式は後から差し替え可能にしてある。

### 実測結果（熱異常 MASTER、OBS録画2本・合計130秒）

キャリブレーション: タイトル画面スクショとカメラ映像のSIFT照合で
インライア607/643、画面四隅の推定誤差は数px程度。

リザルト読み取り: **全項目正確**（PERFECT 1134 / GREAT 48 / GOOD 3 /
BAD 4 / MISS 8、失点90）。数字テンプレートは利用者自身のリザルト
スクショから生成する方式で、ゲーム素材は同梱しない。

判定イベント検知（ベースライン、要改善）:

| 判定 | 検出 | 実際 |
|---|---|---|
| GREAT | 28 | 48 |
| GOOD | 4 | 3 |
| BAD | 9 | 4 |
| MISS | 63 | 8 |

MISSテンプレートがノーツ形状に誤反応するのが主因。次の改善候補は
「コンボのリセットを検知したときだけBAD/MISSを受け付ける」ゲートと、
判定文字の固定位置での色・形状の併用（単純な色ゲートは白飛びと
FAST表示の漏れで悪化したため不採用、経緯はコード内コメント参照）。

処理速度は録画130秒に対して約108秒（30fpsサンプリング、全画面ワープ）。
ライブ化の際はROI限定ワープで軽量化する。

## 使い方（検証ハーネス）

参照スクショは自分のものを `assets/`（gitignore対象）に置く。
タイトル画面スクショにはUserIDが写るため、リポジトリには入れない。
キャリブレーション時は四隅をマスクして特徴点抽出し、保存するのは
ホモグラフィ行列だけ。

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m sekai_hud.harness \
  --video part1.mov --video part2.mov \
  --title-ref assets/pad_title.jpg \
  --calib-frame assets/cam_title.jpg \
  --result-ref assets/pad_result.jpg \
  --known-counts PERFECT=1134,GREAT=0048,GOOD=0003,BAD=0004,MISS=0008 \
  --result-image assets/cam_result.jpg \
  --out report.json
```

## 構成

- `src/sekai_hud/calibration.py` — タイトル画面基準のSIFT照合と射影変換
- `src/sekai_hud/judgment.py` — 判定イベント検知（ベースライン）とプレイ画面ゲート
- `src/sekai_hud/result_reader.py` — リザルト数字の読み取りと失点計算
- `src/sekai_hud/harness.py` — オフライン検証CLI
- `tests/` — 失点計算とAP/FC状態遷移のテスト

非公式のファンツールです。表示のみで、自動プレイ等の機能は入れません。
