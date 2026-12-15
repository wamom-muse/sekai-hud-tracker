# sekai-hud-tracker

プロジェクトセカイ配信向けの、判定・リザルト認識ツール（開発中）。

OBSに入っているのは連携カメラの手元映像で、ゲーム画面キャプチャはない。
そのため認識対象は「カメラに映ったiPad画面」であり、まずタイトル画面で
画面位置をキャリブレーションしてから、射影変換でiPad座標系に直して
固定ROIで認識する。

## 目標（MVP: ソロ）

- 楽曲開始時にジャケットから楽曲名・難易度・レベルを認識してリザルトまで表示
- プレイ中はコンボだけを見てFC継続中かどうかを表示
  （判定文字は表示が短く遮蔽も多いため、プレイ中の判定カウントはしない。
  実機で「AP中なのにミス扱い」になる問題を受けて方針変更）
- リザルト画面で判定内訳を読み取り、ランクマッチスコア
  （PERFECT=3 / GREAT=2 / GOOD=1 / BAD,MISS=0）と失点
  （GREAT=-1 / GOOD=-2 / BAD,MISS=-3）を計算。
  ALL PERFECT（PERFECT以外0）/ FULL COMBO（PERFECT・GREAT以外0）もここで判定
- 出力はOBSブラウザソース（FastAPI + WebSocket）

ランクマッチ・みんなでライブ対応は後段。設計の検討経緯は
[docs/recognition-design.md](docs/recognition-design.md)。

## 現在の状態: Phase 6（プレイ中はコンボのみ・楽曲認識・リザルト計算）

単体プロセスとして起動し、入力映像（カメラ／動画ファイル）から認識して
ローカルサーバーでオーバーレイを配信する。OBS側はウィンドウキャプチャではなく
ブラウザソースで `http://127.0.0.1:8765/` を表示するだけ。同じURLは
ブラウザで開けば単体プレビューにもなる。

```
[入力] 連携カメラ / OBS仮想カメラ / 動画ファイル
  -> [このプロセス] キャリブレーション・判定/リザルト認識
  -> [HTTP/WebSocket] -> [OBSブラウザソース] 透過オーバーレイ
```

入力がOBS仮想カメラ（プログラム出力）の場合は、オーバーレイがiPad画面に
重ならない位置に置くこと（自分の表示を読み返すフィードバック防止）。
連携カメラ直接入力ならフィードバックはないが、OBSと同時使用できるかは
配信Macでの実機確認が必要。

オーバーレイは起動直後は何も表示しない。曲開始画面でジャケットを認識した
時点で曲情報とFC表示が出て、プレイ中とリザルト画面の間は表示が続き、
リザルト画面を離れる（選曲画面に戻る）と消える。プレイ中に離脱した場合も、
認識できない画面が15秒続いたら消える（LIVE CLEARからリザルトまでの
実測ギャップ約9秒より長く取ってある）。

楽曲データは同梱していない。初回は設定画面の「楽曲データをダウンロード」を押すこと
（ジャケット約750枚を取得してハッシュ化し、`data/songs.json` に保存。画像は残さない）。

録画2本を入力に最後まで流すE2E確認済み: 曲開始画面で「熱異常 MASTER Lv.32」を
認識し、プレイ中はコンボブレイクでFC終了を検知、リザルトで
1134/48/3/4/8・スコア3501・失点90を読み取った。
コンボブレイク検知は約0.8秒遅延する（設定の lag_sec で調整可）。
ブレイク回数の実測は18回（実際のBAD+MISSは12回）で、回数自体は概数。

### 実測結果（熱異常 MASTER、OBS録画2本・合計130秒）

キャリブレーション: タイトル画面スクショとカメラ映像のSIFT照合で
インライア607/643、画面四隅の推定誤差は数px程度。

リザルト読み取り: **全項目正確**（PERFECT 1134 / GREAT 48 / GOOD 3 /
BAD 4 / MISS 8、失点90）。数字テンプレートは利用者自身のリザルト
スクショから生成する方式で、ゲーム素材は同梱しない。

判定イベント検知（ベースライン、要改善）:

| 判定 | 検出（Phase 1） | 検出（Phase 2） | 実際 |
|---|---|---|---|
| GREAT | 28 | 35 | 48 |
| GOOD | 4 | 13 | 3 |
| BAD | 9 | 3 | 4 |
| MISS | 63 | 16 | 8 |

Phase 2ではコンボ表示の幅（桁数）の急落をコンボブレイクとして検知し、
その近傍でだけBAD/MISS判定を受け付けるゲートを追加した。
推定失点は252→118（実際90）。コンボ値そのもののOCRは手元カメラ映像では
数字テンプレートが合わず不採用、幅だけを使う方式にした（詳細は
`src/sekai_hud/combo.py`）。単純な色ゲートは白飛びとFAST表示の漏れで
悪化したため不採用（経緯はコード内コメント参照）。

残る誤差はGREATの取りこぼし（35/48）とGOODの誤検出（13/3）。
次は判定文字の固定位置での形状・色の併用か、FAST/LATE表示の活用を検討する。

上記の判定イベント検知はオフライン検証ハーネスに残してあるが、
ライブ表示では使わない（Phase 6で方針変更）。

処理速度は録画130秒に対して約112秒（30fpsサンプリング）。
ワープは画面のバウンディングボックス内に限定済みで、残りは動画デコードが支配的。

## 使い方（ブラウザソース）

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m sekai_hud.app
```

引数は不要。初回だけ `http://127.0.0.1:8765/settings` を開いて設定する。

1. カメラ番号（既定3）と回転（0/90/180/270°、左右反転も可）を選び「カメラ設定を適用」。
   プレビューで向きが正しいことを確認する（逆さま設置のカメラは180°）
2. iPadにタイトル画面を表示し、タイトル画面スクショをアップロード（またはパス指定）して
   「キャリブレーション実行」。射影変換後のプレビューで画面が正しく切り取れているか確認する
3. OBSでブラウザソースを追加し `http://127.0.0.1:8765/` を指定（1920x1080推奨）

設定は `config.json` に保存され、次回以降は起動するだけでよい。
判定文字・数字テンプレートは同梱済み（`src/sekai_hud/templates/`、数字は0〜9完備）なので
リザルト参照画像の指定は不要。
タイトルスクショの四隅（ユーザーID）はマスクされ、保存されるのは変換行列だけ。

デモ・検証用に `--source video:path[,path2] --speed 0` の上書きも可能。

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
- `src/sekai_hud/judgment.py` — 判定イベント検知とプレイ画面ゲート
- `src/sekai_hud/combo.py` — コンボ表示の幅によるブレイク検知（BAD/MISSゲート）
- `src/sekai_hud/result_reader.py` — リザルト数字の読み取りと失点計算
- `src/sekai_hud/tracker.py` — ライブ用状態機械（楽曲認識/コンボ監視/リザルト計算）
- `src/sekai_hud/song.py` — ジャケットpHash照合と難易度色判定（全6難易度を実スクショで実測）
- `src/sekai_hud/song_data.py` — 楽曲データのダウンロードとハッシュ化。
  ジャケット・マスターデータは同梱せず、設定画面のボタン（または
  `python -m sekai_hud.song_data`）で各自取得し、`data/songs.json` に
  ハッシュだけ保存する。新曲追加時は再実行
- `tools/build_song_db.py` — ローカルのマスターデータとジャケット画像から生成する場合
- `src/sekai_hud/app.py` — 単体アプリ（入力取得・回転補正＋FastAPI/WebSocket配信、設定API）
- `src/sekai_hud/config.py` — 設定の永続化（config.json）
- `src/sekai_hud/templates.py` + `templates/` — 同梱の判定文字・数字テンプレート
- `src/sekai_hud/static/settings.html` — 設定画面（カメラ選択・回転・キャリブレーション）
- `src/sekai_hud/static/overlay.html` — OBSブラウザソース用透過オーバーレイ
- `src/sekai_hud/harness.py` — オフライン検証CLI
- `tests/` — 失点計算とAP/FC状態遷移のテスト

非公式のファンツールです。表示のみで、自動プレイ等の機能は入れません。
