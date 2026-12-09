# 物理シミュレーションの工程分担とデータ形式

機械全体を工程ごとの MuJoCo シミュレーションに分け、前の工程の出力を次の工程の入力にしてつなぐ。
再生は `viewer/full.html`（全工程を同時に、CAD の実形状と重ねて表示）。

| 工程 | スクリプト | 入力 | 出力（chain） | 記録 |
|---|---|---|---|---|
| A ホッパー→階段リフター | `sim/lifter_sim.py` | なし（ホッパーに混在ネジを投入） | `sim/chain/lifter_out.json` | `viewer/simdata/lifter.json` |
| B 選別レール→シュート／カップ | `sim/rail_sim.py` | `lifter_out.json` | `sim/chain/rail_out.json` | `viewer/simdata/rail.json` |
| C レーン（ホッパー→スリット→長さ判定→ビン） | `sim/lane_sim.py --lane M3` など | `rail_out.json` の該当レーン分 | — | `viewer/simdata/lane_M3.json` など |

## 共通ルール
- 時刻 t は全工程共通（秒、t=0 で開始）。主軸の角度と可動部の位置は必ず `sim/shaft.py` の関数で決める（30 rpm）。
- 座標は CAD のワールド座標（mm）。X＝レール方向、Y＝奥行き、Z＝上。寸法は `fusion/layout.py` と `fusion/part_*.py` に従う。
- ネジ（DIN912）の寸法は `layout.HEAD_D / HEAD_H / SHANK_D`。M2〜M6 のほかに「規格外」(m='X'、頭 13 mm、軸 8 mm) が混ざってよい。
- ネジのローカル座標：原点＝頭の下面の中心、+Z＝軸から頭へ向かう向き（頭は z 0..head_h、軸は z 0..-L）。
- `gid` はネジ全体での通し番号。工程 A で付け、後の工程まで引き継ぐ（色や追跡に使う）。

## chain ファイル（工程間の受け渡し）
JSON 配列。1 要素＝1 本のネジが次の工程へ渡った瞬間。
```json
{"gid": 12, "m": "M4", "L": 20, "t": 31.42,
 "pos": [x, y, z], "vel": [vx, vy, vz], "dest": "M4"}
```
- `lifter_out.json`：最上段からレール入口に乗った瞬間（dest は不要）。
- `rail_out.json`：シュート出口からレーンのホッパーへ落ちる瞬間。`dest` は `M3`/`M4`/`M5`/`M6`/`M2cup`/`reject`。カップ行きはカップに入った時刻。

## 記録ファイル（screwsim-v2）
`sim/simrec.py` の `Recorder` で書く。
```json
{
  "format": "screwsim-v2", "stage": "lifter", "fps": 30,
  "bodies": [{"name": "comb", "moving": true, "rgba": [r,g,b,a], "group": "", "tris": [x,y,z, ...]}],
  "screws": [{"gid": 12, "m": "M4", "L": 20, "head_d": 7, "head_h": 4, "shank_d": 4}],
  "frames": [[t, [[x,y,z,qw,qx,qy,qz] /* moving body ごと、bodies の順 */], [[sid,x,y,z,qw,qx,qy,qz] /* 表示中のネジ */]]],
  "events": [[t, sid, "kind", "label"]]
}
```
- `tris`：三角形の頂点列（mm）。動かない部品はワールド座標、動く部品はその物体のローカル座標。
- 動かないものはまとめて 1〜数個の body にする（描画を軽くするため）。
- 工程を出たネジ（次の工程に渡った、ビン・カップに入った）はフレームから消す。
- ファイルの目安は 15 MB 以下（30 fps、座標 0.01 mm 丸め）。
